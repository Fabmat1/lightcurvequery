"""
Gaia DR4 ``source_id`` ⇄ sky coordinate resolution.

Every fetcher used to call ``SkyCoord.from_name("GAIA DR3 <id>")``, i.e. it
asked CDS/Sesame (SIMBAD, NED, VizieR name tables).  Sesame only knows objects
that actually have a catalogue *entry* under that designation, and CDS has been
unreachable for long stretches, so we ask the archive that is indexed by
``source_id`` first and keep CDS as a fast-failing last resort:

    1. Gaia archive TAP, gaiadr4.gaia_source  (authoritative, epoch 2017.5)
    2. Gaia archive TAP, gaiadr3.gaia_source  (same server, DR3 ids)
    3. VizieR I/355/gaiadr3 on the first live mirror
    4. CDS/Sesame via ``SkyCoord.from_name``

Input ids are treated as DR4 ids.  An id that is not in DR4 is looked up as a
DR3 id in ``gaiadr4.dr3_neighbourhood`` (see :func:`canonical_source_id`), so
old target lists keep working.  TIC-8 stores Gaia *DR2* ids, hence
:func:`dr2_source_id`.

Results are memoised per process: the five fetcher threads of one star each
need the coordinates, and there is no point in querying five times.
"""

from __future__ import annotations

import csv
import threading
import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord

from .services import ServiceDown, busy_retry_get, guarded, is_down, vizier
from .terminal_style import print_warning

__all__ = [
    "GAIA_RELEASE",
    "GAIA_SOURCE_TABLE",
    "CoordinateResolutionError",
    "GaiaAstrometry",
    "astrometry",
    "canonical_source_id",
    "coord_at_epoch",
    "dr2_source_id",
    "dr3_source_id",
    "register_coord",
    "resolve_gaia_coord",
    "resolve_source_id",
]

GAIA_RELEASE = "DR4"
GAIA_SOURCE_TABLE = "gaiadr4.gaia_source"

GAIA_TAP_SYNC = "https://gea.esac.esa.int/tap-server/tap/sync"
TAP_TIMEOUT = (5, 60)        # the archive is occasionally slow, not dead
SESAME_TIMEOUT = 8

_cache: dict[str, SkyCoord] = {}
_cache_lock = threading.Lock()
_id_locks: dict[str, threading.Lock] = {}

# id bookkeeping (all keys/values are decimal strings)
_meta_lock = threading.Lock()
_astrometry: dict[str, Optional["GaiaAstrometry"]] = {}
_canonical: dict[str, str] = {}
_dr3_of: dict[str, str] = {}
_dr2_of: dict[str, Optional[str]] = {}


class CoordinateResolutionError(RuntimeError):
    """Raised when no service could turn a Gaia ID into coordinates."""


@dataclass(frozen=True)
class GaiaAstrometry:
    source_id: str
    ra: float
    dec: float
    pmra: float
    pmdec: float
    ref_epoch: float
    release: str

    @property
    def coord(self) -> SkyCoord:
        return SkyCoord(self.ra * u.deg, self.dec * u.deg, frame="icrs")


# ────────────────────────────────────────────────────────────────────
# low level
# ────────────────────────────────────────────────────────────────────
def _key(gaia_id) -> str:
    return str(int(str(gaia_id).strip()))


def _tap_query(adql: str, timeout=TAP_TIMEOUT) -> list[dict[str, str]]:
    """Run a synchronous ADQL query against the Gaia archive → list of rows."""
    def run():
        # the anonymous archive answers 429/5xx when busy: retry briefly
        resp = busy_retry_get(
            GAIA_TAP_SYNC,
            {"REQUEST": "doQuery", "LANG": "ADQL",
             "FORMAT": "csv", "QUERY": adql},
            timeout=timeout,
        )
        resp.raise_for_status()
        return resp.text

    text = guarded("gaia_tap", run)
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return list(csv.DictReader(lines))


def _float(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _truthy(v) -> bool:
    return str(v).strip().lower() in ("true", "t", "1")


def _fetch_astrometry(source_id: str, release: str) -> Optional[GaiaAstrometry]:
    rows = _tap_query(
        "SELECT source_id, ra, dec, pmra, pmdec, ref_epoch "
        f"FROM gaia{release.lower()}.gaia_source WHERE source_id = {int(source_id)}"
    )
    if not rows:
        return None
    r = rows[0]
    return GaiaAstrometry(source_id=r["source_id"].strip(),
                          ra=_float(r["ra"]), dec=_float(r["dec"]),
                          pmra=_float(r["pmra"]), pmdec=_float(r["pmdec"]),
                          ref_epoch=_float(r["ref_epoch"]), release=release)


# ────────────────────────────────────────────────────────────────────
# identifiers
# ────────────────────────────────────────────────────────────────────
def _best_neighbour(rows: list[dict[str, str]]) -> Optional[dict[str, str]]:
    if not rows:
        return None
    return sorted(rows, key=lambda r: (not _truthy(r.get("probable_match")),
                                       _float(r.get("angular_distance"))))[0]


def canonical_source_id(gaia_id) -> str:
    """Return the Gaia DR4 ``source_id`` for ``gaia_id``.

    DR4 ids are returned unchanged.  Ids that are not in DR4 are treated as
    DR3 ids and mapped through ``gaiadr4.dr3_neighbourhood`` (with a warning).
    If the archive cannot be reached the input is returned as is.
    """
    key = _key(gaia_id)
    with _meta_lock:
        if key in _canonical:
            return _canonical[key]
    try:
        a = _fetch_astrometry(key, "DR4")
        if a is not None:
            with _meta_lock:
                _astrometry[key] = a
                _canonical[key] = key
            return key

        rows = _tap_query(
            "SELECT source_id, dr3_source_id, angular_distance, "
            "magnitude_difference, probable_match "
            f"FROM gaiadr4.dr3_neighbourhood WHERE dr3_source_id = {int(key)}"
        )
        best = _best_neighbour(rows)
        if best is None:
            print_warning(f"{key} is neither a Gaia DR4 source nor a known DR3 "
                          "source – using it as given.", key)
            new = key
        else:
            new = best["source_id"].strip()
            note = "" if _truthy(best.get("probable_match")) else \
                " – NOT flagged as a probable match, check this!"
            print_warning(
                f"Gaia DR3 {key} → Gaia DR4 {new} "
                f"(Δ={_float(best['angular_distance']):.1f} mas, "
                f"ΔG={_float(best['magnitude_difference']):+.2f}){note}", key)
            with _meta_lock:
                _dr3_of[new] = key
    except ServiceDown:
        new = key
    except Exception as exc:                                    # noqa: BLE001
        print_warning(f"Could not check {key} against Gaia DR4 "
                      f"({type(exc).__name__}: {exc}) – using it as given.", key)
        new = key
    with _meta_lock:
        _canonical[key] = new
        _canonical[new] = new
    return new


def dr3_source_id(gaia_id) -> str:
    """Gaia DR3 id of a DR4 source (the id itself when it is unchanged/unknown)."""
    key = _key(gaia_id)
    with _meta_lock:
        if key in _dr3_of:
            return _dr3_of[key]
    dr3 = key
    try:
        best = _best_neighbour(_tap_query(
            "SELECT dr3_source_id, angular_distance, probable_match "
            f"FROM gaiadr4.dr3_neighbourhood WHERE source_id = {int(key)}"
        ))
        if best is not None:
            dr3 = best["dr3_source_id"].strip()
    except Exception:                                           # noqa: BLE001
        pass
    with _meta_lock:
        _dr3_of[key] = dr3
    return dr3


def dr2_source_id(gaia_id) -> Optional[str]:
    """Gaia DR2 id of a DR4 source (via DR3), or ``None``.  Used for TIC-8."""
    key = _key(gaia_id)
    with _meta_lock:
        if key in _dr2_of:
            return _dr2_of[key]
    dr2: Optional[str] = None
    try:
        dr3 = dr3_source_id(key)
        rows = _tap_query(
            "SELECT dr2_source_id, angular_distance, magnitude_difference "
            f"FROM gaiadr3.dr2_neighbourhood WHERE dr3_source_id = {int(dr3)}"
        )
        if rows:
            rows.sort(key=lambda r: (_float(r["angular_distance"]),
                                     abs(_float(r["magnitude_difference"]))))
            dr2 = rows[0]["dr2_source_id"].strip()
    except Exception:                                           # noqa: BLE001
        return None                 # do not cache: the archive may come back
    with _meta_lock:
        _dr2_of[key] = dr2
    return dr2


def astrometry(gaia_id) -> Optional[GaiaAstrometry]:
    """Position + proper motion from the Gaia archive (DR4, else DR3)."""
    key = _key(gaia_id)
    with _meta_lock:
        if key in _astrometry:
            return _astrometry[key]
    a: Optional[GaiaAstrometry] = None
    try:
        a = _fetch_astrometry(key, "DR4")
        if a is None:
            a = _fetch_astrometry(dr3_source_id(key), "DR3")
    except Exception:                                           # noqa: BLE001
        return None
    with _meta_lock:
        _astrometry[key] = a
    return a


def coord_at_epoch(gaia_id, epoch: float = 2000.0, *,
                   instrument: Optional[str] = None) -> SkyCoord:
    """Position of the source propagated to Julian year ``epoch``.

    Falls back to the (unpropagated) resolved position when no proper motion
    is available.
    """
    a = astrometry(gaia_id)
    if a is None or not (np.isfinite(a.pmra) and np.isfinite(a.pmdec)
                         and np.isfinite(a.ref_epoch)):
        return resolve_gaia_coord(gaia_id, instrument=instrument)
    from astropy.time import Time
    c = SkyCoord(ra=a.ra * u.deg, dec=a.dec * u.deg,
                 pm_ra_cosdec=a.pmra * u.mas / u.yr, pm_dec=a.pmdec * u.mas / u.yr,
                 obstime=Time(a.ref_epoch, format="jyear"), frame="icrs")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")          # no distance → "assuming far"
        moved = c.apply_space_motion(new_obstime=Time(epoch, format="jyear"))
    return SkyCoord(moved.ra, moved.dec, frame="icrs")


# ────────────────────────────────────────────────────────────────────
# coordinate resolvers, in order of preference
# ────────────────────────────────────────────────────────────────────
def _from_gaia_tap_dr4(gaia_id: str) -> Optional[SkyCoord]:
    a = _fetch_astrometry(gaia_id, "DR4")
    return None if a is None else a.coord


def _from_gaia_tap_dr3(gaia_id: str) -> Optional[SkyCoord]:
    a = _fetch_astrometry(dr3_source_id(gaia_id), "DR3")
    return None if a is None else a.coord


def _from_vizier(gaia_id: str) -> Optional[SkyCoord]:
    viz = vizier(columns=["Source", "RA_ICRS", "DE_ICRS"], row_limit=5)
    if viz is None:
        raise ServiceDown("no VizieR mirror reachable")
    dr3 = dr3_source_id(gaia_id) if not is_down("gaia_tap") else gaia_id
    res = guarded("vizier", viz.query_constraints,
                  catalog="I/355/gaiadr3", Source=str(int(dr3)))
    if not res:
        return None
    tbl = res[0]
    if "Source" in tbl.colnames:
        tbl = tbl[tbl["Source"] == int(dr3)]
    if len(tbl) == 0:
        return None
    return SkyCoord(float(tbl["RA_ICRS"][0]) * u.deg,
                    float(tbl["DE_ICRS"][0]) * u.deg,
                    frame="icrs")


def _from_sesame(gaia_id: str) -> Optional[SkyCoord]:
    from astropy.utils.data import conf

    def lookup():
        last: Optional[Exception] = None
        with conf.set_temp("remote_timeout", SESAME_TIMEOUT):
            for name in (f"Gaia DR4 {gaia_id}", f"Gaia DR3 {dr3_source_id(gaia_id)}"):
                try:
                    return SkyCoord.from_name(name)
                except Exception as exc:                        # noqa: BLE001
                    last = exc
        raise last  # type: ignore[misc]

    return guarded("sesame", lookup)


_RESOLVERS = (
    ("Gaia archive (DR4)", _from_gaia_tap_dr4),
    ("Gaia archive (DR3)", _from_gaia_tap_dr3),
    ("VizieR I/355/gaiadr3", _from_vizier),
    ("CDS/Sesame", _from_sesame),
)


# ────────────────────────────────────────────────────────────────────
# public API
# ────────────────────────────────────────────────────────────────────
def register_coord(gaia_id, coord: Optional[SkyCoord]) -> None:
    """Seed the cache with coordinates we already know (e.g. ``--coords``)."""
    if coord is None:
        return
    with _cache_lock:
        _cache[str(gaia_id)] = coord


def resolve_gaia_coord(gaia_id,
                       coord: Optional[SkyCoord] = None,
                       *,
                       instrument: Optional[str] = None) -> SkyCoord:
    """Return the ICRS position of a Gaia DR4 source.

    ``coord`` short-circuits everything, so callers that were handed a
    position by the user can pass it straight through.  Raises
    :class:`CoordinateResolutionError` if every service failed.
    """
    if coord is not None:
        register_coord(gaia_id, coord)
        return coord

    key = str(gaia_id)
    with _cache_lock:
        hit = _cache.get(key)
        lock = _id_locks.setdefault(key, threading.Lock())
    if hit is not None:
        return hit

    # only one thread per star talks to the network, the others wait and
    # then find the answer in the cache
    with lock:
        with _cache_lock:
            hit = _cache.get(key)
        if hit is not None:
            return hit

        failures: list[str] = []
        for i, (name, resolver) in enumerate(_RESOLVERS):
            try:
                found = resolver(key)
            except Exception as exc:                      # noqa: BLE001
                failures.append(f"{name}: {type(exc).__name__}: {exc}")
                continue
            if found is None:
                failures.append(f"{name}: no match")
                continue
            if i:  # something before this one did not work – say so once
                print_warning(
                    f"Coordinates resolved via {name} "
                    f"(tried: {', '.join(n for n, _ in _RESOLVERS[:i])}).",
                    gaia_id, instrument,
                )
            with _cache_lock:
                _cache[key] = found
            return found

    raise CoordinateResolutionError(
        f"Could not resolve coordinates for Gaia {GAIA_RELEASE} {key}. Attempts:\n  "
        + "\n  ".join(failures)
    )


def resolve_source_id(coord: SkyCoord, radius_arcsec: float = 5.0) -> Optional[str]:
    """Nearest ``gaiadr4.gaia_source`` ID within ``radius_arcsec`` of ``coord``."""
    ra, dec = float(coord.icrs.ra.deg), float(coord.icrs.dec.deg)
    radius_deg = float(radius_arcsec) / 3600.0
    rows = _tap_query(
        "SELECT TOP 1 source_id, "
        f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra}, {dec})) AS d "
        f"FROM {GAIA_SOURCE_TABLE} "
        "WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {ra}, {dec}, {radius_deg})) "
        "ORDER BY d ASC"
    )
    if not rows:
        return None
    return rows[0]["source_id"].strip()
