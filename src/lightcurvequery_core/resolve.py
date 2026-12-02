"""
Gaia DR4 ``source_id`` ⇄ sky coordinate resolution.

Every fetcher used to call ``SkyCoord.from_name("GAIA DR3 <id>")``, i.e. it
asked CDS/Sesame (SIMBAD, NED, VizieR name tables).  Sesame only knows objects
that actually have a catalogue *entry* under that designation, so a perfectly
ordinary Gaia source that nobody ever wrote a paper about makes every single
survey fail with ``NameResolveError`` – even though the Gaia archive knows its
position perfectly well.

So we ask the archive that is indexed by ``source_id`` first and keep Sesame
as the last resort:

    1. Gaia archive TAP  (gaiadr4.gaia_source, authoritative, epoch J2017.5)
    2. CDS/Sesame via ``SkyCoord.from_name("Gaia DR4 <id>")``  (old behaviour;
       SIMBAD may not know DR4 designations yet)

There is no VizieR mirror of DR4 (yet), so the old VizieR I/355/gaiadr3 step
is gone: it could only ever answer for DR3 ids.  Instead the archive queries
are retried, because the anonymous ESA TAP service answers 429 ("maximum
number of jobs allowed per user in the queue") or 5xx when it is busy, and a
second attempt a few seconds later usually works.

All positions are the catalogue positions at the DR4 reference epoch J2017.5;
they are not propagated to any other epoch.

Results are memoised per process: the five fetcher threads of one star each
need the coordinates, and there is no point in querying five times.
"""

from __future__ import annotations

import threading
import time
from typing import Optional

import requests
from astropy import units as u
from astropy.coordinates import SkyCoord

from .terminal_style import print_warning

__all__ = [
    "CoordinateResolutionError",
    "GAIA_RELEASE",
    "GAIA_SOURCE_TABLE",
    "gaia_archive_get",
    "register_coord",
    "resolve_gaia_coord",
    "resolve_source_id",
]

GAIA_RELEASE = "Gaia DR4"
GAIA_SOURCE_TABLE = "gaiadr4.gaia_source"
GAIA_TAP_SYNC = "https://gea.esac.esa.int/tap-server/tap/sync"
TAP_TIMEOUT = 60          # seconds; the archive is occasionally slow, not dead

# 429 = per-user job queue full, 5xx = overloaded; both clear up after a while
_RETRY_STATUS = {429, 500, 502, 503, 504}
ARCHIVE_ATTEMPTS = 8
ARCHIVE_RETRY_WAIT = 15.0  # seconds between attempts unless Retry-After says otherwise

_cache: dict[str, SkyCoord] = {}
_cache_lock = threading.Lock()
_id_locks: dict[str, threading.Lock] = {}


class CoordinateResolutionError(RuntimeError):
    """Raised when no service could turn a Gaia ID into coordinates."""


# ────────────────────────────────────────────────────────────────────
# low level: one query per service
# ────────────────────────────────────────────────────────────────────
def gaia_archive_get(url: str, params: dict, *,
                     timeout: float = TAP_TIMEOUT,
                     attempts: int = ARCHIVE_ATTEMPTS,
                     retry_wait: float = ARCHIVE_RETRY_WAIT) -> requests.Response:
    """GET from the ESA Gaia archive, retrying while it is overloaded.

    Retries on HTTP 429/5xx and on connection errors or timeouts; any other
    HTTP error is raised straight away.  The last error is re-raised once
    ``attempts`` are used up.
    """
    last_exc: Optional[Exception] = None
    for attempt in range(attempts):
        if attempt:
            time.sleep(retry_wait)
        try:
            resp = requests.get(url, params=params, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout) as exc:
            last_exc = exc
            continue
        if resp.status_code in _RETRY_STATUS:
            last_exc = requests.HTTPError(
                f"{resp.status_code} from {url} (attempt {attempt + 1}/{attempts})",
                response=resp)
            ra = resp.headers.get("Retry-After", "")
            if ra.isdigit():
                retry_wait = min(max(float(ra), 1.0), 120.0)
            continue
        resp.raise_for_status()
        return resp
    assert last_exc is not None
    raise last_exc


def _tap_query(adql: str, timeout: float = TAP_TIMEOUT) -> list[list[str]]:
    """Run a synchronous ADQL query and return the CSV rows without header."""
    resp = gaia_archive_get(
        GAIA_TAP_SYNC,
        {
            "REQUEST": "doQuery",
            "LANG": "ADQL",
            "FORMAT": "csv",
            "QUERY": adql,
        },
        timeout=timeout,
    )
    lines = [ln for ln in resp.text.splitlines() if ln.strip()]
    return [ln.split(",") for ln in lines[1:]]


def _from_gaia_tap(gaia_id: str) -> Optional[SkyCoord]:
    rows = _tap_query(
        f"SELECT TOP 1 ra, dec FROM {GAIA_SOURCE_TABLE} "
        f"WHERE source_id = {int(gaia_id)}"
    )
    if not rows:
        return None
    ra, dec = rows[0][0], rows[0][1]
    return SkyCoord(float(ra) * u.deg, float(dec) * u.deg, frame="icrs")


def _from_sesame(gaia_id: str) -> Optional[SkyCoord]:
    return SkyCoord.from_name(f"{GAIA_RELEASE} {gaia_id}")


_RESOLVERS = (
    ("Gaia archive", _from_gaia_tap),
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
    """Return the ICRS position (epoch J2017.5) of a Gaia DR4 source.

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
        f"Could not resolve coordinates for {GAIA_RELEASE} {key}. Attempts:\n  "
        + "\n  ".join(failures)
    )


def resolve_source_id(coord: SkyCoord, radius_arcsec: float = 5.0) -> Optional[str]:
    """Nearest ``gaiadr4.gaia_source`` ID within ``radius_arcsec`` of ``coord``.

    A drop-in for ``Gaia.cone_search_async`` that does not need astroquery's
    gaia module (whose import likes to hang on a cold TAP server).  DR4
    positions are at epoch J2017.5, so for fast movers ``coord`` should be
    close to that epoch or ``radius_arcsec`` generous enough.
    """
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
    return rows[0][0].strip()
