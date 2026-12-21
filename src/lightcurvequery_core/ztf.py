"""
ZTF light curves of all objects in a small cone.

IRSA's light-curve API (``nph_light_curves``) regularly accepts a request and
then never answers, so it is only the fallback here:

1. SNAD (https://ztf.snad.space) – a database copy of the public ZTF data
   releases built for cone searches.  Answers within seconds, no login.
2. IRSA's API, anonymously and with a hard time limit.

Both return the same measurements.  SNAD only holds good epochs
(``catflags == 0``) and gives the heliocentric MJD of mid-exposure, whereas
IRSA's ``mjd`` is the observed start of the exposure.  SNAD times are converted
to IRSA's convention.  The exposure time is not in the data, so ZTF's standard
30 s is assumed: agreement is < 0.5 s, except for the rare longer exposures,
which end up late by (t_exp - 30 s) / 2, e.g. 45 s for 120 s.
"""

from __future__ import annotations

import time
from io import StringIO

import numpy as np
import pandas as pd
import requests
from astropy import units as u
from astropy.coordinates import SkyCoord, get_body_barycentric
from astropy.time import Time

from .services import ServiceDown, busy_retry_get, guarded, is_down
from .terminal_style import print_info, print_warning

__all__ = ["ZtfUnavailable", "cone_search", "COLUMNS"]

SNAD_URL = "https://db.ztf.snad.space/api/v3/data/latest/circle/full/json"
SNAD_TIMEOUT = (5, 30)
SNAD_MAX_RADIUS = 59.9          # arcsec, the API requires < 60

IRSA_URL = "https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves"
IRSA_TIME_LIMIT = 90            # seconds for the whole request

HALF_EXPOSURE = 15.0 / 86400.0  # days

COLUMNS = ["ra", "dec", "mjd", "mag", "magerr", "filtercode"]


class ZtfUnavailable(RuntimeError):
    """No service answered – this does *not* mean there is no ZTF data."""


def _heliocentric_delay(mjd: np.ndarray, coord: SkyCoord) -> np.ndarray:
    """Heliocentric minus observed time in days, for an observer at geocentre.

    Ignoring the position on Earth costs < 22 ms and avoids the Earth-rotation
    tables astropy would otherwise want to download.
    """
    t = Time(mjd, format="mjd", scale="utc")
    earth = get_body_barycentric("earth", t, ephemeris="builtin")
    sun = get_body_barycentric("sun", t, ephemeris="builtin")
    delay = (earth - sun).dot(coord.icrs.cartesian)
    return (delay.to_value(u.lightyear) * 365.25)


def _from_snad(coord: SkyCoord, radius_arcsec: float) -> pd.DataFrame:
    if radius_arcsec > SNAD_MAX_RADIUS:
        print_warning(f"ZTF search radius limited to {SNAD_MAX_RADIUS}″.",
                      None, "ZTF")
        radius_arcsec = SNAD_MAX_RADIUS
    resp = busy_retry_get(
        SNAD_URL,
        {"ra": coord.ra.deg, "dec": coord.dec.deg,
         "radius_arcsec": radius_arcsec},
        timeout=SNAD_TIMEOUT, wait=2.0)
    resp.raise_for_status()

    rows = []
    for obj in resp.json().values():
        meta = obj["meta"]
        pos = meta["coord"]
        rows += [(pos["ra"], pos["dec"], p["mjd"], p["mag"], p["magerr"],
                  meta["filter"]) for p in obj["lc"]]
    # explicit dtypes: an empty table would otherwise have object columns
    df = pd.DataFrame(rows, columns=COLUMNS).astype(
        {c: float for c in COLUMNS if c != "filtercode"})
    if len(df):
        hmjd = df["mjd"].to_numpy()
        df["mjd"] = np.round(
            hmjd - _heliocentric_delay(hmjd, coord) - HALF_EXPOSURE, 7)
    return df


def _from_irsa(coord: SkyCoord, radius_arcsec: float) -> pd.DataFrame:
    params = {"POS": f"CIRCLE {coord.ra.deg} {coord.dec.deg} "
                     f"{radius_arcsec / 3600}",
              "FORMAT": "CSV"}
    # requests' read timeout restarts with every chunk, hence the own deadline
    deadline = time.monotonic() + IRSA_TIME_LIMIT
    body = bytearray()
    with requests.get(IRSA_URL, params=params, stream=True,
                      timeout=(5, IRSA_TIME_LIMIT)) as resp:
        resp.raise_for_status()
        for chunk in resp.iter_content(1 << 16):
            body += chunk
            if time.monotonic() > deadline:
                raise requests.exceptions.ReadTimeout(
                    f"IRSA not done after {IRSA_TIME_LIMIT} s")
    df = pd.read_csv(StringIO(body.decode("utf-8")))
    if not {*COLUMNS, "catflags"} <= set(df.columns):
        raise IOError("unexpected answer from IRSA: "
                      f"{body[:200].decode('utf-8', 'replace')!r}")
    return df.loc[df["catflags"] == 0, COLUMNS].reset_index(drop=True).astype(
        {c: float for c in COLUMNS if c != "filtercode"})


def cone_search(coord: SkyCoord, radius_arcsec: float,
                gaia_id=None) -> pd.DataFrame:
    """Good ZTF epochs (columns ``COLUMNS``) of every object in the cone.

    An empty table means a service answered and has no data there; if none
    answered, :class:`ZtfUnavailable` is raised.
    """
    errors = []
    for service, label, query in (("snad", "SNAD", _from_snad),
                                  ("irsa", "IRSA", _from_irsa)):
        if service == "irsa" and not is_down("irsa"):
            print_info(f"Trying IRSA instead (up to {IRSA_TIME_LIMIT} s)...",
                       gaia_id, "ZTF")
        try:
            return guarded(service, query, coord, radius_arcsec)
        except ServiceDown as exc:
            errors.append(str(exc))
        except Exception as exc:                                # noqa: BLE001
            errors.append(f"{label}: {type(exc).__name__}: {exc}")
            print_warning(f"ZTF query via {label} failed: "
                          f"{type(exc).__name__}: {exc}", gaia_id, "ZTF")
    raise ZtfUnavailable("No ZTF service answered – run again later. "
                         + "; ".join(errors))
