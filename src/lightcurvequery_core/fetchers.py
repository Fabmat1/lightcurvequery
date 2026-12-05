"""
All “getXXXlc” functions live here.  They are copied verbatim from the original
script, with only one change: the utility helpers are imported relatively
(`from .utils import magtoflux, …`).
"""
from __future__ import annotations

# --- keep original imports ---------------------------------------------------
import gzip
import io
import os
import re
import time
import zipfile
import traceback
import subprocess
from io import StringIO
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import requests
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time  # noqa: F401 (used in the untouched code)
from astroquery.exceptions import InvalidQueryError
from astroquery.mast import Catalogs, Observations, Tesscut
from gatspy import periodic                                    # noqa: F401
from ztfquery import lightcurve

from .utils import (
    bcolors,
    magtoflux,
    magerr_to_fluxerr,
    ensure_directory_exists,
    patch_lightkurve_stdout,
    MAST_DOWNLOAD_LOCK,
)
from .resolve import (
    coord_at_epoch,
    dr2_source_id,
    dr3_source_id,
    resolve_gaia_coord,
)
from .services import HTTP_TIMEOUT, ServiceDown, busy_retry_get, guarded, vizier
from .terminal_style import *

# Has to run before the first fetcher thread starts: lightkurve would otherwise
# yank sys.stdout out from under the other threads mid-download.
patch_lightkurve_stdout()

import json


ATLASBASEURL = "https://fallingstar-data.com/forcedphot"
CACHE_FILE = Path.home() / ".atlas_forcedphot_cache.json"



def opentessfile(flist):
    if isinstance(flist, str):
        flist = [flist]
    crowdsap = []
    with fits.open(flist[0]) as TESSdata:
        data = TESSdata[1].data
        BJD = np.array(data['TIME'])
        flux = np.array(data['PDCSAP_FLUX'])
        err_flux = np.array(data['PDCSAP_FLUX_ERR'])
        err_flux = err_flux / np.nanmean(flux)
        flux = flux / np.nanmean(flux)
        header = TESSdata[1].header
        crowdsap.append(header['CROWDSAP'])

        if len(flist) > 1:
            for i in range(1, len(flist)):
                with fits.open(flist[i]) as TESSdata:
                    data = TESSdata[1].data
                    BJD = np.append(BJD, np.array(data['TIME']))
                    f = np.array(data['PDCSAP_FLUX'])
                    ef = np.array(data['PDCSAP_FLUX_ERR'])
                    flux = np.append(flux, f / np.nanmean(f))
                    err_flux = np.append(err_flux, ef / np.nanmean(f))
                    header = TESSdata[1].header
                    crowdsap.append(header['CROWDSAP'])

    err_flux = err_flux / np.nanmean(flux)
    flux = flux / np.nanmean(flux)

    bjd = np.array(BJD)
    flux = np.array(flux)
    flux_err = np.array(err_flux)
    crowdsap = np.array(crowdsap)
    return bjd, flux, flux_err, crowdsap

def get_tic(gaia_id) -> str:
    """Return the TIC id of a Gaia DR4 source.

    TIC-8 stores Gaia *DR2* source_ids, so the DR4 id is translated through the
    archive's neighbourhood tables first.  Lookup order, each step skipped
    instantly once its service is known to be down:

        1. MAST TIC cone search at the J2000 position; prefer the entry whose
           GAIA column is our DR2 id, else the nearest one within 3″
        2. MAST TIC query by DR2 id
        3. VizieR IV/39/tic82 on the first live mirror

    Returns the TIC id as a string, or a message starting with ``"No TIC"`` or
    ``"Error"`` (callers check for those).
    """
    dr2 = dr2_source_id(gaia_id)
    errors: list[str] = []
    answered = False          # did at least one service give a real answer?

    # 1) MAST cone search ------------------------------------------------
    try:
        coord = coord_at_epoch(gaia_id, 2000.0, instrument="TESS")
        nearby = guarded("mast", Catalogs.query_region, coord,
                         radius=5 * u.arcsec, catalog="TIC")
        answered = True
        if len(nearby) > 0:
            if dr2 is not None and "GAIA" in nearby.colnames:
                hits = [i for i, g in enumerate(nearby["GAIA"])
                        if str(g).strip() == dr2]
                if hits:
                    return str(nearby["ID"][hits[0]])
            nearby.sort("dstArcSec")
            if float(nearby["dstArcSec"][0]) <= 3.0:
                tic_id = str(nearby["ID"][0])
                print_warning(
                    f"No Gaia cross-match in TIC-8; using nearest TIC {tic_id} "
                    f"at {float(nearby['dstArcSec'][0]):.2f}\".", gaia_id, "TESS")
                return tic_id
    except Exception as e:                                      # noqa: BLE001
        errors.append(f"MAST cone: {type(e).__name__}: {e}")

    # 2) MAST by Gaia DR2 id ---------------------------------------------
    if dr2 is not None:
        try:
            res = guarded("mast", Catalogs.query_criteria, catalog="TIC", GAIA=dr2)
            answered = True
            if len(res) > 0:
                return str(res["ID"][0])
        except Exception as e:                                  # noqa: BLE001
            errors.append(f"MAST by GAIA: {type(e).__name__}: {e}")

        # 3) VizieR (any live mirror) ------------------------------------
        viz = vizier(columns=["GAIA", "TIC"], row_limit=5)
        if viz is not None:
            try:
                res = guarded("vizier", viz.query_constraints,
                              catalog="IV/39/tic82", GAIA=dr2)
                answered = True
                if res and len(res[0]) > 0:
                    return str(res[0]["TIC"][0])
            except Exception as e:                              # noqa: BLE001
                errors.append(f"VizieR: {type(e).__name__}: {e}")

    if errors and not answered:
        return "Error during query: " + "; ".join(errors)
    return "No TIC found for Gaia ID: {}".format(gaia_id)



def getztflc(gaia_id, *, inner_arcsec: float = 5.0, outer_arcsec: float = 20.0,
             do_preview: bool = False):
    from astropy import units as u
    from .plotting import plot_sky_coords_window        # local import avoids circularity

    coord = resolve_gaia_coord(gaia_id, instrument="ZTF")
    print_info(f"Getting ZTF data (outer radius {outer_arcsec}″)...", gaia_id, "ZTF")

    lcq = lightcurve.LCQuery().from_position(coord.ra.deg, coord.dec.deg, outer_arcsec)

    try:
        if str(lcq.data['ra'].mean()).lower() == "nan":
            print_warning(f"No ZTF data available for this star!", gaia_id)
            if not os.path.isdir(f"lightcurves/{gaia_id}"):
                os.mkdir(f"lightcurves/{gaia_id}")
            with open(f"lightcurves/{gaia_id}/ztf_lc.txt", "w") as file:
                file.write("NaN, NaN, NaN, NaN, NaN, NaN, NaN")
            return False
    except KeyError as e:
        #print(lcq.data)
        print_error(f"Exception while calling getztflc with gid={gaia_id}:\n{traceback.format_exc()}", gaia_id, "ZTF")
        return False

    
    tbl = lcq.data[np.isfinite(lcq.data['ra']) & np.isfinite(lcq.data['dec'])]
    zc = SkyCoord(ra=tbl['ra'], dec=tbl['dec'], unit='deg', frame='icrs')

    # 2) Filter out any bad/missing RA or DEC
    mask_finite = np.isfinite(tbl['ra']) & np.isfinite(tbl['dec'])
    if not np.any(mask_finite):
        print_warning(f"All RA/DEC values are invalid — skipping.", gaia_id, "ZTF")
        return False

    tbl = tbl[mask_finite]
    n_removed = len(mask_finite) - np.count_nonzero(mask_finite)
    if n_removed:
        print_info(f"Filtered out {n_removed} rows with invalid coordinates", gaia_id, "ZTF")

    idx_closest = np.argmin(zc.separation(coord))
    closest_coord = zc[idx_closest]
    mask_keep = zc.separation(closest_coord) < inner_arcsec * u.arcsec
    filtered_tbl = tbl[mask_keep]

    if do_preview:
        plot_sky_coords_window(gaia_id, zc, coord, arcsec_radius=inner_arcsec)

    print_info(f"Best match {zc.separation(coord)[idx_closest].arcsec:.2f}″; "
          f"keeping {len(filtered_tbl)} points within {inner_arcsec}″.", gaia_id, "ZTF")

    mask = filtered_tbl["catflags"] == 0

    data = filtered_tbl[mask]
    dates = data["mjd"].to_numpy()

    if len(dates) == 0:
        print_warning(f"No ZTF data available for this star!", gaia_id, "ZTF")
        if not os.path.isdir(f"lightcurves/{gaia_id}"):
            os.mkdir(f"lightcurves/{gaia_id}")
        with open(f"lightcurves/{gaia_id}/ztf_lc.txt", "w") as file:
            file.write("NaN, NaN, NaN, NaN, NaN, NaN, NaN")
        return False
    else:
        print_info(f"Got {len(dates)} samples of ZTF data", gaia_id, "ZTF")
    mags = data["mag"].to_numpy()
    mag_err = data["magerr"].to_numpy()
    filters = data["filtercode"].to_numpy()

    flx = np.zeros_like(mags, dtype=float)
    flx_err = np.zeros_like(mag_err, dtype=float)

    for fil in np.unique(filters):
        mask = (filters == fil) & np.isfinite(mags) & np.isfinite(mag_err)

        flx[mask] = magtoflux(mags[mask])
        flx_err[mask] = magerr_to_fluxerr(mags[mask], mag_err[mask])

        median_flux = np.median(flx[mask])
        flx[mask] /= median_flux
        flx_err[mask] /= median_flux

    table = pd.DataFrame({"mjd": dates, "flx": flx, "flx_err": flx_err, "filter": filters})
    if not os.path.isdir(f"lightcurves/{gaia_id}"):
        os.mkdir(f"lightcurves/{gaia_id}")
    table.to_csv(f"lightcurves/{gaia_id}/ztf_lc.txt", index=False, header=False)
    print_success(f"ZTF data saved!", gaia_id, "ZTF")
    return True


def _load_atlas_cache() -> dict:
    if CACHE_FILE.exists():
        try:
            with open(CACHE_FILE, "r") as fh:
                return json.load(fh)
        except Exception:
            pass                       # corrupt file → start with empty cache
    return {}


def _save_atlas_cache(cache: dict) -> None:
    try:
        with open(CACHE_FILE, "w") as fh:
            json.dump(cache, fh)
    except Exception as exc:
        print_warning(f"Warning: could not write ATLAS cache: {exc}", None, "ATLAS")
# ---------------------------------------------------------------------------

def getatlaslc(gaia_id):
    """
    Retrieve an ATLAS forced–photometry light-curve.

    • A small JSON cache in ~/.atlas_forcedphot_cache.json remembers
      {gaia_id : task_id}.  
    • If the result for a cached task already exists we download it
      immediately – no new queue entry is created.  
    • Finished tasks stay in the cache so that subsequent runs will keep
      re-using the same task/result.  The entry is purged only when both
      the queue record *and* the result file have vanished on the server.  
    • Polling is limited to 20 minutes.
    """
    print_info(f"Getting ATLAS data…", gaia_id, "ATLAS")

    token = os.environ.get("ATLASFORCED_SECRET_KEY")
    if not token:
        # Try loading from ~/.atlaskey file
        atlas_key_path = os.path.expanduser("~/.atlaskey")
        if os.path.exists(atlas_key_path):
            try:
                with open(atlas_key_path, 'r') as f:
                    token = f.read().strip()
                if token:
                    print_info(f"Using token from ~/.atlaskey", gaia_id, "ATLAS")
                else:
                    token = None
            except Exception as e:
                print_warning(f"Error reading ~/.atlaskey: {e}", gaia_id, "ATLAS")
                token = None
        
        if not token:
            print_warning("GENERATE AN ATLAS TOKEN AND ADD IT TO YOUR shell rc FILE:", gaia_id, "ATLAS")
            print_warning('   export ATLASFORCED_SECRET_KEY="YOURTOKEN"', gaia_id, "ATLAS")
            print_warning("OR save it to ~/.atlaskey:", gaia_id, "ATLAS")
            print_warning('   echo "YOURTOKEN" > ~/.atlaskey', gaia_id, "ATLAS")
            return False
    else:
        print_info(f"ATLAS: Using stored token", gaia_id, "ATLAS")

    headers = {"Authorization": f"Token {token}", "Accept": "application/json"}
    cache = _load_atlas_cache()

    task_id: str | None = cache.get(str(gaia_id))
    task_url: str | None = None
    result_url: str | None = None

    # ---------------------------------------------------------------------
    # 1) ——— Try to reuse a cached task ————————————————————————————————
    if task_id:
        task_url = f"{ATLASBASEURL}/queue/{task_id}/"
        result_url = f"{ATLASBASEURL}/static/results/job{task_id}.txt"
        print_info(f"Found cached task {task_id}", gaia_id, "ATLAS")

        # 1a) Does the results file still exist?
        with requests.Session() as s:
            head = s.head(result_url, headers=headers, timeout=HTTP_TIMEOUT)
        if head.status_code == 200:
            print_info(f"Result already on server – downloading", gaia_id, "ATLAS")
            # go straight to the download step further below
        else:
            # 1b) Results file is gone – check if the queue entry still exists
            with requests.Session() as s:
                r = s.get(task_url, headers=headers, timeout=HTTP_TIMEOUT)

            if r.status_code == 404:
                print_info(f"Cached task vanished on server – "
                      "submitting a new one", gaia_id, "ATLAS")
                cache.pop(str(gaia_id), None)
                _save_atlas_cache(cache)
                task_id = None
                task_url = None
                result_url = None
            else:
                # keep polling this existing task
                result_url = None
    # ---------------------------------------------------------------------
    # 2) ——— Submit a new task if necessary ————————————————————————————
    if task_url is None:
        coord = resolve_gaia_coord(gaia_id, instrument="ATLAS")
        while True:
            with requests.Session() as s:
                resp = s.post(f"{ATLASBASEURL}/queue/",
                              headers=headers,
                              data=dict(ra=coord.ra.deg,
                                        dec=coord.dec.deg,
                                        mjd_min=0,
                                        use_reduced=True),
                              timeout=HTTP_TIMEOUT)

            if resp.status_code == 201:
                task_url = resp.json()["url"]
                task_id = task_url.rstrip("/").split("/")[-1]
                cache[str(gaia_id)] = task_id
                _save_atlas_cache(cache)
                print_info(f"The task URL is {task_url}", gaia_id, "ATLAS")
                break

            elif resp.status_code == 429:
                detail = resp.json()["detail"]
                m_sec = re.search(r"available in (\d+) seconds", detail)
                m_min = re.search(r"available in (\d+) minutes", detail)
                wait = int(m_sec.group(1)) if m_sec else \
                       int(m_min.group(1)) * 60 if m_min else 10
                print_warning(f"429 Too Many Requests – waiting {wait}s", gaia_id, "ATLAS")
                time.sleep(wait)
            else:
                print_error(f"ERROR {resp.status_code}\n{resp.text}", gaia_id, "ATLAS")
                return False
    # ---------------------------------------------------------------------
    # 3) ——— Poll the task until it finishes (unless result_url already set)
    if result_url is None:
        t0 = time.monotonic()
        taskstarted_printed = False

        while True:
            if time.monotonic() - t0 > 1200:          # 20-min timeout
                print_error(f"Timed-out after 20 min; will try later.", gaia_id, "ATLAS")
                return False

            with requests.Session() as s:
                r = s.get(task_url, headers=headers, timeout=HTTP_TIMEOUT)

            if r.status_code != 200:
                print_error(f"ERROR {r.status_code}\n{r.text}", gaia_id, "ATLAS")
                return False

            data = r.json()
            if data["finishtimestamp"]:
                result_url = data["result_url"]
                print_info(f"Task is complete with results at {result_url}", gaia_id, "ATLAS")
                break
            elif data["starttimestamp"]:
                if not taskstarted_printed:
                    print_info(f"Task is running (started at {data['starttimestamp']})", gaia_id, "ATLAS")
                    taskstarted_printed = True
                time.sleep(2)
            else:
                print_info(f"Waiting for job to start "
                      f"(queued at {data['timestamp']})", gaia_id, "ATLAS")
                time.sleep(4)
    # ---------------------------------------------------------------------
    # 4) ——— Download the result text and write atlas_lc.txt ————————
    with requests.Session() as s:
        textdata = s.get(result_url, headers=headers,
                         timeout=(5, 300)).text

    df = pd.read_csv(StringIO(textdata.replace("###", "")), sep=r"\s+")

    #print(f" Got {len(df)} points of ATLAS data!")

    # --------------- quality mask (unchanged) ----------------------------
    with np.errstate(divide='ignore', invalid='ignore'):
        snr = np.abs(df["uJy"]) / np.abs(df["duJy"])
        snr = np.nan_to_num(snr, nan=0, posinf=0, neginf=0)
    
    good = (
         (df["uJy"] > 0) &
         (df["m"] > 0) &
         (df["err"] == 0) &
         (snr > 3)
    #     (df["duJy"] < 1e4) &
    #     (df["x"].between(100, 10460)) &
    #     (df["y"].between(100, 10460)) &
    #     (df["maj"].between(1.6, 5)) &
    #     (df["min"].between(1.6, 5)) &
    #     (df["apfit"].between(-1, -0.1)) &
    #     (df["mag5sig"] > 17) &
    #     (df["Sky"] > 17)
    )
    df = df[good].reset_index(drop=True)

    table = df[["MJD", "uJy", "duJy", "F"]].rename(
    columns={"MJD": "mjd", "uJy": "flx",
             "duJy": "flx_err", "F": "filter"}
    )

    # Only convert numeric columns
    numeric_cols = ["mjd", "flx", "flx_err"]
    table[numeric_cols] = table[numeric_cols].astype(float)

    for f in table["filter"].unique():
        m = table["filter"] == f
        med = np.median(table.loc[m, "flx"])
        table.loc[m, "flx"]     /= med
        table.loc[m, "flx_err"] /= med

    outdir = f"lightcurves/{gaia_id}"
    os.makedirs(outdir, exist_ok=True)
    table.to_csv(f"{outdir}/atlas_lc.txt", index=False, header=False)
    print_success(f" {len(table)} points of ATLAS data saved! ({sum(~good)} discarded)", gaia_id, "ATLAS")

    # Keep the finished task in the cache so it can be re-used next time
    # (nothing to do – we never removed it).
    return True

def getbglc(gaia_id):
    # Define current directory path
    current_dir = Path.cwd()

    # Check for the environment variable
    script_location = os.environ.get("BLACKGEM_QUERYSCRIPT_LOCATION")
    
    # If set to DISABLED, silently skip without any warnings
    if script_location == "DISABLED":
        return False
    
    # If not set, warn the user and provide instructions
    if script_location is None:
        print_warning(
            "BLACKGEM_QUERYSCRIPT_LOCATION environment variable is not set. "
            "Please set it to the path of query_fullsource.py to enable BlackGEM queries. "
            "Set it to 'DISABLED' to mute this warning.",
            gaia_id,
            "BLACKGEM"
        )
        return False
    
    # Expand the path (handles ~ and environment variables within the path)
    script_path = os.path.expanduser(os.path.expandvars(script_location))
    
    # Check if the script exists
    if not os.path.isfile(script_path):
        print_error(
            f"BlackGEM query script not found at: {script_path}",
            gaia_id,
            "BLACKGEM"
        )
        return False

    # Define input and output file paths
    lightcurve_dir = current_dir / "lightcurves" / gaia_id
    output_csv = lightcurve_dir / "output.csv"
    output_txt = lightcurve_dir / "bg_lc.txt"

    # Construct the command to run the query script
    command = [
        "python",
        script_path,
        str(output_csv),
        "--source_ids",
        gaia_id,
        "--output_type",
        "detections"
    ]

    try:
        # Execute the command without printing anything
        subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    except subprocess.CalledProcessError:
        print_error(f"You have no access to the BlackGEM database.", gaia_id, "BLACKGEM")
        return False

    try:
        # Read the generated output.csv
        df = pd.read_csv(output_csv)

        # Keep only the desired columns in the specified order
        cols = ["MJD_OBS", "FNU_OPT", "FNUERRTOT_OPT", "FILTER"]
        df_selected = df[cols]
        if len(df_selected) <= 10:
            print_error(f"Not enough BlackGEM data ({len(df_selected)}) to save.", gaia_id, "BLACKGEM")
            raise FileNotFoundError
        elif len(df_selected) < 50:
            print_warning(f"Warning: Only {len(df_selected)} BlackGEM data points available.", gaia_id, "BLACKGEM")

        # Save the DataFrame to bg_lc.txt without headers and index
        df_selected.to_csv(output_txt, sep=",", header=False, index=False)
        print_success(f"Got BlackGEM data!", gaia_id, "BLACKGEM")
        os.remove(output_csv)
        return True
    except FileNotFoundError:
        if not os.path.isdir(f"lightcurves/{gaia_id}"):
            os.mkdir(f"lightcurves/{gaia_id}")
        with open(f"lightcurves/{gaia_id}/bg_lc.txt", "w") as file:
            file.write("NaN, NaN, NaN, NaN, NaN, NaN, NaN")
        print_error(f"No BlackGEM data found!", gaia_id, "BLACKGEM")
        return False


def gettesslc(gaia_id):
    print_info(f"Getting MAST data...", gaia_id, "TESS")
    tic = get_tic(gaia_id)


    if "No TIC" in tic or "Error" in tic:
        print_error(f"Invalid TIC: {tic}.", gaia_id, "TESS")
        if not os.path.isdir(f"lightcurves/{gaia_id}"):
            os.mkdir(f"lightcurves/{gaia_id}")
        with open(f"lightcurves/{gaia_id}/tess_lc.txt", "w") as file:
            file.write("NaN, NaN, NaN, NaN, NaN, NaN, NaN")
        return False
    else:
        print_info(f"TIC is {tic}.", gaia_id, "TESS")

    obsTable = Observations.query_criteria(dataproduct_type="timeseries",
                                           project="TESS",
                                           target_name=tic)

    try:
        data = Observations.get_product_list(obsTable)
    except InvalidQueryError as e:
        print_warning(f"No TESS lightcurve available!", gaia_id, "TESS")
        if not os.path.isdir(f"lightcurves/{gaia_id}"):
            os.mkdir(f"lightcurves/{gaia_id}")
        with open(f"lightcurves/{gaia_id}/tess_lc.txt", "w") as file:
            file.write("NaN, NaN, NaN, NaN, NaN, NaN, NaN")
        return False

    times = []
    fluxes = []
    flux_errors = []
    crowdsaps = []

    print_info(f" Looking for short cadence data...", gaia_id, "TESS")
    with MAST_DOWNLOAD_LOCK:
        short_c_lc = Observations.download_products(data, productSubGroupDescription="FAST-LC")

    used_paths = []
    if short_c_lc is not None:
        for s in short_c_lc["Local Path"]:
            t2, f2, ef2, cs2 = opentessfile(s)
            times.append(t2)
            fluxes.append(f2)
            flux_errors.append(ef2)
            crowdsaps.append(cs2)
            used_paths.append(s.replace("-a_fast-lc.fits", "-s_lc.fits").replace("-a_fast", "-s"))

    print_info(f"Looking for long cadence data...", gaia_id, "TESS")
    with MAST_DOWNLOAD_LOCK:
        long_c_lc = Observations.download_products(data, productSubGroupDescription="LC")

    if long_c_lc is not None:
        for l in long_c_lc["Local Path"]:
            if l in used_paths:
                print_info(f"Short cadence data used already for TESS, skipping the long cadence data: {l}", gaia_id, "TESS")
                continue
            t1, f1, ef1, cs1 = opentessfile(l)
            times.append(t1)
            fluxes.append(f1)
            flux_errors.append(ef1)
            crowdsaps.append(cs1)

    print_info(f"Looking for FFIs...", gaia_id, "TESS")
    # Query TESScut by TIC: MAST only resolves Gaia designations by forwarding
    # to SIMBAD, so stars missing from SIMBAD used to silently report zero FFIs.
    # Going through the TESScut API also avoids lightkurve's CAOM cone search,
    # which stalls for the full astroquery timeout on high-sector-count targets.
    try:
        sectors = Tesscut.get_sectors(objectname=f"TIC {tic}")
    except Exception as e:
        sectors = None
        print_warning(f"FFI sector lookup failed: {e}", gaia_id, "TESS")
    if sectors is not None:
        print_info(f"{len(sectors)} FFI datasets found!", gaia_id, "TESS")
        if len(sectors) > 0:
            print_warning(f"Downloading TESS FFIs is not implemented yet, sorry!", gaia_id, "TESS") #TODO: implement downloading

    try:
        times = np.concatenate(times)
        flux = np.concatenate(fluxes)
        flux_error = np.concatenate(flux_errors)

        # ----------------------------------------------------------- CROWD SAP
        # ``crowdsaps`` holds one numpy array *per* downloaded FITS file.
        # Flatten it and compute the average so that downstream code
        # (periodograms / light-curve panels) can show this number.
        if crowdsaps:
            try:
                avg_crowd = float(np.nanmean(np.concatenate(crowdsaps)))
            except Exception:
                avg_crowd = np.nan
        else:
            avg_crowd = np.nan
        
        # Persist the value next to the light-curve file so that it
        # can be picked up later without having to re-open the FITSes.
        with open(f"lightcurves/{gaia_id}/tess_crowdsap.txt", 'w') as fh:
            fh.write(f"{avg_crowd:.6f}\n")
        print_success(f"Got {len(times)} datapoints", gaia_id, "TESS")
    except ValueError:
        if not os.path.isdir(f"lightcurves/{gaia_id}"):
            os.mkdir(f"lightcurves/{gaia_id}")
        with open(f"lightcurves/{gaia_id}/tess_lc.txt", "w") as file:
            file.write("NaN, NaN, NaN, NaN, NaN, NaN, NaN")
        print_error("TESS data error!", gaia_id, "TESS")
        return False


    if len(times) > 0:
        mask = np.logical_and(np.logical_and(~np.isnan(times), ~np.isnan(flux)), ~np.isnan(flux_error))
        times = times[mask]
        flux = flux[mask]
        flux_error = flux_error[mask]

        sorted_indices = np.argsort(times)
        times = times[sorted_indices]
        flux = flux[sorted_indices]
        flux_error = flux_error[sorted_indices]
        if not os.path.isdir(f"lightcurves/{gaia_id}"):
            os.mkdir(f"lightcurves/{gaia_id}")
        np.savetxt(f"lightcurves/{gaia_id}/tess_lc.txt", np.vstack((times, flux, flux_error)).T, delimiter=",")
        return True
    else:
        if not os.path.isdir(f"lightcurves/{gaia_id}"):
            os.mkdir(f"lightcurves/{gaia_id}")
        with open(f"lightcurves/{gaia_id}/tess_lc.txt", "w") as file:
            file.write("NaN, NaN, NaN, NaN, NaN, NaN, NaN")
        print_error("No TESS data found!", gaia_id, "TESS")
        return False


# ---------------------------------------------------------------------------
#                          Gaia epoch photometry
# ---------------------------------------------------------------------------
GAIA_DATALINK_URL = "https://gea.esac.esa.int/data-server/data"
GAIA_TIME_OFFSET = 2455197.5           # Gaia epoch times are BJD(TCB) - this
GAIA_DATALINK_TIMEOUT = (5, 180)       # products can take minutes after DR4
_GAIA_BANDS = ("G", "BP", "RP")


class _NoData(Exception):
    """The service answered, but has no epoch photometry for this source."""


def _unpack_payload(content: bytes) -> bytes:
    """DataLink products may come gzip'ed or zipped – return the raw table."""
    if content[:2] == b"\x1f\x8b":
        return gzip.decompress(content)
    if content[:4] == b"PK\x03\x04":
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            names = [n for n in zf.namelist() if not n.endswith("/")]
            if not names:
                raise _NoData("empty archive")
            return _unpack_payload(zf.read(names[0]))
    return content


def _datalink_epoch_photometry(source_id: str, release: str) -> Table:
    """Fetch one source's epoch photometry from the Gaia archive DataLink."""
    base = {
        "RETRIEVAL_TYPE": "EPOCH_PHOTOMETRY",
        "ID": f"Gaia {release} {source_id}",
        "RELEASE": f"Gaia {release}",
        "FORMAT": "VOTABLE",
    }

    def get(params):
        # brief retries: the archive drops connections / answers 429 under load
        return busy_retry_get(GAIA_DATALINK_URL, params,
                              timeout=GAIA_DATALINK_TIMEOUT, attempts=2, wait=3)

    def fetch():
        # current server: DATAMODEL_STANDARD; fall back to no DATA_STRUCTURE
        # only if that value is rejected (network errors propagate at once)
        r = get({**base, "DATA_STRUCTURE": "DATAMODEL_STANDARD"})
        if r.status_code == 400:
            r = get(base)
        if r.status_code in (204, 404):
            raise _NoData(f"HTTP {r.status_code}")
        if r.status_code == 400:
            raise _NoData(f"server rejected the request: {r.text[:200]}")
        r.raise_for_status()
        return r.content

    content = guarded("gaia_datalink", fetch)
    if not content:
        raise _NoData("empty response")
    raw = _unpack_payload(content)
    if not raw.lstrip()[:200].upper().startswith((b"<?XML", b"<VOTABLE")):
        raise _NoData(raw[:200].decode("utf-8", "replace").strip() or "no table")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")         # VOTable unit/UCD chatter
        tbl = Table.read(io.BytesIO(raw), format="votable")
    if len(tbl) == 0:
        raise _NoData("empty table")
    return tbl


def _flatten(col, dtype, fill) -> np.ndarray:
    """Column → flat array; copes with variable-length array cells."""
    a = np.ma.asarray(col)
    if a.dtype == object:
        parts = [np.ma.filled(np.ma.asarray(x).astype(dtype), fill).ravel()
                 for x in a]
        return np.concatenate(parts) if parts else np.array([], dtype=dtype)
    return np.ma.filled(a.astype(dtype), fill).ravel()


def _as_float(col) -> np.ndarray:
    return _flatten(col, float, np.nan)


def _as_bool(col) -> np.ndarray:
    return _flatten(col, bool, False)


def _to_gaia_time(t: np.ndarray, unit=None) -> np.ndarray:
    """Bring any time convention to BJD - 2455197.5 (what plotting expects)."""
    finite = t[np.isfinite(t)]
    if finite.size == 0:
        return t
    med = float(np.median(finite))
    if med > 2.0e6:                     # full (B)JD
        return t - GAIA_TIME_OFFSET
    if med > 3.0e4:                     # (B)MJD
        return t + 2400000.5 - GAIA_TIME_OFFSET
    return t                            # already Gaia time


def _normalise_epoch_photometry(tbl: Table, source_id=None) -> pd.DataFrame:
    """Turn a DataLink/VizieR epoch-photometry table into time/flux/err/band.

    Understands the DR4 DATAMODEL_STANDARD layout (one row per transit with
    ``g_obs_time``/``g_flux``/``g_flux_error`` and the BP/RP equivalents, empty
    where a band has no measurement), the IVOA long layout (a ``band`` column),
    per-source array columns, and VizieR I/355/epphot (``TimeG``/``FG``/…).
    """
    cols = {c.lower(): c for c in tbl.colnames}

    def col(*names):
        for n in names:
            if n in cols:
                return tbl[cols[n]]
        return None

    if source_id is not None and "source_id" in cols:
        sel = np.asarray(tbl[cols["source_id"]]).astype(str) == str(source_id)
        if sel.any():
            tbl = tbl[sel]

    frames: list[pd.DataFrame] = []

    # ---- long format ---------------------------------------------------
    band = col("band")
    if band is not None and col("time", "obs_time") is not None and col("flux") is not None:
        t = _as_float(col("time", "obs_time"))
        f = _as_float(col("flux"))
        e = col("flux_error", "flux_err", "e_flux")
        e = _as_float(e) if e is not None else np.full_like(f, np.nan)
        keep = np.ones(len(t), dtype=bool)
        for flag in ("rejected_by_photometry", "rejected_by_variability"):
            c = col(flag)
            if c is not None:
                keep &= ~_as_bool(c)
        bands = np.array([b.decode() if isinstance(b, bytes) else str(b)
                          for b in np.ma.filled(np.asarray(band).astype(str), "")])
        bands = np.char.upper(np.char.strip(bands))
        frames.append(pd.DataFrame({"time": t, "flux": f, "flux_error": e,
                                    "band": bands})[keep])

    # ---- wide / Gaia data-model format ---------------------------------
    else:
        for b in _GAIA_BANDS:
            p = b.lower()
            tc = col(f"{p}_transit_time", f"{p}_obs_time", f"{p}_time",
                     f"time{p}")
            fc = col(f"{p}_transit_flux", f"{p}_flux", f"f{p}")
            if tc is None or fc is None:
                continue
            ec = col(f"{p}_transit_flux_error", f"{p}_flux_error",
                     f"{p}_transit_flux_err", f"e_f{p}")
            t, f = _as_float(tc), _as_float(fc)
            e = _as_float(ec) if ec is not None else np.full_like(f, np.nan)
            keep = np.ones(len(t), dtype=bool)
            for flag in (f"variability_flag_{p}_reject",
                         f"photometry_flag_{p}_reject"):
                c = col(flag)
                if c is not None and _as_bool(c).size == keep.size:
                    keep &= ~_as_bool(c)
            frames.append(pd.DataFrame({"time": t, "flux": f, "flux_error": e,
                                        "band": b})[keep])

    if not frames:
        raise ValueError("Unrecognised Gaia epoch photometry layout; columns: "
                         + ", ".join(tbl.colnames))

    df = pd.concat(frames, ignore_index=True)
    df["time"] = _to_gaia_time(df["time"].to_numpy(dtype=float))
    df = df[np.isfinite(df["time"]) & np.isfinite(df["flux"])]
    return df.sort_values("time").reset_index(drop=True)


def _dza_epoch_photometry(source_id: str) -> Table:
    """Gaia DR4 epoch photometry from the DZA bulk mirror (range requests)."""
    try:
        import pyarrow  # noqa: F401
    except ImportError as exc:
        raise ServiceDown("needs pyarrow (pip install pyarrow)") from exc
    from . import dza

    try:
        tbl = guarded("dza", dza.epoch_photometry, source_id)
    except dza.DzaNoData as exc:
        raise _NoData(str(exc)) from exc
    if tbl.num_rows == 0:
        raise _NoData("no rows")
    return Table.from_pandas(tbl.to_pandas())


def _vizier_epoch_photometry(dr3_id: str) -> Table:
    """Gaia DR3 epoch photometry from VizieR I/355/epphot (any live mirror)."""
    viz = vizier(columns=["Source", "TimeG", "TimeBP", "TimeRP", "FG", "FBP",
                          "FRP", "e_FG", "e_FBP", "e_FRP", "noisyFlag"],
                 row_limit=-1, timeout=60)
    if viz is None:
        raise ServiceDown("no VizieR mirror reachable")
    res = guarded("vizier", viz.query_constraints,
                  catalog="I/355/epphot", Source=str(int(dr3_id)))
    if not res or len(res[0]) == 0:
        raise _NoData("no rows")
    return res[0]


def _save_gaia_lc(gaia_id, df: pd.DataFrame | None) -> None:
    os.makedirs(f"lightcurves/{gaia_id}", exist_ok=True)
    if df is None:
        df = pd.DataFrame(columns=["time", "flux", "flux_error", "band"])
    df[["time", "flux", "flux_error", "band"]].to_csv(
        f"lightcurves/{gaia_id}/gaia_lc.txt", index=False, header=False)


def getgaialc(gaia_id):
    """Gaia epoch photometry: DR4 DataLink → DZA mirror (DR4) → DR3 DataLink
    → VizieR (DR3)."""
    print_info("Getting Gaia epoch photometry…", gaia_id, "GAIA")

    def dr3():
        return dr3_source_id(gaia_id)

    attempts = (   # (name, release, fetch)
        ("Gaia DR4 archive", "DR4", lambda: (_datalink_epoch_photometry(gaia_id, "DR4"), gaia_id)),
        ("DZA mirror", "DR4", lambda: (_dza_epoch_photometry(gaia_id), gaia_id)),
        ("Gaia DR3 archive", "DR3", lambda: (_datalink_epoch_photometry(dr3(), "DR3"), dr3())),
        ("VizieR I/355/epphot (DR3)", "DR3", lambda: (_vizier_epoch_photometry(dr3()), dr3())),
    )

    failures: list[str] = []
    outage = False            # did any source fail for reasons other than "no data"?
    for i, (name, release, attempt) in enumerate(attempts):
        try:
            tbl, sid = attempt()
            df = _normalise_epoch_photometry(tbl, sid)
            if len(df) == 0:
                raise _NoData("no valid measurements")
        except _NoData as exc:
            failures.append(f"{name}: no data ({exc})")
            continue
        except ServiceDown as exc:
            outage = True
            failures.append(f"{name}: {exc}")
            continue
        except Exception as exc:                                # noqa: BLE001
            outage = True
            failures.append(f"{name}: {type(exc).__name__}: {exc}")
            continue

        if i:
            print_warning(f"Using {release} epoch photometry from {name} "
                          f"({'; '.join(failures)}).", gaia_id, "GAIA")
        _save_gaia_lc(gaia_id, df)
        counts = ", ".join(f"{b}: {n}" for b, n in df["band"].value_counts().items())
        print_success(f"Saved {len(df)} Gaia epoch measurements ({counts})",
                      gaia_id, "GAIA")
        return True

    print_error("No Gaia epoch photometry found!\n  " + "\n  ".join(failures),
                gaia_id, "GAIA")
    if outage:
        # do not cache an outage as "no data" – the next run should retry
        stale = f"lightcurves/{gaia_id}/gaia_lc.txt"
        if os.path.isfile(stale) and os.path.getsize(stale) == 0:
            os.remove(stale)
    else:
        _save_gaia_lc(gaia_id, None)
    return False


# the “do nothing” placeholder
def getnone(gaia_id):
    return False


# expose a mapping that the rest of the code can import
FETCHERS: dict[str, Callable[[str], bool]] = {
    "TESS": gettesslc,
    "ZTF": getztflc,
    "ATLAS": getatlaslc,
    "Gaia": getgaialc,
    "BlackGEM": getbglc,
}