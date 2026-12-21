"""
Fast-fail helpers for the remote services lightcurvequery depends on.

Every survey thread used to wait out the full astroquery/requests timeout of
a service that was simply dead (CDS/VizieR has been unreachable for weeks).
This module gives all callers three things:

* ``HTTP_TIMEOUT`` – a sane (connect, read) timeout for bare ``requests`` calls.
* a per-process *circuit breaker*: the first network failure of a service marks
  it down, every later call (other threads, later targets) skips it instantly.
  ``LCQ_DISABLE_SERVICES=vizier,sesame,...`` pre-marks services as down, which
  is handy to exercise the fallbacks.
* ``vizier()`` – an astroquery ``Vizier`` *instance* bound to the first VizieR
  mirror that actually answers (CDS itself currently returns 404s).

Service names used throughout the package:
    gaia_tap, gaia_datalink, dza, mast, vizier, sesame, snad, irsa
"""

from __future__ import annotations

import os
import socket
import threading
import time
import urllib.error
from typing import Callable, Optional, TypeVar

import requests

from .terminal_style import print_warning

__all__ = [
    "HTTP_TIMEOUT",
    "ServiceDown",
    "is_down",
    "mark_down",
    "is_network_error",
    "busy_retry_get",
    "guarded",
    "vizier",
    "VIZIER_MIRRORS",
]

HTTP_TIMEOUT = (5, 60)          # (connect, read) seconds

VIZIER_MIRRORS = (
    "vizier.cds.unistra.fr",
    "vizier.cfa.harvard.edu",
)
_VIZIER_PROBE_TIMEOUT = (4, 6)

T = TypeVar("T")


class ServiceDown(RuntimeError):
    """Raised instead of calling a service that is known to be unreachable."""


# ────────────────────────────────────────────────────────────────────
# circuit breaker
# ────────────────────────────────────────────────────────────────────
_lock = threading.Lock()
_down: dict[str, str] = {
    name.strip().lower(): "disabled via LCQ_DISABLE_SERVICES"
    for name in os.environ.get("LCQ_DISABLE_SERVICES", "").split(",")
    if name.strip()
}


def is_down(service: str) -> bool:
    with _lock:
        return service in _down


def mark_down(service: str, reason: str = "") -> None:
    """Remember that ``service`` is unreachable; warn the first time only."""
    with _lock:
        if service in _down:
            return
        _down[service] = reason
    print_warning(f"{service} unreachable ({reason or 'network error'}) – "
                  "skipping it for the rest of this run.")


def is_network_error(exc: BaseException) -> bool:
    """True for failures that say 'the service is not there', not 'no data'."""
    if isinstance(exc, (requests.exceptions.ConnectionError,
                        requests.exceptions.Timeout,
                        socket.timeout, TimeoutError, ConnectionError,
                        urllib.error.URLError)):
        return True
    if isinstance(exc, requests.exceptions.HTTPError):
        resp = exc.response
        return resp is not None and resp.status_code >= 500
    # astroquery / astropy sometimes wrap the underlying error in a message
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(s in text for s in ("timed out", "timeout", "connection reset",
                                   "connection refused", "connection aborted",
                                   "name or service not known",
                                   "max retries exceeded", "remote end closed"))


def guarded(service: str, fn: Callable[..., T], *args, **kwargs) -> T:
    """Call ``fn`` unless ``service`` is down; mark it down on network errors."""
    if is_down(service):
        raise ServiceDown(f"{service} is unavailable")
    try:
        return fn(*args, **kwargs)
    except Exception as exc:                                    # noqa: BLE001
        if is_network_error(exc):
            mark_down(service, f"{type(exc).__name__}")
        raise


# ────────────────────────────────────────────────────────────────────
# polite GET for busy-but-alive services (the ESA Gaia archive)
# ────────────────────────────────────────────────────────────────────
# 429 = anonymous per-user job queue full, 5xx = overloaded.  Both usually
# clear within seconds, so retry a little – but not for minutes: a service
# that stays down is the circuit breaker's job.
_RETRY_STATUS = {429, 500, 502, 503, 504}


def busy_retry_get(url: str, params: dict, *, timeout=HTTP_TIMEOUT,
                   attempts: int = 3, wait: float = 4.0,
                   max_wait: float = 10.0) -> requests.Response:
    """``requests.get`` that retries on 429/5xx and dropped connections.

    Honours ``Retry-After`` (capped at ``max_wait``).  Returns the response for
    any other status (callers check it); re-raises the last error otherwise.
    """
    last_exc: Optional[Exception] = None
    for attempt in range(attempts):
        if attempt:
            time.sleep(wait)
        try:
            resp = requests.get(url, params=params, timeout=timeout)
        except (requests.exceptions.ConnectionError,
                requests.exceptions.Timeout) as exc:
            last_exc = exc
            continue
        if resp.status_code not in _RETRY_STATUS:
            return resp
        last_exc = requests.exceptions.HTTPError(
            f"HTTP {resp.status_code} from {url} "
            f"(attempt {attempt + 1}/{attempts})", response=resp)
        retry_after = resp.headers.get("Retry-After", "")
        if retry_after.isdigit():
            wait = min(max(float(retry_after), 1.0), max_wait)
    assert last_exc is not None
    raise last_exc


# ────────────────────────────────────────────────────────────────────
# VizieR mirror selection
# ────────────────────────────────────────────────────────────────────
_vizier_host: Optional[str] = None
_vizier_probed = False
_vizier_lock = threading.Lock()


def _probe_vizier(host: str) -> bool:
    try:
        r = requests.get(
            f"https://{host}/viz-bin/votable",
            params={"-source": "I/355/gaiadr3", "-out.max": 1,
                    "-c": "0 0", "-c.rs": 1},
            timeout=_VIZIER_PROBE_TIMEOUT,
        )
    except Exception:                                           # noqa: BLE001
        return False
    return r.status_code == 200 and b"VOTABLE" in r.content[:2000].upper()


def _vizier_server() -> Optional[str]:
    global _vizier_host, _vizier_probed
    if is_down("vizier"):
        return None
    with _vizier_lock:
        if not _vizier_probed:
            _vizier_probed = True
            for i, host in enumerate(VIZIER_MIRRORS):
                if _probe_vizier(host):
                    _vizier_host = host
                    if i:
                        print_warning(f"VizieR: using mirror {host} "
                                      f"({', '.join(VIZIER_MIRRORS[:i])} not answering).")
                    break
        host = _vizier_host
    if host is None:
        mark_down("vizier", "no mirror answered")
    return host


def vizier(*, columns=("*",), row_limit: int = 50, timeout: int = 20):
    """An astroquery ``Vizier`` instance on a live mirror, or ``None``."""
    host = _vizier_server()
    if host is None:
        return None
    from astroquery.vizier import Vizier
    return Vizier(columns=list(columns), row_limit=row_limit,
                  timeout=timeout, vizier_server=host)
