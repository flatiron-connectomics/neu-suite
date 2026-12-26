"""Bounded retry for transient object-store and DVID failures.

At the scale of a whole-volume copy, connections get reset, throttled or answered with
5xx even after TensorStore's own request-level retries; a shared DVID server answers
overload with 503.

Classification is by message text, since TensorStore raises both ``PERMISSION_DENIED``
and ``UNAVAILABLE`` as ``ValueError``. Permanent markers are checked first and win, so a
403 fails at once, and an unrecognized error is permanent, so a new failure mode
surfaces promptly.

A failed hostname lookup is the node's resolver rather than the store, and such an
outage outlasts the ~15 s the default attempts cover, so it is retried until
``outage_budget`` seconds of backoff have been spent instead.

:mod:`neu_vol.location` and the tensorstore backend retry their own opens, reads and writes,
so a single one of those needs no wrapping. They wait on TensorStore through :func:`wait`,
which gives up on an operation that never finishes; so must any new code that calls
TensorStore directly (:func:`store_call` does both). Wrap a larger unit, such as a block, to repeat
it whole: the calls inside then leave the retrying to it, so attempts do not multiply.

Only wrap operations that are safe to repeat: writing a block to the same region is;
appending to a manifest is not.
"""

from __future__ import annotations

import logging
import os
import random
import threading
import time
from typing import Any, Callable, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

_active = threading.local()             # .inside: this thread is in a with_retry call

#: Environment variable overriding ``STORE_TIMEOUT``, in seconds; 0 waits forever.
STORE_TIMEOUT_ENV = "NEU_STORE_TIMEOUT"
STORE_TIMEOUT = 300.0
#: Bytes per second below which a transfer counts as stuck: a large one gets longer.
SLOWEST_TRANSFER = 1e6

# Checked FIRST — these will not fix themselves, so retrying only wastes time.
PERMANENT_MARKERS = (
    "PERMISSION_DENIED",     # 403: credentials/policy. See aws.ensure_aws_credentials.
    "NOT_FOUND",             # missing object/prefix
    "INVALID_ARGUMENT",      # malformed spec or region
    "FAILED_PRECONDITION",
    "OUT_OF_RANGE",
    "ALREADY_EXISTS",
    "UNAUTHENTICATED",
)

# Retryable: network, throttling, and server-side faults.
TRANSIENT_MARKERS = (
    "UNAVAILABLE",           # tensorstore's bucket for connection failures
    "DEADLINE_EXCEEDED",
    "RESOURCE_EXHAUSTED",    # throttling
    "ABORTED",
    "CURL error",            # transport-level, e.g. curl_code=35
    "Connection reset",
    "Connection refused",
    "Broken pipe",
    "SlowDown",              # S3 throttling
    "InternalError",         # S3 5xx
    "ServiceUnavailable",
    "RequestTimeout",
    "http_response_code='50",  # 500/503

    # DVID, through `requests`, whose status errors read "<code> Server Error: ...".
    "429 Client Error",      # too many requests: DVID/proxy throttling
    "500 Server Error",
    "502 Server Error",
    "503 Server Error",      # DVID's own overload response
    "504 Server Error",
    "Max retries exceeded",  # requests.ConnectionError
    "Connection aborted",
    "Read timed out",
)


# Transient, but retried for longer: DNS, through curl (tensorstore) or requests (DVID).
OUTAGE_MARKERS = (
    "Could not resolve host",
    "curl_code='6'",
    "NameResolutionError",
    "Temporary failure in name resolution",
    "Name or service not known",
)


def is_outage(exc: BaseException) -> bool:
    """Is this a transient failure of the kind that lasts (a DNS lookup)?"""
    return is_transient(exc) and any(m in str(exc) for m in OUTAGE_MARKERS)


def is_transient(exc: BaseException) -> bool:
    """Would retrying this error plausibly succeed?

    Permanent markers take precedence, and an unrecognized error is permanent.
    """
    msg = str(exc)
    if any(m in msg for m in PERMANENT_MARKERS):
        return False
    return any(m in msg for m in TRANSIENT_MARKERS)


class StoreTimeout(TimeoutError):
    """A store operation that did not finish within its time limit. Transient."""


def wait(future: Any, *, nbytes: int = 0, label: str = "", seconds: float | None = None) -> Any:
    """``future.result()`` for a TensorStore future, raising :class:`StoreTimeout` if it takes
    longer than ``seconds`` (default ``STORE_TIMEOUT``) plus the time ``nbytes`` would need at
    ``SLOWEST_TRANSFER``.

    TensorStore's own stall timeout covers a connection that goes silent mid-transfer, but
    not one that stalls while it is being set up, which it would wait on forever.
    """
    limit = float(os.environ.get(STORE_TIMEOUT_ENV) or STORE_TIMEOUT)
    if limit <= 0:
        return future.result()
    limit = max(limit, seconds or 0) + nbytes / SLOWEST_TRANSFER
    start = time.monotonic()
    try:
        return future.result(timeout=limit)
    except TimeoutError:
        if time.monotonic() - start < limit * 0.9:
            raise                                   # the operation's own error, not ours
        future.cancel()
        raise StoreTimeout(f"DEADLINE_EXCEEDED: {label or 'store operation'} not finished "
                           f"after {limit:.0f}s") from None


def store_call(start: Callable[[], Any], *, label: str = "", nbytes: int = 0,
               seconds: float | None = None) -> Any:
    """Start a TensorStore operation, :func:`wait` for it, and retry transient failures.

    ``start`` returns the future and is called again for each attempt. For chunk data use
    the backend's ``read_region`` / ``write_region``, which also reopen the volume: a chunk
    request repeated on the same handle joins the one that is stuck.
    """
    return with_retry(lambda: wait(start(), nbytes=nbytes, label=label, seconds=seconds),
                      label=label)


def with_retry(fn: Callable[[], T], *, attempts: int = 5, base_delay: float = 1.0,
               max_delay: float = 30.0, label: str = "", jitter: bool = True,
               outage_budget: float = 120.0) -> T:
    """Call ``fn``, retrying transient failures with exponential backoff.

    Raises the last exception once ``attempts`` is exhausted, and re-raises a
    permanent error immediately. An outage (see ``OUTAGE_MARKERS``) keeps retrying past
    ``attempts`` until the backoff waited reaches ``outage_budget`` seconds. ``jitter``
    spreads retries across concurrent workers, so many workers hitting one throttle do
    not all return at once.

    Inside another ``with_retry`` on the same thread, ``fn`` is called once and the outer
    call does the retrying.
    """
    if getattr(_active, "inside", False):
        return fn()
    delay, waited, attempt = base_delay, 0.0, 0
    while True:
        attempt += 1
        _active.inside = True
        try:
            return fn()
        except Exception as exc:                    # noqa: BLE001 - classified below
            if not is_transient(exc):
                raise
            outage = is_outage(exc)
            if attempt >= attempts and not (outage and waited < outage_budget):
                raise
            wait = delay * (random.uniform(0.5, 1.5) if jitter else 1.0)
            budget = (f"{waited:.0f}s of {outage_budget:.0f}s waited" if outage
                      else f"attempt {attempt}/{attempts}")
            logger.warning("transient failure%s (%s), retrying in %.1fs: %s",
                           f" on {label}" if label else "", budget, wait, str(exc)[:200])
            time.sleep(wait)
            waited += wait
            delay = min(delay * 2, max_delay)
        finally:
            _active.inside = False
