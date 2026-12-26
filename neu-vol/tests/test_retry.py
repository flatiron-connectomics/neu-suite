"""Transient-failure retry, and the backend cache that reduces exposure to it."""

import os
import subprocess
import sys

import numpy as np
import pytest

from neu_vol import retry
from neu_vol.retry import is_transient, with_retry

# Verbatim from the run that died mid-copy: a TLS reset on the destination.
REAL_TRANSIENT = (
    'UNAVAILABLE: Error opening "neuroglancer_precomputed" driver: Error reading '
    '"sample3/seg/info": CURL error SSL connect error: Recv failure: Connection '
    "reset by peer [curl_code='35']"
)
# Verbatim from a downsample that died two seconds into an 85,536-task level: one
# worker could not resolve the S3 hostname.
REAL_DNS = (
    'UNAVAILABLE: Error opening "neuroglancer_precomputed" driver: Error reading '
    '"sample3/gt_v1/info": CURL error Could not resolve hostname: Could not resolve '
    "host: my-bucket.s3.amazonaws.com [curl_code='6']"
)
# Verbatim from the run where workers lacked bootstrapped credentials.
REAL_PERMANENT = (
    "PERMISSION_DENIED: AccessDenied: Access Denied "
    "[http_response_code='403'] [x-amzn-requestid='PCTZK4NTYTW4Y8G3']"
)


@pytest.mark.parametrize("error, transient", [
    (ValueError(REAL_TRANSIENT), True),
    (ValueError(REAL_DNS), True),
    (ValueError(REAL_PERMANENT), False),
    # a permanent marker wins even beside a transient-looking phrase
    (ValueError("PERMISSION_DENIED: Access Denied; CURL error Connection reset by peer"),
     False),
    # unrecognised errors are permanent, so a new failure surfaces promptly
    (ValueError("something entirely new"), False),
    (KeyError("shape"), False),
])
def test_errors_are_classified(error, transient):
    assert is_transient(error) is transient


def test_retries_transient_then_succeeds():
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ValueError(REAL_TRANSIENT)
        return "ok"

    assert with_retry(flaky, attempts=5, base_delay=0.001) == "ok"
    assert len(calls) == 3


def test_permanent_error_is_not_retried():
    calls = []

    def denied():
        calls.append(1)
        raise ValueError(REAL_PERMANENT)

    with pytest.raises(ValueError, match="PERMISSION_DENIED"):
        with_retry(denied, attempts=5, base_delay=0.001)
    assert len(calls) == 1, "a 403 must fail on the first attempt"


def test_raises_the_last_error_when_attempts_run_out():
    calls = []

    def always_flaky():
        calls.append(1)
        raise ValueError(REAL_TRANSIENT)

    with pytest.raises(ValueError, match="UNAVAILABLE"):
        with_retry(always_flaky, attempts=3, base_delay=0.001)
    assert len(calls) == 3


# requests' form of the same failure, as a DVID read would raise it.
REQUESTS_DNS = (
    "HTTPConnectionPool(host='dvid.example.org', port=80): Max retries exceeded with url: "
    "/api/node/abc123/labels/info (Caused by NameResolutionError(\"<urllib3.connection."
    "HTTPConnection object at 0x7f>: Failed to resolve 'dvid.example.org' ([Errno -2] "
    "Name or service not known)\"))"
)


@pytest.mark.parametrize("message, outage", [
    (REAL_DNS, True),
    (REQUESTS_DNS, True),
    (REAL_TRANSIENT, False),
    (REAL_PERMANENT, False),
    # permanent still wins over a lookup failure in the same message
    ("PERMISSION_DENIED: Access Denied; Could not resolve host", False),
])
def test_dns_failures_are_outages(message, outage):
    from neu_vol.retry import is_outage

    assert is_outage(ValueError(message)) is outage


def test_an_outage_retries_past_attempts_until_its_budget(monkeypatch):
    waits = []
    monkeypatch.setattr("neu_vol.retry.time.sleep", waits.append)
    calls = []

    def no_dns():
        calls.append(1)
        raise ValueError(REAL_DNS)

    with pytest.raises(ValueError, match="Could not resolve host"):
        with_retry(no_dns, attempts=5, base_delay=1.0, max_delay=30.0, jitter=False,
                   outage_budget=120.0)
    assert waits == [1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0, 30.0], waits
    assert len(calls) == 9


def test_an_outage_that_clears_within_its_budget_succeeds(monkeypatch):
    monkeypatch.setattr("neu_vol.retry.time.sleep", lambda *_: None)
    calls = []

    def dns_back_after_seven():
        calls.append(1)
        if len(calls) <= 7:
            raise ValueError(REAL_DNS)
        return "ok"

    assert with_retry(dns_back_after_seven, attempts=5) == "ok"
    assert len(calls) == 8


def test_backoff_grows_and_is_bounded(monkeypatch):
    waits = []
    monkeypatch.setattr("neu_vol.retry.time.sleep", waits.append)

    def always_flaky():
        raise ValueError(REAL_TRANSIENT)

    with pytest.raises(ValueError):
        with_retry(always_flaky, attempts=6, base_delay=1.0, max_delay=4.0, jitter=False)
    assert waits == [1.0, 2.0, 4.0, 4.0, 4.0], waits      # doubles, then clamps


# --------------------------------------------------------------------------- #
# the block workers, where retry is wired in
# --------------------------------------------------------------------------- #
def _flaky_open(monkeypatch, error, fail_times):
    """Make the next ``fail_times`` open_backend calls raise ``error``."""
    from neu_vol.ops import _multiscale

    real = _multiscale.open_backend
    state = {"left": fail_times, "calls": 0}

    def fake(spec):
        state["calls"] += 1
        if state["left"] > 0:
            state["left"] -= 1
            raise ValueError(error)
        return real(spec)

    monkeypatch.setattr(_multiscale, "open_backend", fake)
    return state


def _one_block_volume(tmp_path, name):
    """A source and a destination array, and the single block that spans them."""
    import numpy as np
    from blockrun import iter_blocks
    from neu_vol.backends.tensorstore import TensorStoreBackend
    from neu_vol.profiles import zarr3_create_spec

    shape = (8, 8, 8)
    src = TensorStoreBackend.create(
        zarr3_create_spec("local", str(tmp_path / f"{name}.src"), shape, "uint8",
                          dimension_names=("z", "y", "x"), chunk=shape),
        delete_existing=True)
    src.write_region(tuple(slice(0, s) for s in shape),
                     np.ones(shape, np.uint8))
    dst = TensorStoreBackend.create(
        zarr3_create_spec("local", str(tmp_path / f"{name}.dst"), shape, "uint8",
                          dimension_names=("z", "y", "x"), chunk=shape),
        delete_existing=True)
    block = next(iter(iter_blocks(shape, shape)))
    return src.to_spec(), dst.to_spec(), block


@pytest.mark.parametrize("worker", ["copy", "downsample"])
def test_a_block_survives_a_transient_failure(tmp_path, monkeypatch, worker):
    """At tens of thousands of tasks, one bad connection is near-certain; it must not kill the run."""
    import numpy as np
    from neu_vol.backends.base import open_backend
    from neu_vol.ops._multiscale import _copy_block, _downsample_block

    monkeypatch.setattr("time.sleep", lambda *_: None)      # no real backoff
    src_spec, dst_spec, block = _one_block_volume(tmp_path, worker)
    state = _flaky_open(monkeypatch, REAL_DNS, fail_times=2)

    if worker == "copy":
        index, status = _copy_block(block, src_spec=src_spec, dst_spec=dst_spec,
                                    out_dtype="uint8")
    else:
        index, status = _downsample_block(block, src_spec=src_spec, dst_spec=dst_spec,
                                          factor=(1, 1, 1), kind="image")
    assert status == "written" and state["left"] == 0
    out = open_backend(dst_spec).read_region(block.region)
    assert np.array_equal(out, np.ones((8, 8, 8), np.uint8)), "the retry wrote nothing"


def test_a_block_does_not_retry_a_permanent_failure(tmp_path, monkeypatch):
    """A 403 fails on the first attempt."""
    from neu_vol.ops._multiscale import _copy_block

    monkeypatch.setattr("time.sleep", lambda *_: None)
    src_spec, dst_spec, block = _one_block_volume(tmp_path, "perm")
    state = _flaky_open(monkeypatch, REAL_PERMANENT, fail_times=99)

    with pytest.raises(ValueError, match="PERMISSION_DENIED"):
        _copy_block(block, src_spec=src_spec, dst_spec=dst_spec, out_dtype="uint8")
    assert state["calls"] == 1, f"retried a permanent error {state['calls']} times"


class _Flaky:
    """Stands in for a store or view: ``method`` fails ``fail_times`` times, then works."""

    def __init__(self, real, method, error, fail_times):
        self._real, self._method, self._error = real, method, error
        self.left, self.calls = fail_times, 0

    def __getattr__(self, name):
        got = getattr(self._real, name)
        if name != self._method:
            return got

        def call(*args, **kw):
            self.calls += 1
            if self.left > 0:
                self.left -= 1
                raise ValueError(self._error)
            return got(*args, **kw)
        return call


@pytest.mark.parametrize("method, use", [
    ("read", lambda loc, d: loc.read_bytes(d, "a")),
    ("read", lambda loc, d: loc.read_range(d, 0, 1, "a")),
    ("read", lambda loc, d: loc.exists(d, "a")),
    ("list", lambda loc, d: loc.list_keys(d)),
    ("write", lambda loc, d: loc.write_bytes(d, b"new", "a")),
])
def test_object_operations_survive_a_transient_failure(tmp_path, monkeypatch, method, use):
    from neu_vol import location

    monkeypatch.setattr("time.sleep", lambda *_: None)
    location.write_bytes(str(tmp_path), b"old", "a")
    expected = use(location, str(tmp_path))
    real = location._open_store
    store = _Flaky(real(location.as_directory(location.to_kvstore(str(tmp_path)))), method,
                   REAL_TRANSIENT, fail_times=2)
    monkeypatch.setattr(location, "_open_store", lambda kv: store)
    assert use(location, str(tmp_path)) == expected
    assert store.calls == 3

    store.left, store.calls, store._error = 99, 0, REAL_PERMANENT
    with pytest.raises(ValueError, match="PERMISSION_DENIED"):
        use(location, str(tmp_path))
    assert store.calls == 1


def test_a_store_open_survives_a_transient_failure(tmp_path, monkeypatch):
    import tensorstore as ts

    from neu_vol import location
    from neu_vol.backends.tensorstore import TensorStoreBackend

    monkeypatch.setattr("time.sleep", lambda *_: None)
    monkeypatch.setattr(location, "_STORES", {})
    src_spec, _, _ = _one_block_volume(tmp_path, "open")
    for owner, name, use in (
            (ts.KvStore, "open", lambda: location.write_bytes(str(tmp_path), b"x", "k")),
            (ts, "open", lambda: TensorStoreBackend.open(src_spec))):
        real, calls = getattr(owner, name), []

        def flaky(*args, real=real, calls=calls, **kw):
            calls.append(1)
            if len(calls) < 3:
                raise ValueError(REAL_DNS)
            return real(*args, **kw)
        with monkeypatch.context() as m:
            m.setattr(owner, name, flaky)
            use()
        assert len(calls) == 3


@pytest.mark.parametrize("method", ["read", "write"])
def test_region_io_survives_a_transient_failure(tmp_path, monkeypatch, method):
    """A backend's own calls retry, so a caller reading one region need not."""
    import numpy as np
    from neu_vol.backends.tensorstore import TensorStoreBackend

    monkeypatch.setattr("time.sleep", lambda *_: None)
    src_spec, _, block = _one_block_volume(tmp_path, method)
    be = TensorStoreBackend.open(src_spec)
    left = {"n": 2}

    class View:
        def __getitem__(self, region):
            if left["n"]:
                left["n"] -= 1
                raise ValueError(REAL_TRANSIENT)
            return real[region]
    real, be._view = be._view, View()
    data = np.full((8, 8, 8), 1, np.uint8)
    if method == "write":
        be.write_region(block.region, data)
    assert np.array_equal(be.read_region(block.region), data) and left["n"] == 0


def test_a_retry_inside_a_retry_leaves_it_to_the_outer_one(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda *_: None)
    calls = []

    def fail():
        calls.append(1)
        raise ValueError(REAL_TRANSIENT)
    with pytest.raises(ValueError):
        with_retry(lambda: with_retry(fail, attempts=4), attempts=3)
    assert len(calls) == 3

    calls.clear()                                  # and the thread is left as it was
    with pytest.raises(ValueError):
        with_retry(fail, attempts=4)
    assert len(calls) == 4


# --------------------------------------------------------------------------- #
# backend cache: an uncached open costs a TLS handshake per block
# --------------------------------------------------------------------------- #
def test_backends_are_cached_per_spec(tmp_path):
    import numpy as np

    from neu_vol.backends import base
    from neu_vol.backends.tensorstore import TensorStoreBackend
    from neu_vol.profiles import zarr3_create_spec

    path = str(tmp_path / "vol.zarr")
    TensorStoreBackend.create(
        zarr3_create_spec("local", path, (16, 16, 16), "uint64",
                          dimension_names=("z", "y", "x"), chunk=(8, 8, 8)),
        delete_existing=True)

    base.clear_backend_cache()
    spec = {"backend": "zarr3", "path": path}
    first = base.open_backend(spec)
    assert base.open_backend(spec) is first, "reopening the same spec must reuse the handle"
    assert base.open_backend(dict(spec)) is first, "an equal spec must hit the cache"

    # a different spec must NOT collide
    other = str(tmp_path / "other.zarr")
    TensorStoreBackend.create(
        zarr3_create_spec("local", other, (16, 16, 16), "uint64",
                          dimension_names=("z", "y", "x"), chunk=(8, 8, 8)),
        delete_existing=True)
    assert base.open_backend({"backend": "zarr3", "path": other}) is not first

    # the shared handle still works for I/O
    first.write_region((slice(0, 8),) * 3, np.full((8, 8, 8), 5, np.uint64))
    assert int(base.open_backend(spec).read_region((slice(0, 8),) * 3)[0, 0, 0]) == 5


def test_recreating_a_volume_invalidates_the_cache(tmp_path):
    """A cached handle must not keep serving a destroyed volume's metadata."""
    from neu_vol.backends import base
    from neu_vol.backends.tensorstore import TensorStoreBackend
    from neu_vol.profiles import zarr3_create_spec

    path = str(tmp_path / "vol.zarr")
    spec16 = zarr3_create_spec("local", path, (16, 16, 16), "uint64",
                               dimension_names=("z", "y", "x"), chunk=(8, 8, 8))
    TensorStoreBackend.create(spec16, delete_existing=True)
    cached = base.open_backend({"backend": "zarr3", "path": path})
    assert tuple(int(s) for s in cached.shape) == (16, 16, 16)

    # recreate at the same location with a different shape
    spec32 = zarr3_create_spec("local", path, (32, 32, 32), "uint64",
                               dimension_names=("z", "y", "x"), chunk=(8, 8, 8))
    TensorStoreBackend.create(spec32, delete_existing=True)
    fresh = base.open_backend({"backend": "zarr3", "path": path})
    assert tuple(int(s) for s in fresh.shape) == (32, 32, 32), \
        "stale cached handle survived a delete_existing recreate"


_SILENT_SERVER = """
import socket, threading
import neu_vol, tensorstore as ts
server = socket.socket()
server.bind(("127.0.0.1", 0))
server.listen(8)
kept = []
def accept():
    while True:
        kept.append(server.accept())
threading.Thread(target=accept, daemon=True).start()
context = ts.Context({"http_request_retries": {"max_retries": 1}})
store = ts.KvStore.open({"driver": "http", "base_url": "http://127.0.0.1:%d" % server.getsockname()[1]},
                        context=context).result()
try:
    store.read("a").result(timeout=30)
except Exception as e:
    print(type(e).__name__, neu_vol.is_transient(e), flush=True)
"""


def _python(code, **env):
    kept = {k: v for k, v in os.environ.items() if not k.startswith("TENSORSTORE_CURL_LOW_SPEED")}
    return subprocess.run([sys.executable, "-c", code], env={**kept, **env}, text=True,
                          capture_output=True, timeout=60, check=True).stdout.split()


def test_a_connection_that_goes_silent_fails_with_an_error_that_is_retried():
    assert _python(_SILENT_SERVER, TENSORSTORE_CURL_LOW_SPEED_TIME_SECONDS="1") == ["ValueError", "True"]


def test_importing_neu_vol_sets_the_stall_timeout_and_keeps_the_users():
    show = ("import os, neu_vol; print(os.environ['TENSORSTORE_CURL_LOW_SPEED_TIME_SECONDS'], "
            "os.environ['TENSORSTORE_CURL_LOW_SPEED_LIMIT_BYTES'])")
    assert all(int(v) > 0 for v in _python(show))
    assert _python(show, TENSORSTORE_CURL_LOW_SPEED_TIME_SECONDS="7")[0] == "7"


# --------------------------------------------------------------------------- #
# operations that never finish
# --------------------------------------------------------------------------- #
def test_wait_gives_up_on_a_stuck_operation_with_an_error_that_is_retried(monkeypatch):
    import tensorstore as ts

    from neu_vol.retry import STORE_TIMEOUT_ENV, StoreTimeout, store_call

    monkeypatch.setattr("time.sleep", lambda *_: None)
    monkeypatch.setenv(STORE_TIMEOUT_ENV, "0.1")
    promises = []

    def start():
        promise, future = ts.Promise.new()
        promises.append(promise)
        if len(promises) == 3:
            promise.set_result("done")
        return future
    assert store_call(start) == "done" and len(promises) == 3
    never = []

    def hang():
        never.append(ts.Promise.new())
        return never[-1][1]
    with pytest.raises(StoreTimeout) as caught:
        store_call(hang, label="read x")
    assert is_transient(caught.value) and "read x" in str(caught.value)


def test_wait_allows_a_large_transfer_longer(monkeypatch):
    from neu_vol.retry import STORE_TIMEOUT, STORE_TIMEOUT_ENV, wait

    class Future:
        def result(self, timeout=None):
            return timeout
    monkeypatch.delenv(STORE_TIMEOUT_ENV, raising=False)
    assert wait(Future()) == STORE_TIMEOUT
    assert wait(Future(), nbytes=4 << 30) > wait(Future(), nbytes=1 << 20) > STORE_TIMEOUT
    monkeypatch.setenv(STORE_TIMEOUT_ENV, "0")
    assert wait(Future()) is None


def test_a_chunk_read_that_hangs_is_repeated_on_a_fresh_handle(tmp_path, monkeypatch):
    """Repeated on the same handle, it would join the request that never finishes."""
    import threading
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    from neu_vol.backends.tensorstore import TensorStoreBackend
    from neu_vol.profiles import precomputed_create_spec
    from neu_vol.retry import STORE_TIMEOUT_ENV

    written = TensorStoreBackend.create(
        precomputed_create_spec("local-neuroglancer", str(tmp_path), (16, 16, 16), "uint8", scale_index=0,
                                resolution_zyx=(8, 8, 8), chunk=(16, 16, 16)), delete_existing=True)
    written.write_region((slice(0, 16),) * 3, np.full((16, 16, 16), 7, np.uint8))
    release, stuck = threading.Event(), []

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(tmp_path), **kwargs)

        def log_message(self, *args):
            pass

        def do_GET(self):
            if "0-16_0-16" in self.path and not stuck:
                stuck.append(self.path)
                release.wait(30)
                return
            super().do_GET()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        backend = TensorStoreBackend.open({
            "backend": "neuroglancer_precomputed",
            "kvstore": {"driver": "http", "base_url": f"http://127.0.0.1:{server.server_port}"}})
        monkeypatch.setenv(STORE_TIMEOUT_ENV, "1")
        assert (backend.read_region((slice(0, 16),) * 3) == 7).all() and len(stuck) == 1
    finally:
        release.set()
        server.shutdown()


@pytest.mark.parametrize("kind", ["zarr3", "neuroglancer_precomputed"])
def test_reopening_a_created_volume_keeps_its_data(tmp_path, kind):
    from neu_vol.backends.tensorstore import TensorStoreBackend
    from neu_vol.profiles import precomputed_create_spec, zarr3_create_spec

    region, data = (slice(0, 8),) * 3, np.arange(512, dtype=np.uint64).reshape(8, 8, 8)
    path = str(tmp_path / "vol")
    spec = (zarr3_create_spec("local", path, (16, 16, 16), "uint64",
                              dimension_names=("z", "y", "x"), chunk=(8, 8, 8))
            if kind == "zarr3" else
            precomputed_create_spec("local-neuroglancer", path, (16, 16, 16), "uint64", scale_index=0,
                                    resolution_zyx=(8, 8, 8), chunk=(8, 8, 8)))
    backend = TensorStoreBackend.create(spec, delete_existing=True)
    backend.write_region(region, data)
    backend._reopen()
    assert np.array_equal(backend.read_region(region), data)
    backend.write_region(region, data + 1)
    assert np.array_equal(backend.read_region(region), data + 1)


def test_tensorstore_is_only_waited_on_through_the_shared_helper():
    """A bare ``.result()`` waits forever on a stuck request, and other packages leave the
    store to neu-vol, so the time limit and the retries exist once."""
    import re
    from pathlib import Path

    package = Path(retry.__file__).parent
    offenders = [f"{p.relative_to(package)}:{n}"
                 for p in package.rglob("*.py") if "import tensorstore" in p.read_text()
                 for n, line in enumerate(p.read_text().splitlines(), 1)
                 if re.search(r"\.result\(|commit_sync|with ts\.Transaction", line)]
    for sibling in package.parents[1].glob("neu-*/neu_*"):
        if sibling != package:
            offenders += [str(p) for p in sibling.rglob("*.py")
                          if re.search(r"^\s*(import|from) tensorstore", p.read_text(), re.M)]
    assert not offenders
