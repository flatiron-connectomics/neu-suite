"""Dask cluster startup for local or SLURM execution.

The config's first ``jobqueue`` key selects the cluster type: ``local`` ->
LocalCluster, ``slurm`` -> SLURMCluster (``scale`` submits sbatch). The client
process must stay alive for the whole run; on exit, including Ctrl-C, ``kill`` and a
closed terminal, the cluster (and its SLURM jobs) are torn down.

Config loading — bundled templates, layered overrides, key validation — lives in
:mod:`blockrun.dask_config`.
"""

from __future__ import annotations

import contextlib
import logging
import os
import shlex
import signal
import sys
import threading
from typing import Any, Callable, Iterator, Mapping, Sequence

import dask
from dask.distributed import Client

from .dask_config import deep_merge, load_config, write_effective_config

# Pin every worker to a single thread for numerical libs, so N single-threaded
# dask workers on a node don't each spawn a full BLAS thread-pool and oversubscribe.
_THREAD_PIN = [
    f"export {v}=1"
    for v in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    )
]


def worker_config_exports(config: Mapping[str, Any]) -> list[str]:
    """``export DASK_...`` lines carrying every setting outside ``jobqueue`` to workers.

    SLURM workers are separate processes started by ``sbatch``; they read dask's config
    from their own environment, never from the driver's, so without these a setting such
    as ``distributed.worker.memory.pause: false`` reaches the driver alone. Dask parses
    each value with ``ast.literal_eval`` (so ``False`` and ``0.6`` round-trip) and keeps
    one it cannot parse as a string (``3h``).
    """
    lines: list[str] = []

    def walk(prefix: str, node: Mapping[str, Any]) -> None:
        for key, value in node.items():
            path = f"{prefix}__{key}" if prefix else str(key)
            if isinstance(value, Mapping) and value:
                walk(path, value)
            else:
                name = "DASK_" + path.upper().replace("-", "_")
                text = value if isinstance(value, str) else repr(value)
                lines.append(f"export {name}={shlex.quote(text)}")

    walk("", {k: v for k, v in config.items() if k != "jobqueue"})
    return lines


#: Seconds after which a stop that has not reached the cleanup is raised again.
_STOP_AGAIN = 5.0


@contextlib.contextmanager
def _stop_signals_raise() -> Iterator[Callable[[], None]]:
    """Within the block, Ctrl-C, SIGTERM and SIGHUP raise, so ``finally`` clauses run.

    Python does that for Ctrl-C only; the others end the process at once, leaving SLURM jobs
    behind. Yields a function to call when the cleanup starts: from then on the signals are
    ignored, so that a second one cannot cut it short (neu-recipe sends SIGTERM to a step that
    Ctrl-C has already reached). Until then SIGTERM and SIGHUP are repeated, since an exception
    raised inside a callback, such as a garbage collection hook of dask's, is lost.
    A signal the process ignores (SIGHUP under ``nohup``) stays ignored.
    """
    if threading.current_thread() is not threading.main_thread():
        yield lambda: None                          # only the main thread may set handlers
        return
    cleaning = threading.Event()

    def repeat(signum):
        while not cleaning.wait(_STOP_AGAIN):
            os.kill(os.getpid(), signum)

    def stop(signum, frame):
        if signum == signal.SIGINT:
            raise KeyboardInterrupt
        if not any(t.name == repeat.__name__ for t in threading.enumerate()):
            threading.Thread(target=repeat, args=(signum,), name=repeat.__name__,
                             daemon=True).start()
        sys.exit(128 + signum)

    def clean_up():
        for s in previous:
            signal.signal(s, signal.SIG_IGN)
        cleaning.set()

    previous = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
                if signal.getsignal(s) not in (signal.SIG_IGN, None)}
    try:
        for s in previous:
            signal.signal(s, stop)
        yield clean_up
    finally:
        cleaning.set()
        for s, handler in previous.items():
            signal.signal(s, handler)


@contextlib.contextmanager
def start_dask(
    num_workers: int,
    config_path: str | Sequence[str] = "dask-local",
    label: str = "job",
    logger: logging.Logger | None = None,
    wait_timeout: int = 600,
    effective_config_path: str | None = None,
) -> Iterator[Client]:
    """Start a Dask cluster from one or more YAML configs; yield a connected Client.

    ``config_path`` is a bundled name (see :func:`bundled_configs`), a path, or a sequence
    of either, deep-merged left to right; unrecognised keys raise (see
    :mod:`blockrun.dask_config`). The default, ``dask-local``, works from any directory.

    The config's first ``jobqueue`` key selects the cluster type:
      - ``"local"``: a LocalCluster with ``num_workers`` single-threaded workers.
      - ``"slurm"``: a SLURMCluster; ``scale(num_workers)`` submits sbatch jobs, whose
        script exports the rest of the config (:func:`worker_config_exports`).

    Tears the cluster (and its SLURM jobs) down on exit, also when the process is stopped by
    Ctrl-C, ``kill`` (not ``kill -9``) or its terminal closing. ``effective_config_path`` (a
    ``.yaml`` file, or a directory, created if missing) records the merged config, worth
    keeping with a run.
    """
    logger = logger or logging.getLogger(__name__)
    config, sources = load_config(config_path)

    if not config.get("jobqueue"):
        raise ValueError(
            f"no 'jobqueue' section in {' + '.join(sources)}; it selects the cluster "
            f"type ('local' or 'slurm')")
    cluster_type = next(iter(config["jobqueue"]))

    # Name the SLURM jobs after the caller's label (unless the config sets `name`), so
    # `squeue` and the `<name>-<jobid>` worker logs say which command submitted them.
    section = config["jobqueue"].get(cluster_type) or {}
    if "name" not in section:
        config = deep_merge(config, {"jobqueue": {cluster_type: {"name": label}}})

    # Written after the name is set, so it records what dask actually receives.
    if effective_config_path:
        written = write_effective_config(effective_config_path, config, sources)
        logger.info("dask config: %s -> %s", " + ".join(sources), written)
    else:
        logger.info("dask config: %s", " + ".join(sources))

    dask.config.update(dask.config.config, config)  # load YAML into dask's global config

    with _stop_signals_raise() as cleaning_up:
        if cluster_type == "local":
            from dask.distributed import LocalCluster

            cluster = LocalCluster(n_workers=num_workers, threads_per_worker=1)
        elif cluster_type == "slurm":
            from dask_jobqueue import SLURMCluster

            # reads jobqueue.slurm.* from config; the rest reaches workers through the prologue
            cluster = SLURMCluster(
                job_script_prologue=_THREAD_PIN + worker_config_exports(config))
        else:
            raise ValueError(f"unsupported cluster type: {cluster_type!r}")

        client = None
        try:
            if cluster_type == "slurm":
                cluster.scale(num_workers)                       # <-- submits sbatch jobs
            client = Client(cluster)
            try:
                client.wait_for_workers(num_workers, timeout=wait_timeout)
            except TimeoutError:
                logger.warning(
                    "Not all workers up within %ss; proceeding with whatever is up "
                    "(more will join as SLURM schedules them).",
                    wait_timeout,
                )
            logger.info(
                "[%s] %d workers requested. Dashboard: %s",
                label,
                num_workers,
                client.dashboard_link,
            )
            yield client
        finally:
            cleaning_up()
            logger.info("[%s] shutting the cluster down", label)
            try:
                if client is not None:
                    client.shutdown()
                    client.close()
            finally:
                cluster.close()                                  # <-- cancels the jobs
