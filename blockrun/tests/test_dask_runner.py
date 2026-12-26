"""SLURM workers get the config through their job script, not from the driver."""

from __future__ import annotations

import copy
import os
import shlex
import signal
import subprocess
import sys
import time
import types

import dask
import pytest
import yaml

from blockrun import dask_config as dc
from blockrun import dask_runner
from blockrun.dask_runner import _stop_signals_raise, start_dask, worker_config_exports


def _leaves(node, prefix=""):
    for key, value in node.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict) and value:
            yield from _leaves(value, path)
        else:
            yield path, value


@pytest.fixture
def config(tmp_path):
    site = tmp_path / "site.yaml"
    site.write_text(yaml.safe_dump({"distributed": {"worker": {"memory": {"target": 0.6}},
                                                    "comm": {"timeouts": {"connect": "90s"}}}}))
    merged, _ = dc.load_config(["dask-slurm-example", str(site)])
    return merged


def test_every_setting_outside_jobqueue_round_trips_through_the_environment(config):
    lines = worker_config_exports(config)
    env = dict(shlex.split(line)[1].split("=", 1) for line in lines)
    assert not any(k.startswith("DASK_JOBQUEUE") for k in env)
    collected = dask.config.collect_env(env)
    leaves = list(_leaves({k: v for k, v in config.items() if k != "jobqueue"}))
    assert ("distributed.worker.memory.pause", False) in leaves
    for path, value in leaves:
        assert dask.config.get(path, config=collected) == value, path


def test_start_dask_puts_the_exports_in_the_slurm_job_script(config, monkeypatch, tmp_path):
    seen = {}

    class Captured(Exception):
        pass

    def fake_cluster(**kwargs):
        seen.update(kwargs)
        raise Captured

    monkeypatch.setitem(sys.modules, "dask_jobqueue", types.SimpleNamespace(SLURMCluster=fake_cluster))
    monkeypatch.setattr(dask.config, "config", copy.deepcopy(dask.config.config))
    cfg = tmp_path / "slurm.yaml"
    cfg.write_text(yaml.safe_dump(config))
    with pytest.raises(Captured):
        with start_dask(2, str(cfg)):
            pass
    prologue = seen["job_script_prologue"]
    assert "export OMP_NUM_THREADS=1" in prologue
    assert "export DASK_DISTRIBUTED__WORKER__MEMORY__PAUSE=False" in prologue
    assert "export DASK_DISTRIBUTED__WORKER__MEMORY__TERMINATE=False" in prologue


_STOPPED_RUN = """
import sys, time
import dask_jobqueue, distributed

class Cluster(distributed.LocalCluster):
    def __init__(self, **kwargs):
        super().__init__(n_workers=0, processes=False, dashboard_address=None)
    def scale(self, n):
        print("submitted", flush=True)
    def close(self, *args, **kwargs):
        time.sleep(0.5)                     # long enough for a second signal to interrupt
        print("cancelled", flush=True)
        return super().close(*args, **kwargs)

dask_jobqueue.SLURMCluster = Cluster
from blockrun.dask_runner import start_dask
with start_dask(1, sys.argv[1], wait_timeout=float(sys.argv[2])):
    print("running", flush=True)
    time.sleep(30)
"""


@pytest.mark.parametrize("signals, wait, stop_at", [
    (["SIGINT", "SIGTERM"], 0.1, "running"),          # Ctrl-C through a recipe
    (["SIGTERM"], 0.1, "running"),                    # kill
    (["SIGHUP", "SIGHUP"], 0.1, "running"),           # a closed terminal
    (["SIGTERM"], 30, "submitted"),                   # before any worker has started
])
def test_a_stopped_run_cancels_its_jobs(config, tmp_path, signals, wait, stop_at):
    cfg = tmp_path / "slurm.yaml"
    cfg.write_text(yaml.safe_dump(config))
    process = subprocess.Popen([sys.executable, "-c", _STOPPED_RUN, str(cfg), str(wait)],
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        for line in process.stdout:
            if line.strip() == stop_at:
                break
        for name in signals:
            process.send_signal(getattr(signal, name))
            time.sleep(0.2)
        rest, _ = process.communicate(timeout=20)
    finally:
        process.kill()
    assert "cancelled" in rest
    assert process.returncode != 0


def test_a_stop_that_is_swallowed_is_raised_again_until_the_cleanup(monkeypatch):
    monkeypatch.setattr(dask_runner, "_STOP_AGAIN", 0.05)
    raised = 0
    with pytest.raises(SystemExit):
        with _stop_signals_raise() as cleaning_up:
            try:
                try:
                    os.kill(os.getpid(), signal.SIGTERM)
                    time.sleep(5)
                except SystemExit:
                    raised += 1
                time.sleep(5)
            finally:
                cleaning_up()
                raised += 1
                os.kill(os.getpid(), signal.SIGTERM)
                time.sleep(0.2)
                raised += 1
    assert raised == 3


def test_start_dask_puts_the_signal_handlers_back(tmp_path):
    before = [signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)]
    with _stop_signals_raise():
        assert signal.getsignal(signal.SIGTERM) is not before[1]
    assert [signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)] == before
