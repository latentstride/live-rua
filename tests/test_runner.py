"""Offline tests for the LIBERO-Live runner's feedback to the planner."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from liverua.benches.libero import runner
from liverua.tracking.servo import EpochGate


@pytest.mark.parametrize(
    ("sent", "planned", "settled", "percent"),
    [(1, 4, 0, 25), (2, 10, 2, 20), (3, 4, 5, 75)],
)
def test_preemption_reports_path_progress_without_settling(
    tmp_path, monkeypatch, sent, planned, settled, percent
):
    # Exercise the runner's host wrapper with a simulated Fast-RUA goto reply.
    result = {"preempted": True, "steps": sent + settled, "planned_steps": planned, "settled": settled}

    class Host:
        def _call(self, op, **kwargs):
            assert op == "goto"
            return {"result": result}

        def _goto(self, **kwargs):
            return self._call("goto", **kwargs)

    class Session:
        def __init__(self, info, **kwargs):
            pass

    episode = Mock()
    modules = {
        "rua_harness.benches": SimpleNamespace(session=Mock()),
        "rua_harness.benches.libero.host": SimpleNamespace(LiberoHost=Host),
        "rua_harness.benches.libero.session": SimpleNamespace(LiberoSession=Session),
        "rua_harness.kernel.host": SimpleNamespace(CallFailed=RuntimeError),
        "rua_harness.runtime.episode": SimpleNamespace(Episode=episode, Settings=Mock()),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(runner.os, "environ", {})
    args = ["--python", sys.executable, "--out", str(tmp_path), "--api-base", "unused", "--model", "offline"]
    monkeypatch.setattr(sys, "argv", ["liverua-libero", *args])
    runner.main()

    session = episode.call_args.args[0]
    host = session.host_class()
    host._look = Mock()
    host.log = Mock()
    with pytest.raises(RuntimeError) as error:
        host._goto()
    kind, message = error.value.args
    assert kind == "Preempted"
    assert f"{sent}/{planned} steps ({percent}%)" in message
    event = host.log.call_args.args[0]
    assert (event["kind"], event["sent"], event["planned"]) == ("preempted", sent, planned)


@pytest.mark.parametrize(("extra", "polling", "recorded"), [
    ([], "upstream_exact", False),
    (["--record-eval"], "upstream_exact", True),
    (["--polling-mode", "clean_fixed"], "clean_fixed", True),
])
def test_polling_mode_and_trace_paths_reach_the_harness(tmp_path, monkeypatch, extra, polling, recorded):
    env = {}
    bench = SimpleNamespace(check_module=lambda name: name, server_env=lambda *_: {"PYTHONPATH": "harness"})

    class Session:
        def __init__(self, *args, **kwargs):
            pass

        def result_fields(self, verdict):
            return {"task": "task"}

    class Episode:
        def __init__(self, session, settings, out):
            self.session = session
            self.rec = SimpleNamespace(dir=out / "pinned-harness-record")

        def run(self):
            child = bench.server_env(None, "0")
            assert child["RT_POLLING_MODE"] == polling
            assert bool(child["RT_TRACE_PATH"]) is recorded
            if recorded:
                assert child["RT_TRACE_PATH"] == str(self.rec.dir / "rt_trace.jsonl")
                assert child["RT_METRICS_PATH"].startswith(str(self.rec.dir / "libero"))
            else:
                assert child["RT_METRICS_PATH"].startswith(str(tmp_path / "libero"))
            expected = {"task": "task", "polling_mode": polling} if polling == "clean_fixed" else {"task": "task"}
            assert self.session.result_fields({}) == expected

    modules = {
        "rua_harness.benches": SimpleNamespace(session=bench),
        "rua_harness.benches.libero.host": SimpleNamespace(LiberoHost=object),
        "rua_harness.benches.libero.session": SimpleNamespace(LiberoSession=Session),
        "rua_harness.kernel.host": SimpleNamespace(CallFailed=RuntimeError),
        "rua_harness.runtime.episode": SimpleNamespace(Episode=Episode, Settings=Mock()),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(runner.os, "environ", env)
    monkeypatch.setattr(sys, "argv", ["liverua-libero", "--python", sys.executable, "--out", str(tmp_path),
                                     "--api-base", "unused", "--model", "offline", *extra])
    runner.main()


def test_phase3_planner_cell_keeps_terminal_binding_and_fences_old_epoch(tmp_path, monkeypatch):
    class Host:
        def _call(self, op, **kwargs):
            return self.session.call(op, **kwargs)

        def _measure(self, target, *, cams="auto"):
            return SimpleNamespace(label=target, found=True, center_xyz=(0.4, 0., 0.07))

        def _goto(self, xyz, **kwargs):
            pose = np.eye(4)
            pose[:3, 3] = xyz
            return self._call("goto", pose=pose, **kwargs)

        def _move(self, res, target, angles, dry_run, rot):
            return np.asarray(target)

        def _look(self, cam):
            return None

        def log(self, entry):
            return None

    class Session:
        def __init__(self, *args, **kwargs):
            self.host = self.host_class()
            self.host.session = self
            self.gate = EpochGate()
            self.movements = []

        def call(self, op, **kwargs):
            if op == "fast_epoch":
                return {"epoch": self.gate.epoch, "halted": False}
            if not self.gate.accept(kwargs["epoch"], kwargs["seq"]):
                return {"result": {"preempt_reason": "stale_epoch", "preempted": True}}
            self.movements.append((op, kwargs))
            return {"result": {}}

    class Episode:
        def __init__(self, session, settings, out):
            self.session = session
            self.rec = SimpleNamespace(dir=out)

        def _setup(self):
            self.gateway = SimpleNamespace(ask=lambda: "planner reply")

        def _cell(self, code):
            host = self.session.host
            robot = SimpleNamespace(measure=host._measure, goto=host._goto,
                                    gripper=lambda opening: host._call("gripper", opening=opening))
            exec(code, {"robot": robot})

        def run(self):
            self._setup()
            self.gateway.ask()
            self._cell('robot.measure("block")\nrobot.goto((0.4, 0, 0.16))\n'
                       'robot.goto((0.4, 0, 0.07))\nrobot.gripper("close")')
            first, terminal, close = self.session.movements
            assert "ast_marked" not in first[1]
            assert terminal[1]["ast_marked"] and terminal[1]["grip"] is None
            np.testing.assert_allclose(self.session.host._move({"servo_goal_xyz": [0.54, 0, 0.07]},
                                                                [0.4, 0, 0.07], None, False), [0.54, 0, 0.07])
            assert [step[1]["seq"] for step in (first, terminal, close)] == [1, 2, 3]
            self.session.gate.invalidate("human_redirect")
            with pytest.raises(RuntimeError, match="stale_epoch"):
                self._cell("robot.goto((0.5, 0, 0.16))")
            assert len(self.session.movements) == 3
            self.gateway.ask()
            self._cell("robot.goto((0.5, 0, 0.16))")
            assert self.session.movements[-1][1]["epoch"] == 1

    modules = {
        "rua_harness.benches": SimpleNamespace(session=Mock()),
        "rua_harness.benches.libero.host": SimpleNamespace(LiberoHost=Host),
        "rua_harness.benches.libero.session": SimpleNamespace(LiberoSession=Session),
        "rua_harness.kernel.host": SimpleNamespace(CallFailed=RuntimeError),
        "rua_harness.runtime.episode": SimpleNamespace(Episode=Episode, Settings=Mock()),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(runner.os, "environ", {})
    monkeypatch.setattr(sys, "argv", ["liverua-libero", "--python", sys.executable, "--out", str(tmp_path),
                                     "--api-base", "unused", "--model", "offline",
                                     "--fast-loop-mode", "full", "--tracker-target", "block"])
    runner.main()
