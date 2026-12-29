"""Exercise the same planner tools and monitor prompt used by the runner."""

from __future__ import annotations

import argparse
import ast
import base64
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import numpy as np
from config import ADAPTER_ID, MONITOR_URL, PLANNER_ID, PLANNER_URL
from PIL import Image
from services import request_json


def planner_probe(frames: list[Path], joint: Barrier | None) -> dict:
    from rua_harness.runtime.episode import TOOLS

    content = [{"type": "text", "text": "The last image shows the current robot workspace. "
                "Call the python tool with code that calls robot.look('agentview') to take a fresh picture. "
                "Return exactly one python tool call."}]
    for path in frames:
        encoded = base64.b64encode(path.read_bytes()).decode()
        content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}})
    if joint is not None:
        joint.wait(timeout=180)
    answer = request_json(f"{PLANNER_URL}/chat/completions", {
        "model": PLANNER_ID, "max_tokens": 128, "temperature": 0.0,
        "messages": [{"role": "user", "content": content}], "tools": TOOLS, "tool_choice": "auto",
        "chat_template_kwargs": {"enable_thinking": False},
    }, timeout=120)
    message = answer["choices"][0]["message"]
    calls = message.get("tool_calls") or []
    assert len(calls) == 1 and calls[0]["function"]["name"] == "python", "planner did not return one python tool call"
    code = json.loads(calls[0]["function"]["arguments"])["code"]
    ast.parse(code)
    return {"images": len(frames), "model": answer.get("model"), "usage": answer.get("usage"), "code": code}


def monitor_replay(frames: list[Path], joint: Barrier | None) -> dict:
    from liverua.observer import LiveObserver

    observer = LiveObserver(mode="exec_aware", api_base=MONITOR_URL, model=ADAPTER_ID,
                            task_text="Pick up the black bowl and put it on the plate.")
    send = observer._post_chat

    def checked_chat(messages):
        raw = send(messages)
        assert "<think>" not in raw and "</think>" not in raw, "monitor returned an unexpected thinking block"
        return raw

    observer._post_chat = checked_chat
    decisions = []
    for i, path in enumerate(frames):
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
        last = i == len(frames) - 1
        speech = [{"text": "Stop now. Put the black bowl on the left side of the table instead."}] if last else []
        if last and joint is not None:
            joint.wait(timeout=180)
        decision = observer.observe(rgb, (i + 1) * 0.5, {"op": "goto", "sent": i + 1, "planned": 20}, speech)
        if decision.action == "SILENT":
            assert decision.raw_text.strip() in ("", "</silence>"), "unknown silence token"
        elif decision.action == "SPEAK":
            assert "</response>" in decision.raw_text, "monitor reply lacks the response tag"
        assert decision.action in ("SILENT", "SPEAK", "PREEMPT")
        decisions.append({"action": decision.action, "reason": decision.reason, "latency_ms": decision.latency_ms})
    assert decisions[-1]["action"] == "PREEMPT", "known actionable directive did not produce a PREEMPT tag"
    return {"images": len(frames), "model": ADAPTER_ID, "decisions": decisions}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("planner", "monitor", "joint"))
    parser.add_argument("preflight", type=Path)
    args = parser.parse_args()
    frames = sorted(args.preflight.glob("frame-*.png"))
    if len(frames) != 8:
        raise RuntimeError("expected eight real EGL RGB frames")
    # Repeat a fixed view for neutral monitor ticks. The final command is given at an eight-frame tick.
    stable_frames = [frames[1]] * len(frames)
    report = {}
    joint = Barrier(2) if args.mode == "joint" else None
    with ThreadPoolExecutor(max_workers=2) as tasks:
        planner = tasks.submit(planner_probe, frames, joint) if args.mode in ("planner", "joint") else None
        monitor = tasks.submit(monitor_replay, stable_frames, joint) if args.mode in ("monitor", "joint") else None
        if planner:
            report["planner"] = planner.result()
        if monitor:
            report["monitor"] = monitor.result()
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
