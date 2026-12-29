"""Locked Phase 1 models, GPU profiles and episode matrix."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path

FASTRUA = "5c2f02c3d39a2fb89b7c31e9df61e7ded58ababc"
LIBERO_PRO = "d1e11fb181b8544487d27742c0caa3a4d46452ad"
LIBERO = "a8323074d93a09e32bd898630a70531b1f51bc77"
LIBERO_ASSETS = "e4b10c9adc5735c9c8776917527178e693ef10b3"
SAM_SOURCE = "8a0d491a3db545df8ef4a72893a01dbb5de8a33d"
VLLM = "0.18.1"
SAM_URL = "http://127.0.0.1:18300"
PLANNER_URL = "http://127.0.0.1:18080/v1"
MONITOR_URL = "http://127.0.0.1:7060/v1"
PLANNER_ID = "fast-rua-9b"
ADAPTER_ID = "rtrua_lora_v25"

DRIVE = Path("/content/drive/MyDrive/live-rua")
WORK = Path("/content/liverua-work")


@dataclass(frozen=True)
class Model:
    repo: str
    revision: str
    expected_bytes: int
    files: tuple[str, ...] = ()

    @property
    def name(self) -> str:
        return self.repo.split("/")[-1]


PLANNER = Model("Haodong082399/Fast-RUA-9B-SFT", "fe3303b771c8ffac285607e38e993d57e4840f80", 18_820_000_000)
PLANNER_27B = Model("Haodong082399/Fast-RUA-27B-RL", "5b1079a212feeb20c649c516d46acc64227d5a44", 55_640_000_000)
MONITOR = Model("jdopensource/JoyAI-VL-Interaction", "86124c620faddd7be7b7f2722f29cd5192f21c38", 17_530_000_000)
LORA = Model("heart666888/LiveRUA-JoyAI-VL-8B-LoRA", "b0bf632d9b7244da94b4df60189ebf8d27e86a8d", 349_250_000)
SAM = Model("facebook/sam3", "3c879f39826c281e95690f02c7821c4de09afae7", 3_450_000_000, ("sam3.pt",))

GDINO = Model("IDEA-Research/grounding-dino-tiny", "a2bb814dd30d776dcf7e30523b00659f4f141c71", 689_359_096, (
    "added_tokens.json", "config.json", "model.safetensors", "preprocessor_config.json",
    "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt",
))
SAM2 = Model("facebook/sam2.1-hiera-small", "ee5bba1d82bb8749febdf90f45e84b687142ba03", 184_305_280, (
    "config.json", "model.safetensors", "preprocessor_config.json", "processor_config.json",
))


@dataclass(frozen=True)
class GPU:
    name: str
    mib: int
    driver: str
    uuid: str
    preset: str
    reserve_mib: int
    planner_offload_gib: int

    @property
    def ceiling_mib(self) -> int:
        return self.mib - self.reserve_mib


def detect_gpu(output: str, requested: str = "auto") -> GPU:
    lines = output.strip().splitlines()
    if len(lines) != 1:
        raise ValueError("Phase 1 expects exactly one visible NVIDIA GPU")
    name, raw_mib, driver, uuid = (field.strip() for field in lines[0].split(","))
    mib = int(raw_mib)
    if "A100" in name and 75 * 1024 <= mib <= 85 * 1024:
        preset, reserve, offload = "a100_80g", 8, 0
    elif "A100" in name and 37 * 1024 <= mib <= 44 * 1024:
        preset, reserve, offload = "a100_40g", 4, 8
    elif "L4" in name and 21 * 1024 <= mib <= 25 * 1024:
        preset, reserve, offload = "l4_24g", 2, 0
    else:
        raise ValueError(f"unsupported GPU or VRAM size: {name}, {mib} MiB")
    if requested not in ("auto", preset):
        raise ValueError(f"requested {requested}, detected {preset} ({mib} MiB)")
    return GPU(name, mib, driver, uuid, preset, reserve * 1024, offload)


TASKS = ("libero_spatial_t0", "libero_spatial_t1")
TARGET = "akita_black_bowl_1"
TARGET_LABELS = dict(zip(TASKS, ("black bowl between the plate and the ramekin", "black bowl next to the ramekin")))


@dataclass(frozen=True)
class Episode:
    id: str
    cohort: str
    task: str
    seed: int
    scenario: str
    observer: str = "exec_aware"
    speed: float | None = None
    injection_target: str | None = None
    visual_label: str | None = None
    variant: str | None = None

    def spec(self) -> dict:
        fields = asdict(self)
        for key in ("injection_target", "visual_label", "variant"):
            if fields[key] is None:
                del fields[key]
        return fields

    def flags(self) -> list[str]:
        flags = ["--task", self.task, "--seed", str(self.seed), "--event-mode", self.scenario,
                 "--observer-mode", self.observer, "--episode-cohort", self.cohort]
        if self.scenario in ("sudden_shift", "moving_target"):
            flags += ["--target-obj", self.injection_target or TARGET]
        if label := self.visual_label or (TARGET_LABELS[self.task] if self.scenario == "moving_target" else None):
            flags += ["--observer-target", label, "--eval-target-label", label]
        if self.scenario == "moving_target":
            flags += ["--speed", str(self.speed),
                      "--start-step", "10", "--mean-reversal-s", "12"]
        if self.scenario in ("sudden_shift", "human_distractor"):
            flags += ["--trigger-step", "35"]
        return flags


def tracker_matrix(plan: dict) -> list[Episode]:
    """Expand a frozen map of injection IDs and independently chosen visual phrases."""
    cohort, seeds, cases = plan["cohort"], plan["seeds"], plan["tasks"]
    if cohort not in ("seen", "heldout") or not isinstance(seeds, list) or not seeds or not cases:
        raise ValueError("expected a seen/heldout cohort with tasks and seeds")
    if any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("expected unique nonnegative integer seeds")
    episodes = []
    for task, bindings in sorted(cases.items()):
        match = re.fullmatch(r"libero_(spatial|object|goal|10)_t([0-9])", task)
        injection, label = bindings["injection_target"], bindings["visual_label"]
        if (match is None or (int(match[2]) >= 8) != (cohort == "heldout")
                or not all(isinstance(value, str) and value.strip() for value in (injection, label))):
            raise ValueError(f"invalid Phase 2 task or target binding: {task}")
        for seed in seeds:
            for suffix, scenario, speed in (
                ("static", "static", None), ("distractor", "human_distractor", None),
                ("moving-0.045", "moving_target", 0.045), ("moving-0.08", "moving_target", 0.08),
            ):
                episodes.append(Episode(f"{cohort}-{task}-s{seed}-{suffix}", cohort, task, seed, scenario,
                                        speed=speed, injection_target=injection, visual_label=label))
    return episodes


@dataclass(frozen=True)
class Variant:
    tracker_mode: str = "fuse"
    tracker_hz: int = 20
    fast_loop_mode: str | None = None


VARIANTS = {
    "phase1": Variant("off", 2),
    "phase2": Variant(),
    **{f"phase3-{mode}": Variant(fast_loop_mode=mode)
       for mode in ("off", "feedback_only", "lead_only", "full")},
}


def paired_matrix(episodes: list[Episode], variants: list[str]) -> list[Episode]:
    if not variants or len(set(variants)) != len(variants) or any(name not in VARIANTS for name in variants):
        raise ValueError("expected unique evaluation variants")
    return [replace(ep, id=f"{ep.id}-{name}", variant=name) for ep in episodes for name in variants]


def episode_matrix(stage: str, split_l4: bool = False) -> list[Episode]:
    smoke = [
        Episode("smoke-static-open", "smoke", TASKS[0], 0, "static", "none"),
        Episode("smoke-static-rt", "smoke", TASKS[0], 0, "static"),
        Episode("smoke-shift", "smoke", TASKS[0], 0, "sudden_shift"),
        Episode("smoke-moving-0.045", "smoke", TASKS[0], 0, "moving_target", speed=0.045),
        Episode("smoke-moving-0.08", "smoke", TASKS[0], 0, "moving_target", speed=0.08),
    ]
    if split_l4:
        if stage == "short":
            raise ValueError("the split L4 profile has only the static open-loop episode")
        return smoke[:1]
    short = [
        Episode(f"short-{task}-s{seed}-{suffix}", "short", task, seed, scenario, speed=speed)
        for task in TASKS for seed in (0, 1)
        for suffix, scenario, speed in (
            ("static", "static", None), ("moving-0.045", "moving_target", 0.045),
            ("moving-0.08", "moving_target", 0.08), ("shift", "sudden_shift", None),
            ("distractor", "human_distractor", None),
        )
    ]
    return {"smoke": smoke, "short": short, "all": smoke + short}[stage]
