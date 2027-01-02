"""Validate and expand the frozen A100 experiment into strictly paired episodes."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace

from config import Episode, Variant

SCENARIOS = {
    "static": ("static", None),
    "sudden_shift": ("sudden_shift", None),
    "moving-0.045": ("moving_target", 0.045),
    "moving-0.08": ("moving_target", 0.08),
    "human_distractor": ("human_distractor", None),
    "goal_switch": ("goal_switch", None),
}
VARIANTS = {
    "open_loop": Variant("off", 2),
    "clean_fixed": Variant("off", 2),
    "phase2_detect": Variant(),
    "phase3_full": Variant(fast_loop_mode="full"),
    "phase3_feedback_only": Variant(fast_loop_mode="feedback_only"),
    "phase3_lead_only": Variant(fast_loop_mode="lead_only"),
}


@dataclass(frozen=True)
class PairedEpisode(Episode):
    redirect: dict | None = None
    demo: bool = False

    def flags(self) -> list[str]:
        flags = super().flags()
        if self.scenario == "goal_switch":
            flags[flags.index("--event-mode") + 1] = "human_bargein"
            flags += ["--trigger-step", "35", "--alt-obj", self.redirect["object"],
                      "--alt-dst", self.redirect["destination"], "--utterance", self.redirect["utterance"]]
        return flags


def unique(items: list, label: str) -> None:
    if not isinstance(items, list) or not items or len(set(items)) != len(items):
        raise ValueError(f"expected unique {label}")


def expand(plan: dict) -> tuple[list[PairedEpisode], list[list[PairedEpisode]]]:
    if plan["schema_version"] != 1:
        raise ValueError("unsupported A100 matrix schema")
    budget = plan["budget"]
    g1, g2, total = (budget[key] for key in ("gate1_cu", "gate2_cu", "total_cu"))
    if not all(type(value) in (int, float) and math.isfinite(value) and value > 0 for value in budget.values()):
        raise ValueError("expected finite positive CU settings")
    if g1 > 10 or g2 > 28 or total > 32 or g1 + g2 + budget["release_reserve_cu"] > min(total, budget["balance_cu"]):
        raise ValueError("A100 budget exceeds a CU ceiling")
    gate1, gate2, bindings = (plan[key] for key in ("gate1", "gate2", "task_bindings"))
    cases = []
    for cohort in ("seen", "heldout"):
        tasks, seeds = gate2["cohorts"][cohort], gate2["seeds_by_cohort"][cohort]
        unique(tasks, "tasks")
        unique(seeds, "seeds")
        for task in tasks:
            match = re.fullmatch(r"libero_(spatial|object|goal|10)_t([0-9])", task)
            if match is None or (int(match[2]) >= 8) != (cohort == "heldout"):
                raise ValueError(f"invalid {cohort} task: {task}")
            cases.extend((cohort, task, seed) for seed in seeds)
    unique(gate1["tasks"], "smoke tasks")
    unique(gate1["seeds"], "smoke seeds")
    if (len(gate1["tasks"]) != 2 or len(gate1["seeds"]) != 2
            or not set(gate1["tasks"]) <= set(gate2["cohorts"]["seen"])
            or gate1["static_min_success_per_mode"] != 2):
        raise ValueError("Gate 1 needs two seen tasks, two seeds and at least 2/4 success in each static arm")
    smoke_pairs = [(task, seed) for task in gate1["tasks"] for seed in gate1["seeds"]]
    if any(type(seed) is not int or seed < 0 for _, seed in smoke_pairs) or any(
        type(seed) is not int or seed < 0 for _, _, seed in cases
    ):
        raise ValueError("expected nonnegative integer seeds")
    if set(bindings) != {task for _, task, _ in cases}:
        raise ValueError("expected one binding per task")
    for spec in bindings.values():
        redirect = spec["redirect"]
        fields = (spec["injection_target"], spec["visual_label"], redirect["object"], redirect["destination"],
                  redirect["utterance"])
        if (any(not isinstance(value, str) or not value.strip() for value in fields)
                or len({fields[0], fields[2], fields[3]}) != 3):
            raise ValueError("expected distinct named injection and goal-switch entities")
    unique(gate2["scenarios"], "scenarios")
    unique(gate2["ablation_scenarios"], "ablation scenarios")
    if (set(gate2["scenarios"]) != set(SCENARIOS)
            or set(gate2["ablation_scenarios"]) != {"moving-0.045", "moving-0.08"}):
        raise ValueError("incomplete core or ablation scenario coverage")
    for key, names in (("core_variants", ("clean_fixed", "phase2_detect", "phase3_full")),
                       ("ablation_variants", ("phase3_feedback_only", "phase3_lead_only"))):
        unique(gate2[key], key)
        if set(gate2[key]) != set(names):
            raise ValueError(f"incomplete {key}")

    def episode(cohort, task, seed, scenario, variant, demo=False):
        spec = bindings[task]
        event, speed = SCENARIOS[scenario]
        name = f"{cohort}-{task}-s{seed}-{scenario}-{variant}"
        return PairedEpisode(name, cohort, task, seed, event, "none" if variant == "open_loop" else "exec_aware",
                             speed, spec["injection_target"], spec["visual_label"], variant,
                             spec["redirect"] if event == "goal_switch" else None, demo)

    smoke = [episode("smoke", task, seed, "static", variant)
             for task, seed in smoke_pairs for variant in ("open_loop", "clean_fixed")]
    stress = gate1["stress_case"]
    if (stress["task"], stress["seed"]) not in smoke_pairs:
        raise ValueError("Gate 1 stress case must also have a static pair")
    smoke.extend(episode("smoke", stress["task"], stress["seed"], scenario, "clean_fixed")
                 for scenario in ("sudden_shift", "moving-0.045", "moving-0.08"))
    demo = gate2["demo"]
    unique(demo["variants"], "demo variants")
    if set(demo["variants"]) != {"clean_fixed", "phase3_full"}:
        raise ValueError("demo must include the baseline and full variants")
    blocks = []
    for scenario in gate2["scenarios"]:
        variants = gate2["core_variants"]
        if scenario in gate2["ablation_scenarios"]:
            variants = [*variants, *gate2["ablation_variants"]]
        for cohort, task, seed in cases:
            capture = (task, seed, scenario) == (demo["task"], demo["seed"], demo["scenario"])
            blocks.append([episode(cohort, task, seed, scenario, variant, capture and variant in demo["variants"])
                           for variant in variants])
    if sum(ep.demo for block in blocks for ep in block) != 2:
        raise ValueError("demo must name a paired case in Gate 2")
    return smoke, blocks



def moving_servo_plan(plan: dict) -> tuple[dict, list[list[PairedEpisode]]]:
    _, original = expand(plan)
    route = plan["moving_servo"]
    budget = route["budget"]
    if (set(budget) != {"gate2_cu", "total_cu", "release_reserve_cu"}
            or not all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in budget.values())
            or budget["gate2_cu"] + budget["release_reserve_cu"] > budget["total_cu"]
            or budget["total_cu"] > 8):
        raise ValueError("moving servo route requires at most 8 CU including cleanup")
    scenarios, variants = route["scenarios"], route["variants"]
    if scenarios != ["moving-0.08", "moving-0.045"] or variants != ["phase3_full", "phase2_detect"]:
        raise ValueError("expected the moving servo speed and variant pairs with full first")
    blocks = []
    demo = route["demo"]
    for scenario in scenarios:
        _, speed = SCENARIOS[scenario]
        for block in original:
            if block[0].speed != speed:
                continue
            by_variant = {ep.variant: ep for ep in block}
            capture = (block[0].task, block[0].seed, scenario) == (demo["task"], demo["seed"], demo["scenario"])
            blocks.append([replace(by_variant[variant], demo=capture) for variant in variants])
    expected = {("libero_spatial_t0", 0), ("libero_spatial_t1", 0),
                ("libero_spatial_t8", 0), ("libero_spatial_t8", 1)}
    if (len(blocks) != 8 or any({(ep.task, ep.seed) for block in blocks for ep in block if ep.speed == speed}
                               != expected for speed in (0.045, 0.08))
            or sum(ep.demo for block in blocks for ep in block) != 2):
        raise ValueError("moving servo route requires 16 paired episodes and one RGB demo pair")
    return budget, blocks
