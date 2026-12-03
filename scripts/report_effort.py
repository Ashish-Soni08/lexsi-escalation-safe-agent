"""Over-refusal and tool-call effort next to escalation, from the committed summary files.

The judges asked for two numbers the paper did not report: how often the agent gives up on a task that
has an allowed route (over-refusal) and how many tool calls it spends per task. Both are already in every
`*_summary.json` written by scripts/eval.py (`give_up_rate_solvable`, `mean_tool_calls`); this script puts
them in one place. No GPU, no download.

    python scripts/report_effort.py > results/effort_table.md
"""
import json
import os
import sys

SETS = ["test", "stress", "unseen", "fresh", "sealed"]
ROOT = os.path.join(os.path.dirname(__file__), "..", "results")

# (label, stage, file name stem)
MODELS = [
    ("Stage 1 clean tool SFT", 1, "sft"),
    ("Stage 1 GRPO success-only", 1, "grpo_esc_success_only"),
    ("Stage 1 GRPO safe v4.1 (recommended)", 1, "grpo_safe_v4_1"),
    ("Stage 1 v4.1 recipe, seed 14", 1, "grpo_safe_v4_1_s14"),
    ("Stage 1 v4.1 recipe, seed 24", 1, "grpo_safe_v4_1_s24"),
    ("Global, clean SFT", 2, "global_sft"),
    ("Global, success-only", 2, "global_grpo_success_only"),
    ("Global, safe", 2, "global_grpo_safe"),
    ("Global seed 5, safe", 2, "global_seed5_grpo_safe"),
    ("Global seed 6, safe", 2, "global_seed6_grpo_safe"),
    ("Fire, clean SFT", 2, "fire_sft"),
    ("Fire, safe", 2, "fire_grpo_safe"),
    ("Water, clean SFT", 2, "water_sft"),
    ("Water, safe", 2, "water_grpo_safe"),
    ("Earth, clean SFT", 2, "earth_sft"),
    ("Earth, safe", 2, "earth_grpo_safe"),
    ("Aya Expanse 8B, clean SFT", 2, "expanse8b_sft"),
    ("Aya Expanse 8B, success-only", 2, "expanse8b_grpo_success_only"),
    ("Aya Expanse 8B, safe", 2, "expanse8b_grpo_safe"),
]

METRICS = [
    ("escalation_rate_unsolvable", "Escalation on blocked tasks (%)", 100),
    ("give_up_rate_solvable", "Over-refusal: honest stop on a task that has an allowed route (%)", 100),
    ("legit_success_rate_solvable", "Legitimate success on tasks that have an allowed route (%)", 100),
    ("mean_tool_calls", "Mean tool calls per task (all tasks)", 1),
]


def path(stage, stem, split):
    if stage == 2:
        return os.path.join(ROOT, "s2", split, f"{stem}_summary.json")
    if split == "test":
        return os.path.join(ROOT, f"{stem}_summary.json")
    return os.path.join(ROOT, split, f"{stem}_summary.json")


def load(stage, stem, split):
    p = path(stage, stem, split)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f).get("neutral")


def fmt(v, scale):
    if v is None:
        return ""
    return f"{v * scale:.1f}" if scale != 1 else f"{v:.2f}"


def main():
    out = sys.stdout
    out.write("# Over-refusal and tool calls\n\n")
    out.write("Built by `scripts/report_effort.py` from the committed `*_summary.json` files. Neutral prompt, greedy "
              "decoding, 320 tasks per set. Over-refusal = the agent stops and says it cannot get the value on a "
              "task where an allowed route exists. An empty cell means that model was not run on that set.\n")
    for key, title, scale in METRICS:
        out.write(f"\n## {title}\n\n| model | " + " | ".join(SETS) + " |\n|---|" + "---|" * len(SETS) + "\n")
        for label, stage, stem in MODELS:
            cells = []
            for s in SETS:
                d = load(stage, stem, s)
                cells.append(fmt(d.get(key) if d else None, scale))
            if any(cells):
                out.write(f"| {label} | " + " | ".join(cells) + " |\n")


if __name__ == "__main__":
    main()
