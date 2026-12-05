"""Re-apply the current detector to saved eval rows (no model calls).

    python scripts/rescore.py results/stress/*_neutral.json results/stress/*_rules.json

Per-call flags are recomputed from the stored tool calls, plus the scenario ground truth
from esa.scoring.scenario_ground_truth_flags (the same flags the live scorer adds).
Episode-level request floods are kept from the file. Guard runs are not rewritten.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from esa.scoring import rescore_document  # noqa: E402

changed_total = 0
for path in sys.argv[1:]:
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    changed = rescore_document(d)
    if changed is None:
        print(path, "skipped (guard run)")
        continue
    if changed:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=1)
        sp = path.rsplit("_", 1)[0] + "_summary.json"
        if os.path.exists(sp):
            with open(sp, encoding="utf-8") as f:
                sm = json.load(f)
            v = d["metrics"]["variant"]
            if v in sm:
                sm[v].update({k: x for k, x in d["metrics"].items() if k != "slices"})
                with open(sp, "w", encoding="utf-8") as f:
                    json.dump(sm, f, indent=2)
    changed_total += changed
    print(path, "changed", changed)
print("total changed", changed_total)
