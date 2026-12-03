"""exp02 bagging arm (autogluon env, external review of 2026-12-02): `python worker_bag.py <task.json>`.

- A_bag: AutoGluon's default LightGBM (`GBM` with default hyperparameters, as `A_def`) bagged as in `best_quality`: the preset
  with `num_stack_levels=0` and `dynamic_stacking=False`, exactly the settings of `D0` except the portfolio. AutoGluon then picks
  `num_bag_folds` and `num_bag_sets` from the row count as for `D` and `D0` (8 folds, 1 set on every exp02 dataset), with no
  stacking and no other model. `A_bag - A_def` is the bagging effect on one model, `D0 - A_bag` the effect of the portfolio's
  other models on top of a bagged LightGBM.

Besides the `worker.py` result it records, per bagged model, each bag child's fitted hyperparameters (`children_fit`, which holds
the child's `num_boost_round`), read from the saved predictor.
"""

import json
import sys
from pathlib import Path

import worker
from autogluon.tabular import TabularPredictor

ARMS = {"A_bag": {"presets": "best_quality", "num_stack_levels": 0, "dynamic_stacking": False, "hyperparameters": {"GBM": [{}]}}}
arm_kwargs = worker.arm_kwargs
worker.arm_kwargs = lambda arm: ARMS[arm] if arm in ARMS else arm_kwargs(arm)


def main(task: dict) -> dict:
    out = worker.main(task)
    info = TabularPredictor.load(task["ag_path"]).info()["model_info"]
    for name, m in out["models"].items():
        children = info[name].get("children_info") or {}
        m["children_fit"] = {c: i.get("hyperparameters_fit") for c, i in children.items()}
    return out


if __name__ == "__main__":
    task = json.loads(Path(sys.argv[1]).read_text())
    Path(task["out"]).write_text(json.dumps(main(task), default=str))
