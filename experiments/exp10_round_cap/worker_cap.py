"""One exp10 fit unit (core env): `python worker_cap.py <task.json>`.

The exp04 fit stage (`afe.run.worker.fit`) with the unit's model parameters. CatBoost parameters that `afe.models.downstream`
does not pass on (`one_hot_max_size` of the probe) are set by wrapping its two estimator classes, as exp07's `worker_ctr.py`
does; the downstream function imports CatBoost at call time, so the wrapper reaches it.
"""

import functools
import json
import sys
from pathlib import Path

import catboost

from afe.run import worker

CATBOOST_EXTRA = ("one_hot_max_size",)


def main(task: dict) -> dict:
    p = task["unit"]["model_params"]
    extra = {k: p[k] for k in CATBOOST_EXTRA if k in p}
    if extra:
        for name in ("CatBoostClassifier", "CatBoostRegressor"):
            setattr(catboost, name, functools.partial(getattr(catboost, name), **extra))
    return worker.fit(task)


if __name__ == "__main__":
    task = json.loads(Path(sys.argv[1]).read_text())
    Path(task["out"]).write_text(json.dumps(main(task), default=str))
