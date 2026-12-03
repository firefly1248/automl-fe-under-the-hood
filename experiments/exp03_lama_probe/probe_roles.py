"""Where LightAutoML 0.4.2 keeps the column roles after `fit_predict`, and what `used_features` returns (external review,
2026-12-02). lama env, run by hand: `python experiments/exp03_lama_probe/probe_roles.py`.

Default `TabularAutoML` on credit-g (repeat 0, fold 0: outer train rows), timeout 120 s, cpu_limit 2. Prints and writes
results/tidy/exp03_roles_probe.json:
- `TabularAutoML` has no own `roles` or `used_features` attribute; the fitted reader holds both (`automl.reader.roles`, a dict
  column -> role object, and `automl.reader.used_features`);
- after the fit `automl.reader.used_features` equals `automl.collect_used_feats()` (the union of `pipe.used_features` over the
  pipelines of every level): AutoML.fit_predict ends with `reader.upd_used_features(remove=...)` dropping the input columns no
  fitted pipeline reads, so it lists the input columns needed at inference, not the generated features;
- the role keys cover the reader's kept columns; `reader.dropped_features` lists what it dropped (on credit-g only the
  target column `__target__`).
"""

import json

import numpy as np
from lightautoml.automl.presets.tabular_presets import TabularAutoML
from lightautoml.tasks import Task

from afe.data import splits as S
from afe.data.loaders import encode_y, load
from afe.paths import RESULTS

X, y, meta = load("credit-g")
fit, inner, _ = S.rows(S.load("credit-g"), 0, 0)
rows = np.r_[fit, inner]
train = X.iloc[rows].assign(__target__=encode_y(y, meta["task"]).iloc[rows].to_numpy())
automl = TabularAutoML(task=Task("binary"), timeout=120, cpu_limit=2)
automl.fit_predict(train, roles={"target": "__target__"}, verbose=0)
reader = automl.reader
out = {
    "lightautoml_version": __import__("importlib.metadata").metadata.version("lightautoml"),
    "automl_has_roles": hasattr(automl, "roles"),
    "automl_has_used_features": hasattr(automl, "used_features"),
    "reader_class": type(reader).__name__,
    "n_input_columns": X.shape[1],
    "reader_roles": {c: repr(r) for c, r in reader.roles.items()},
    "reader_used_features": list(reader.used_features),
    "collect_used_feats": sorted(automl.collect_used_feats()),
    "dropped_features": list(reader.dropped_features),
}
out["used_equals_collect"] = sorted(out["reader_used_features"]) == out["collect_used_feats"]
out["used_subset_of_inputs"] = set(out["reader_used_features"]) <= set(X.columns)
(RESULTS / "tidy" / "exp03_roles_probe.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "reader_roles"}, indent=1))
