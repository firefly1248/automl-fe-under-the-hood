"""TabPrep on LightGBM, fps_benchmark and auction_verification (external review, 2026-12-02), core env, run by hand:
`python experiments/exp10_round_cap/probe_tabprep.py [--jobs N] [--datasets K ...]`.

`ag_tabprep` (categoricals replaced by OOF target encodings, plus TE of category pairs and arithmetic features) makes LightGBM's
RMSE several times worse on these two datasets, and so does `ag_tabprep_keepcat` (the raw categoricals kept, the same new
columns added). Which part does it? Three variants of the downstream input, built from the cached `ag_tabprep` output of each
split (column provenance from its generator record: `target_encoded`, `new_columns`), each fit with the exp10 LightGBM (50,000
rounds, learning rate 0.05, early stopping 200 on the inner rows, the unit's seed):
- `te_replace`: the base view with each categorical column replaced by its own target encoding (`<column>__te`), nothing else;
- `te_add`: the base view plus every TE column (single columns and pairs), the categoricals kept;
- `arith_add`: the base view plus the arithmetic columns, no TE.
TE columns on the fit rows are out-of-fold and on the inner and test rows full-fit, as `ag_tabprep` delivers them.
Writes results/tidy/exp10_tabprep_probe.csv: per dataset, split and variant the test RMSE, the inner RMSE, the best iteration
and the number of input columns.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import yaml

from afe.data import splits as S
from afe.data.loaders import encode_y, load
from afe.generators.base import BaseView, combine
from afe.models.downstream import fit_score
from afe.paths import RESULTS, ROOT
from afe.run import cli, store
from afe.run.unit import digest

PARAMS = yaml.safe_load((ROOT / "experiments" / "exp10_round_cap" / "config.yaml").read_text())["models"]["lgbm"]
CFG4 = yaml.safe_load((ROOT / "experiments" / "exp04_open_benchmark" / "config.yaml").read_text())
VARIANTS = ("te_replace", "te_add", "arith_add")


def gen_unit(dataset: str, r: int, k: int) -> dict:
    CFG4["stages"]["probe"] = {"datasets": [dataset], "repeats": [r], "folds": [k], "arms": ["ag_tabprep"]}
    (g, _), = cli.plan(CFG4, "probe")
    return g


def fit(dataset: str, r: int, k: int, variant: str) -> dict:
    gh = digest(gen_unit(dataset, r, k))
    desc = store.read(store.record_path(CFG4["name"], "gen", gh))["result"]["describe"]
    te, new = desc["target_encoded"], desc["new_columns"]
    X, y, meta = load(dataset)
    y = encode_y(y, meta["task"])
    idx = dict(zip(("train", "inner", "test"), S.rows(S.load(dataset), r, k)))
    view = BaseView().fit(X.iloc[idx["train"]])
    parts = []
    for s in ("train", "inner", "test"):
        base = view.transform(X.iloc[idx[s]])
        out = pd.read_parquet(store.cache_dir(CFG4["name"], gh) / f"{s}.parquet")
        out.index = base.index
        if variant == "te_replace":
            cats = [c for c in view.levels if f"{c}__te" in te]
            Xs = combine(base.drop(columns=cats), out[[f"{c}__te" for c in cats]])
        elif variant == "te_add":
            Xs = combine(base, out[te])
        else:
            Xs = combine(base, out[[c for c in new if c not in te]])
        parts.append((Xs, y.iloc[idx[s]]))
    res = fit_score("lgbm", PARAMS, S.tool_seed(r, k), meta["task"], 0, *parts)
    return {"dataset": dataset, "repeat": r, "fold": k, "variant": variant, "rmse": res["test"]["rmse"], "inner_rmse": res["inner"],
            "best_iteration": res["best_iteration"], "n_features": parts[0][0].shape[1], "fit_s": res["fit_s"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--datasets", nargs="+", default=["fps_benchmark", "auction_verification"])
    a = ap.parse_args()
    jobs = [(d, r, k, v) for v in VARIANTS for d in a.datasets for r in range(2) for k in range(5)]
    jobs.sort(key=lambda j: (j[3] != "arith_add", j[0] != "fps_benchmark"))  # the widest inputs first
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(fit, *zip(*jobs)))
    path = RESULTS / "tidy" / "exp10_tabprep_probe.csv"
    df = pd.DataFrame(rows).sort_values(["dataset", "variant", "repeat", "fold"])
    if path.exists():  # a run on some datasets keeps the rows of the others
        old = pd.read_csv(path)
        df = pd.concat([old[~old.dataset.isin(a.datasets)], df])
    df.round(6).to_csv(path, index=False)
    print(df.groupby(["dataset", "variant"])[["rmse", "best_iteration", "n_features"]].mean().to_string())


if __name__ == "__main__":
    main()
