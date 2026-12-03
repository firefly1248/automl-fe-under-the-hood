"""Round cap (external review, 2026-12-02): the share of downstream fits whose best iteration is within 25 rounds of the round
limit, per experiment, dataset and model.

`python -m afe.analysis.caps` reads the run records and writes
- tidy/cap_fits.csv: one row per ok fit that records a round count: exp, dataset, arm, model, limit, best_iteration, capped;
- tidy/cap_share.csv: per exp, dataset and model: n_fits, n_capped, share;
- tidy/cap_share_summary.csv: per exp and model over all its datasets: n_fits, n_capped, share, n_datasets and
  n_datasets_over_20pct (datasets where more than 20% of the fits are capped).
Capped means limit - rounds <= 25, where rounds is the number of rounds up to the best one: LightGBM `best_iteration_` (counted
from 1), CatBoost `get_best_iteration()` + 1 (it counts from 0), and for AutoGluon the `num_boost_round`, `iterations` or
`n_estimators` of the fitted model (a count). Experiments: exp04 (both repeats, limits 5,000 LightGBM and 3,000 CatBoost), exp07 (CatBoost with
`max_ctr_complexity=1`), exp09 (`base_numcast`, `base_codes`), exp10 (raised limits), and in exp02 every model that early-stops
and records its round count: the LightGBM families (LightGBM, LightGBMXT, LightGBMLarge, LightGBMPrep), CatBoost and XGBoost of
the single-model arms and of `medium_quality` (`C`); AutoGluon's default limit is 10,000 for all three. The 8 bag children of
each `A_bag` fit are left out: they would count one configuration eight times. The bagged arms D, D0 and E keep no round count.
"""

import pandas as pd
import yaml

from afe.analysis import exp02
from afe.paths import RESULTS, ROOT
from afe.run import cli

NEAR = 25
OVER = 0.2
AG_LIMIT = 10_000
AG_ROUNDS = {"LightGBM": "num_boost_round", "LightGBMPrep": "num_boost_round", "LightGBMXT": "num_boost_round",
             "LightGBMLarge": "num_boost_round", "CatBoost": "iterations", "XGBoost": "n_estimators"}  # early-stopped families
LIMIT_KEY = {"lgbm": "n_estimators", "catboost": "iterations"}


def _exp04() -> pd.DataFrame:
    proto = yaml.safe_load((ROOT / "experiments" / "exp04_open_benchmark" / "config.yaml").read_text())["protocol"]["models"]
    d = pd.read_parquet(RESULTS / "tidy" / "exp04.parquet").query("status == 'ok'")
    return pd.DataFrame({"exp": "exp04", "dataset": d.dataset, "arm": d.arm, "model": d.model,
                         "limit": d.model.map({m: p[LIMIT_KEY[m]] for m, p in proto.items()}), "best_iteration": d.best_iteration})


def _fit_records(exp: str, rows) -> pd.DataFrame:
    """rows: (dataset, fit unit, fit record) of a downstream experiment."""
    out = [{"exp": exp, "dataset": ds, "arm": u["arm"] if "one_hot_max_size" not in u["model_params"] else "base_onehot255",
            "model": u["model"], "limit": u["model_params"][LIMIT_KEY[u["model"]]], "best_iteration": r["result"]["best_iteration"]}
           for ds, u, r in rows if r and r["status"] == "ok"]
    return pd.DataFrame(out)


def _exp09() -> pd.DataFrame:
    cfg = yaml.safe_load((ROOT / "experiments" / "exp09_numcast" / "config.yaml").read_text())
    return _fit_records("exp09", ((g["dataset"], f, r) for g, _, fits in cli.records(cfg, "run") for f, r in fits))


def _exp02() -> pd.DataFrame:
    rows = []
    for r in exp02.records():
        if r["status"] != "ok":
            continue
        u = r["unit"]
        for name, m in r["result"]["models"].items():
            family = name.split("_")[0]
            if family not in AG_ROUNDS:
                continue
            key = AG_ROUNDS[family]
            limit = (m.get("hyperparameters") or {}).get(key, AG_LIMIT)
            f = m.get("hyperparameters_fit") or {}
            if key in f:
                rows.append({"exp": "exp02", "dataset": u["dataset"], "arm": u["arm"], "model": family, "limit": limit,
                             "best_iteration": f[key]})
    return pd.DataFrame(rows)


def fits() -> pd.DataFrame:
    parts = [_exp04(), _exp02(),
             _fit_records("exp07", ((r["unit"]["dataset"], r["unit"], r) for r in exp02.records("exp07_ctr_ablation"))),
             _exp09(),
             _fit_records("exp10", ((r["unit"]["dataset"], r["unit"], r) for r in exp02.records("exp10_round_cap")))]
    d = pd.concat([p for p in parts if len(p)], ignore_index=True)
    d["capped"] = d.limit - (d.best_iteration + (d.model == "catboost")) <= NEAR  # downstream CatBoost counts from 0
    return d


def share(d: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    return d.groupby(by).agg(n_fits=("capped", "size"), n_capped=("capped", "sum"), share=("capped", "mean")).reset_index()


def main() -> None:
    d = fits()
    d.to_csv(RESULTS / "tidy" / "cap_fits.csv", index=False)
    per = share(d, ["exp", "dataset", "model"])
    per.round(6).to_csv(RESULTS / "tidy" / "cap_share.csv", index=False)
    summ = share(d, ["exp", "model"])
    g = per.groupby(["exp", "model"])
    summ["n_datasets"] = g.size().to_numpy()
    summ["n_datasets_over_20pct"] = g.share.agg(lambda s: int((s > OVER).sum())).to_numpy()
    summ.round(6).to_csv(RESULTS / "tidy" / "cap_share_summary.csv", index=False)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
