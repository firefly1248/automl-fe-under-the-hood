"""exp10 round cap (external review, 2026-12-02): effects over `base` refit with raised round limits.

`python -m afe.analysis.exp10` reads the exp10 records and writes
- tidy/exp10.parquet: one row per fit (dataset, repeat, fold, arm, model, learning rate, limit, status, best iteration, RMSE);
- tidy/exp10_effects.csv: per dataset, model, setting (limit and learning rate) and arm (`base_onehot255` is the exp09 one-hot
  probe: `base` with CatBoost `one_hot_max_size=255`), over the splits where the arm and `base` with the same setting are ok: the
  relative reduction of the mean RMSE over `base` (as exp04_effects.csv and exp09_effects.csv) with the paired bootstrap 95% CI
  over the splits (one random stream, sorted order), the Nadeau-Bengio p (J = 10, n_test / n_train of the fit rows), the share of
  fits within 25 rounds of the limit (arm and base), and the same effect at the exp04 limits (`effect_exp04`: exp04 or exp09
  records, the one-hot probe from tidy/exp09_onehot_probe.csv).
"""

import numpy as np
import pandas as pd
import yaml

from afe.analysis import exp02
from afe.analysis.cat_subgroup import effect_ci
from afe.analysis.caps import LIMIT_KEY, NEAR
from afe.analysis.stats import nb_test
from afe.paths import RESULTS, ROOT

EXP = "exp10_round_cap"
CFG = yaml.safe_load((ROOT / "experiments" / EXP / "config.yaml").read_text())


def tidy() -> pd.DataFrame:
    rows = []
    for r in exp02.records(EXP):
        u, res = r["unit"], r.get("result") or {}
        p = u["model_params"]
        rows.append({"dataset": u["dataset"], "repeat": u["repeat"], "fold": u["fold"], "model": u["model"],
                     "arm": "base_onehot255" if "one_hot_max_size" in p else u["arm"], "limit": p[LIMIT_KEY[u["model"]]],
                     "learning_rate": p["learning_rate"], "status": r["status"], "wall_s": r["wall_s"],
                     "best_iteration": res.get("best_iteration"), "rmse": (res.get("test") or {}).get("rmse"),
                     "n_train": (res.get("n_rows") or {}).get("train"), "n_test": (res.get("n_rows") or {}).get("test")})
    return pd.DataFrame(rows)


def old_effects() -> pd.DataFrame:
    """Effect over base at the exp04 limits for the same datasets, arms and models."""
    e4 = pd.read_csv(RESULTS / "tidy" / "exp04_effects.csv").query("effect == 'rmse_rel' and rule == 'complete_cases'")
    e9 = pd.read_csv(RESULTS / "tidy" / "exp09_effects.csv").query("arm in ['base_numcast', 'base_codes']")
    p = pd.read_csv(RESULTS / "tidy" / "exp09_onehot_probe_effects.csv")
    return pd.concat([e4[["dataset", "model", "arm", "value"]].rename(columns={"value": "effect_exp04"}),
                      e9[["dataset", "model", "arm", "effect"]].rename(columns={"effect": "effect_exp04"}),
                      pd.DataFrame({"dataset": ["fps_benchmark"], "model": ["catboost"], "arm": ["base_onehot255"],
                                    "effect_exp04": p.effect.to_numpy()})])


def effects(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[df.status == "ok"].assign(capped=lambda d: d.limit - (d.best_iteration + (d.model == "catboost")) <= NEAR)  # CatBoost counts from 0
    key = ["dataset", "model", "limit", "learning_rate", "repeat", "fold"]
    base = ok[ok.arm == "base"][key + ["rmse", "capped", "n_train", "n_test"]].rename(columns={"rmse": "base_rmse", "capped": "base_capped"})
    d = ok[ok.arm != "base"].merge(base, on=key, suffixes=("", "_b"))
    rng = np.random.default_rng(0)
    rows = []
    for (dataset, model, limit, lr, arm), g in d.sort_values(key[:4] + ["arm"]).groupby(
            ["dataset", "model", "limit", "learning_rate", "arm"], sort=False):
        e, lo, hi = effect_ci(g.rmse.to_numpy(), g.base_rmse.to_numpy(), "regression", rng)
        _, p = nb_test((g.base_rmse - g.rmse).to_numpy(), float(np.mean(g.n_test / g.n_train)))
        rows.append({"dataset": dataset, "model": model, "limit": limit, "learning_rate": lr, "arm": arm, "n_splits": len(g),
                     "effect": e, "ci_lo": lo, "ci_hi": hi, "p_nb": p, "rmse": g.rmse.mean(), "base_rmse": g.base_rmse.mean(),
                     "share_capped": g.capped.mean(), "base_share_capped": g.base_capped.mean()})
    return pd.DataFrame(rows).merge(old_effects(), on=["dataset", "model", "arm"], how="left")


def main() -> None:
    df = tidy()
    if df.empty:
        return print("exp10: no records yet (make exp10)")
    df.to_parquet(RESULTS / "tidy" / "exp10.parquet", index=False)
    effects(df).round(6).to_csv(RESULTS / "tidy" / "exp10_effects.csv", index=False)
    probe = RESULTS / "tidy" / "exp10_tabprep_probe.csv"  # probe_tabprep.py, run by hand: mean test RMSE per variant
    if probe.exists():
        pd.read_csv(probe).groupby(["dataset", "variant"], as_index=False)[["rmse", "best_iteration", "n_features"]].mean().round(
            6).to_csv(RESULTS / "tidy" / "exp10_tabprep_probe_means.csv", index=False)
    print(f"exp10: {len(df)} fits, {int((df.status == 'ok').sum())} ok")


if __name__ == "__main__":
    main()
