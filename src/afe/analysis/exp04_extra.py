"""exp04 additions of the external review (2026-12-02).

`python -m afe.analysis.exp04_extra` reads tidy/exp04_summary.csv and exp04_effects.csv and writes
- tidy/exp04_holm72.csv: the 72 primary-effect cells of each failure rule (task, effect, model, arm) with the Wilcoxon p, the Holm
  p within the 9 arms of the cell's group (`wilcoxon_p_holm`, as in exp04_summary.csv) and Holm over all 72 cells of the rule
  (`wilcoxon_p_holm72`);
- tidy/exp04_effect_range.csv: per arm, downstream model and effect (`rmse_rel` on regression, `logloss_rel` on binary and
  multiclass together, `auc_diff` on binary; base-fallback rule, as the headline medians), the smallest and the largest
  per-dataset effect and its dataset. `rmse_rel` and `logloss_rel` are the relative reduction of the mean loss over the splits
  (1 - arm mean / base mean), `auc_diff` the difference of the mean AUC; `ratio` is arm loss over base loss of the means
  (1 - effect, empty for `auc_diff`), so 4.9 reads "4.9 times the base RMSE"; `n_tied` counts the datasets at that same
  value (the named one is the first of them by name).
"""

import pandas as pd

from afe.analysis.stats import holm
from afe.paths import RESULTS

TIDY = RESULTS / "tidy"


def holm72(summ: pd.DataFrame) -> pd.DataFrame:
    cols = ["rule", "task", "effect", "model", "arm", "n_datasets", "median_effect", "wilcoxon_p", "wilcoxon_p_holm"]
    out = []
    for rule, g in summ[summ.in_family].groupby("rule"):
        g = g[cols].copy()
        assert len(g) == 72, (rule, len(g))
        g["wilcoxon_p_holm72"] = holm(g.wilcoxon_p.to_numpy())
        out.append(g)
    return pd.concat(out).sort_values(["rule", "wilcoxon_p"]).reset_index(drop=True)


def effect_range(eff: pd.DataFrame) -> pd.DataFrame:
    e = eff[(eff.rule == "base_fallback") & eff.effect.isin(["rmse_rel", "logloss_rel", "auc_diff"])].dropna(subset=["value"])
    rows = []
    for (arm, model, effect), g in e.groupby(["arm", "model", "effect"]):
        for end, r in (("min", g.loc[g.value.idxmin()]), ("max", g.loc[g.value.idxmax()])):
            rows.append({"arm": arm, "model": model, "effect": effect, "end": end, "n_datasets": len(g), "dataset": r.dataset,
                         "task": r.task, "value": r.value, "n_tied": int((g.value == r.value).sum()), "ratio": None if effect == "auc_diff" else 1 - r.value})
    return pd.DataFrame(rows)


def main() -> None:
    holm72(pd.read_csv(TIDY / "exp04_summary.csv")).round(6).to_csv(TIDY / "exp04_holm72.csv", index=False)
    effect_range(pd.read_csv(TIDY / "exp04_effects.csv")).round(6).to_csv(TIDY / "exp04_effect_range.csv", index=False)
    print("exp04_holm72.csv, exp04_effect_range.csv written")


if __name__ == "__main__":
    main()
