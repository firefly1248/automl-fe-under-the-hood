"""Per-dataset significance by the Nadeau-Bengio corrected resampled t-test (external review, 2026-12-02), next to the percentile
bootstrap over the splits that "clearly better / worse" used before.

Test: `afe.analysis.stats.nb_test` on the per-split values whose mean is the reported effect, two-sided, alpha 0.05, with
J = the number of splits (10 for exp04 and exp07: two repeats of 5-fold CV; 5 for exp02 and exp06) and the correction
n_test / n_train, n_train being the rows the model was fitted on (exp04 and exp07: the fit rows, 68% of a dataset, about 0.294;
exp02 and exp06: the outer train the tool gets, 80%, about 0.25), the mean over the splits of the dataset. A dataset is
`nb_better` (`nb_worse`) when p < 0.05 and the mean effect is above (below) zero.

Per-split values: exp04 subgroup, the paired difference of the metric (arm minus base for AUC, base minus arm for a loss; its
mean is the effect up to the constant base mean); exp02 and exp06, the per-fold relative improvement of the first arm over the
second (`loss`, the eval metric as in exp02_contrasts.csv) and, on binary datasets, the per-fold AUC difference, arm minus
reference (`auc`); exp07, the per-fold `ctr=1 minus default` difference of the arm's effect over base.

`python -m afe.analysis.nb` writes, keeping the bootstrap verdict (`n_clear_*`, from the existing tables) as its own column:
- tidy/exp04_cat_effects_nb.csv, exp04_cat_summary_nb.csv (`skrub_tv`, `ag_default`; afe.analysis.cat_subgroup);
- tidy/exp02_contrasts_nb.csv, exp02_contrasts_summary_nb.csv, exp06_contrasts_nb.csv, exp06_contrasts_summary_nb.csv
  (every contrast; summaries per contrast, task and metric, for the contrasts of the existing summaries). The `auc` rows have a
  fold bootstrap CI of their own (one random stream, seed 0, in contrast and dataset order);
- tidy/exp07_effects_nb.csv, exp07_summary_nb.csv.
"""

import numpy as np
import pandas as pd

from afe.analysis import cat_subgroup, exp02, exp06, exp07
from afe.analysis.stats import ALPHA, nb_test
from afe.paths import RESULTS

TIDY = RESULTS / "tidy"
N_BOOT = 10_000


def verdict(diffs: np.ndarray, ratio: float) -> tuple[float, str]:
    _, p = nb_test(np.asarray(diffs, float), ratio)
    return p, ("better" if diffs.mean() > 0 else "worse") if p < ALPHA else "none"


def counts(g: pd.DataFrame) -> dict:
    return {"n_nb_better": int((g.nb == "better").sum()), "n_nb_worse": int((g.nb == "worse").sum())}


# exp04 subgroup -------------------------------------------------------------------------------------------------------------

def cat_effects(exp04: pd.DataFrame, eff: pd.DataFrame) -> pd.DataFrame:
    d = exp04[exp04.arm.isin(cat_subgroup.ARMS) & (exp04.status == "ok") & (exp04.base_status == "ok") & exp04.primary]
    rows = []
    for (arm, model, dataset), g in d.groupby(["arm", "model", "dataset"], observed=True, sort=True):
        m = cat_subgroup.METRIC[g.task.iloc[0]]
        a, b = g[m].to_numpy(), g[f"base_{m}"].to_numpy()
        p, nb = verdict(a - b if m == "auc" else b - a, float(np.mean(g.base_n_test / g.base_n_train)))
        rows.append({"arm": arm, "model": model, "dataset": dataset, "p_nb": p, "nb": nb})
    return eff.merge(pd.DataFrame(rows), on=["arm", "model", "dataset"])


def cat_summary(eff: pd.DataFrame, summ: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (arm, model), g in eff.groupby(["arm", "model"]):
        for task in ["all", "binary", "multiclass", "regression"]:
            t = g if task == "all" else g[g.task == task]
            rows.append({"arm": arm, "model": model, "task": task, **counts(t[t.has_cat])})
    keep = ["arm", "model", "task", "n_datasets", "n_better", "n_equal", "n_clear_better", "n_clear_worse"]
    return summ[keep].merge(pd.DataFrame(rows), on=["arm", "model", "task"])


# exp02 and exp06 ------------------------------------------------------------------------------------------------------------

def ratios(exp: str) -> dict[str, float]:
    """Per dataset, the mean over its records of n_test / n_train (the outer train the tool is given)."""
    r = pd.DataFrame([{"dataset": x["unit"]["dataset"], "ratio": x["result"]["n_rows"]["test"] / x["result"]["n_rows"]["train"]}
                      for x in exp02.records(exp) if x["status"] == "ok"])
    return r.groupby("dataset").ratio.mean().to_dict()


def contrasts_nb(df: pd.DataFrame, pairs: dict, per: pd.DataFrame, ratio: dict) -> pd.DataFrame:
    """`df`: the tidy unit table; `per`: the existing per-dataset contrast table (loss rows, with their bootstrap CI)."""
    ok = df[df.status == "ok"].copy()
    ok["loss"] = [getattr(r, exp02.METRIC[r.task]) for r in ok.itertuples()]
    key = ["dataset", "task", "fold"]
    wide = {m: ok.pivot_table(index=key, columns="arm", values=m).reset_index() for m in ("loss", "auc")}
    rng = np.random.default_rng(0)  # the auc bootstrap only: the loss CIs are the ones of exp02_contrasts.csv
    rows = []
    for name, (arm, ref) in pairs.items():
        for metric, w in wide.items():
            if arm not in w or ref not in w:
                continue
            for (dataset, task), g in w.groupby(["dataset", "task"]):
                if metric == "auc" and task != "binary":
                    continue
                g = g.dropna(subset=[arm, ref])
                if not len(g):
                    continue
                d = ((g[ref] - g[arm]) / g[ref] if metric == "loss" else g[arm] - g[ref]).to_numpy()
                p, nb = verdict(d, ratio[dataset])
                row = {"contrast": name, "dataset": dataset, "task": task, "metric": metric, "n_folds": len(d),
                       "effect": d.mean(), "p_nb": p, "nb": nb}
                if metric == "auc":
                    boot = rng.choice(d, size=(N_BOOT, len(d)), replace=True).mean(axis=1)
                    row |= {"ci_lo": np.quantile(boot, 0.025), "ci_hi": np.quantile(boot, 0.975)}
                rows.append(row)
    out = pd.DataFrame(rows)
    loss = out[out.metric == "loss"].drop(columns=["effect", "ci_lo", "ci_hi"]).merge(per, on=["contrast", "dataset", "task", "n_folds"], how="left")
    assert loss.effect.notna().all(), "a loss row has no bootstrap row in the existing contrast table"
    return pd.concat([loss, out[out.metric == "auc"]])[["contrast", "dataset", "task", "metric", "n_folds", "effect", "ci_lo",
                                                         "ci_hi", "p_nb", "nb"]]


def contrasts_summary(per: pd.DataFrame, names) -> pd.DataFrame:
    rows = []
    for (contrast, task, metric), g in per[per.contrast.isin(names)].groupby(["contrast", "task", "metric"]):
        rows.append({"contrast": contrast, "task": task, "metric": metric, "n_datasets": len(g),
                     "n_better": int((g.effect > 0).sum()), "n_clear_better": int((g.ci_lo > 0).sum()),
                     "n_clear_worse": int((g.ci_hi < 0).sum()), **counts(g)})
    return pd.DataFrame(rows)


# exp07 ----------------------------------------------------------------------------------------------------------------------

def exp07_nb(eff: pd.DataFrame, exp04: pd.DataFrame) -> pd.DataFrame:
    """The per-fold `ctr1 - default` values rebuilt as in afe.analysis.exp07.effects; asserts their mean equals effect_diff."""
    df = exp07.tidy()
    default = exp07.default_fits(exp04, sorted(df.dataset.unique()))
    key = ["dataset", "task", "repeat", "fold"]
    w = (default.pivot_table(index=key, columns="arm", values="loss").add_suffix("_default")
         .join(df[df.status == "ok"].pivot_table(index=key, columns="arm", values="loss").add_suffix("_ctr1"), how="inner")
         .reset_index())
    ratio = (exp04[exp04.base_status == "ok"].assign(r=lambda x: x.base_n_test / x.base_n_train)
             .groupby("dataset").r.mean().to_dict())
    rows = []
    for dataset, g in w.groupby("dataset"):
        task = g.task.iloc[0]
        for arm in ["base", *exp07.ARMS]:
            if arm == "base":
                ga = g.dropna(subset=["base_default", "base_ctr1"])
                diff = exp07.gain(task, ga.base_default, ga.base_ctr1).to_numpy()
            else:
                if f"{arm}_default" not in g or f"{arm}_ctr1" not in g:
                    continue
                ga = g.dropna(subset=["base_default", "base_ctr1", f"{arm}_default", f"{arm}_ctr1"])
                if not len(ga):
                    continue
                diff = (exp07.gain(task, ga.base_ctr1, ga[f"{arm}_ctr1"]) - exp07.gain(task, ga.base_default, ga[f"{arm}_default"])).to_numpy()
            p, nb = verdict(diff, ratio[dataset])
            rows.append({"arm": arm, "dataset": dataset, "p_nb": p, "nb": nb, "diff_check": diff.mean()})
    out = eff.merge(pd.DataFrame(rows), on=["arm", "dataset"])
    assert len(out) == len(eff) and np.allclose(out.diff_check, out.effect_diff, rtol=0, atol=1e-6), "per-fold values do not match exp07_effects.csv"
    return out.drop(columns="diff_check")


def exp07_summary(eff: pd.DataFrame, summ: pd.DataFrame) -> pd.DataFrame:
    return summ.merge(pd.DataFrame([{"arm": a, **counts(g)} for a, g in eff.groupby("arm")]), on="arm")


def main() -> None:
    exp04 = pd.read_parquet(TIDY / "exp04.parquet")
    ce = cat_effects(exp04, pd.read_csv(TIDY / "exp04_cat_effects.csv"))
    ce.round(6).to_csv(TIDY / "exp04_cat_effects_nb.csv", index=False)
    cat_summary(ce, pd.read_csv(TIDY / "exp04_cat_summary.csv")).to_csv(TIDY / "exp04_cat_summary_nb.csv", index=False)

    for tag, mod, pairs in (("exp02", exp02, exp02.CONTRASTS), ("exp06", exp06, exp06.CONTRASTS | exp06.DIAG)):
        per = contrasts_nb(pd.read_parquet(TIDY / f"{tag}.parquet"), pairs, pd.read_csv(TIDY / f"{tag}_contrasts.csv"),
                           ratios(mod.EXP))
        per.round(6).to_csv(TIDY / f"{tag}_contrasts_nb.csv", index=False)
        names = set(pd.read_csv(TIDY / f"{tag}_contrasts_summary.csv").contrast)
        contrasts_summary(per, names).to_csv(TIDY / f"{tag}_contrasts_summary_nb.csv", index=False)

    e7 = exp07_nb(pd.read_csv(TIDY / "exp07_effects.csv"), exp04)
    e7.round(6).to_csv(TIDY / "exp07_effects_nb.csv", index=False)
    exp07_summary(e7, pd.read_csv(TIDY / "exp07_summary.csv")).to_csv(TIDY / "exp07_summary_nb.csv", index=False)
    print("nb tables written")


if __name__ == "__main__":
    main()
