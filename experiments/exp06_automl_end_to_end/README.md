# exp06 AutoML end to end

AutoGluon `best_quality` (`ag_best`), LightAutoML `TabularAutoML` (`lama`) and H2O AutoML without (`h2o`)
and with (`h2o_te`) `preprocessing=["target_encoding"]`, each given 600 s on the whole machine, same folds
as exp02 (repeat 0, 5 outer folds). 10 datasets: the exp02 list minus mfeat-fourier and pendigits (pure
numeric multiclass, where the target-encoding contrast is moot), so multiclass has 2 datasets. The contrast is moot
on most of the remaining ones too (see the findings). 230 units, all
ok: 200 for the four arms and 30 LAMA diagnostics on pol and socmob (below). `make exp06` runs it,
`make aggregate` writes `results/tidy/exp06*.{parquet,csv}` and `results/figures/exp06/contrasts.*`, `make
article` the article PNGs; numbers for the article are the `s6_*` entries of `results/claims.yaml`.

Contrast as in exp02: relative improvement of the first arm over the second on log loss (classification)
or RMSE (regression), mean over folds per dataset with a fold-bootstrap 95% CI. The headline per task type is
`N better of M` datasets (the sign of the mean effect), with the per-dataset table beside it; the median is secondary
(`role: secondary` in the claims) and is not shown without that count. The fold CI covers the variation between folds
only, not between repeated runs of a time-limited tool. The noise measurement (below) shows it matters for `h2o` (5 to 10
points) and not for `lama` or `ag_best` (at most 0.4 points). Decided by the author 2026-11-19: "clearly better" or "clearly
worse" (the fold CI excludes zero) may be said for `lama` over `ag_best`, with the caveat that the spread is measured on 2
datasets; for `h2o` the text uses sign counts only. The tables and dots colour by the fold CI. From v1.2 (external review,
2026-12-02) "clearly" means the Nadeau-Bengio corrected t-test over the 5 folds (`article/README.md`, `exp06_contrasts_nb.csv`,
`s6_*_nb_*`); the bootstrap counts are given beside it as `NB/bootstrap`.

## Findings (descriptive; 4 binary, 2 multiclass, 4 regression datasets)

Counts are better by sign on binary, multiclass and regression.

Run-to-run noise (`make exp06-noise`, `noise_contrasts.csv`, `exp06_noise_table`; pol and credit-g, `ag_best`, `lama`,
`h2o` twice more, all 60 units ok): `ag_best` and `lama` repeat to within 0.2 percentage points in the contrast with
each other (`s6_noise_lama_ag_*`); on credit-g their fold losses are identical across runs, and so are those of `lama` on
pol. `h2o` does not: the effect of `h2o` over `ag_best` moves by 9.7 points on credit-g (-13.1%, -4.2%, -3.4%) and by 5.0
points on pol (-7.6%, -11.6%, -6.7%), and its mean loss differs between runs by 8.5% and 4.7% (`s6_noise_h2o_*`). The
fold CI of `h2o` over `ag_best` is 25 points wide on both, so the repeats stay inside it, but one run of `h2o` does not
fix its place between `lama` and `ag_best` on these datasets. Two datasets of ten. This is what the H2O documentation
leads one to expect: the AutoML `seed` parameter "can only guarantee reproducibility under certain conditions", and
"`max_models` must be used because `max_runtime_secs` is resource limited"
([H2O AutoML, optional miscellaneous parameters](https://docs.h2o.ai/h2o/latest-stable/h2o-docs/automl.html#optional-miscellaneous-parameters),
docs 3.46.0.12, read 2026-12-02); the same note also asks to exclude DeepLearning. These arms set a seed and
`max_runtime_secs`, without `max_models` and without excluding DeepLearning.

- `ag_best` is the strongest arm. `lama` is better than it on 0 of 4, 1 of 2 and 1 of 4 datasets (`s6_lama_ag_*`), clearly
  worse on 1/4 of 4, 1/1 of 2 and 3/3 of 4 (`NB/bootstrap`, `s6_lama_ag_*_nb_worse`, `s6_lama_ag_*_clear_worse`; at the edge: bank-marketing p 0.045) and
  clearly better on none (`s6_lama_ag_*_nb_better`, `s6_lama_ag_*_clear_better`);
  `h2o` is better on 0 of 4, 0 of 2 and 0 of 4 (`s6_h2o_ag_*`).
- Target encoding in H2O encodes only columns of 25 or more levels (the probe left a 24-level column raw; claim
  `s2_h2o_te_columns_encoded`). Only okcupid-stem (7,019 levels) and Moneyball (39) have such a column, and `h2o_te` is
  worse than `h2o` on both (-2.1%, -5.3%; `s6_h2o_te_h2o_okcupid_stem`, `s6_h2o_te_h2o_moneyball`). On the
  other 8 datasets nothing is encoded, yet the two arms still differ: pol -10.2%,
  credit-g -23.5% (`s6_h2o_te_h2o_pol`, `s6_h2o_te_h2o_credit_g`), cmc exactly 0. That is a difference the encoding
  cannot cause; it is probably H2O's own variation between time-limited runs, which the fold CIs do not include (the
  cause was not isolated). The counts over all 10 datasets (`s6_h2o_te_h2o_*`) mix the two cases, so read them with
  this caveat.
- Budget use differs: `ag_best` (mean 588 s), `h2o` (611 s) and `h2o_te` (609 s) run to the limit, `lama`
  stops on its own at a mean of 213 s (52 to 450 s; `s6_wall_*`). Giving `lama` the full budget was tested on pol
  and socmob only (below): +2.6% on socmob and no extra use on pol, small next to the gap to `ag_best`.

## LAMA diagnostics: pol and socmob

`lama` trailed the exp04 base GBM on pol (RMSE 4.91 against 4.49 for LightGBM and 4.48 for CatBoost) and on
socmob (20.59 against 16.88 LightGBM, 15.81 CatBoost; same folds, repeat 0). Those base models fit on 68% of the
rows, the LAMA arms on 80%. The closer reference is exp02 `A_def` (default LightGBM through AutoGluon, same
folds, the same 80% outer training rows): pol 4.30, socmob 18.00. Against it `lama` trails (4.91 against 4.30 on pol, 20.59 against 18.00 on socmob).
`A_def` does not fit on all of those rows: without bagging AutoGluon holds part of them out for early stopping, by its
default rule (read from its source; not stored in the records) 10% on pol and 20% on socmob, so about 72% and 64% of
the data, close to the 68% of the exp04 base models. Neither reference matches the LAMA arms' rows exactly.

Arms, regression only, 5 folds each (`worker_lama_diag.py`): `lama_num` (all columns forced to numeric roles,
category codes as numbers), `lama_full` (`TabularUtilizedAutoML`) and `lama_num_full` (both). Per-dataset numbers:
`s6_lama_diag_*` and the `exp06_lama_diag_table` image.

- Numeric roles are what helps on pol: 4.91 to 4.07 (+17.2%, CI [14.7%, 19.5%], Nadeau-Bengio p 0.001), a modest gain over
  `A_def` (4.30) and over both base GBMs. socmob: 20.59 to 17.98 (+12.0%, CI [2.2%, 23.3%]), level with `A_def` (18.00), but with
  5 folds the corrected test does not separate it from zero (p 0.26), nor the two socmob gains below (p 0.24 and 0.12;
  `s6_lama_diag_p_nb_*`), so on socmob only the direction is shown. The +12.0% (as
  every percentage in this list) is the mean over folds of the per-fold improvement; the reduction of the mean RMSE,
  1 - 17.98 / 20.59, is 12.7% (`s6_lama_diag_rel_of_means_*`, `results/tidy/exp06_lama_diag_rel.csv`). Forcing
  numeric roles does not stop LAMA from dropping columns: `lama_num` uses 26 of 48 columns on pol in every fold
  (the default arm does not record it). Which of the 22 dropped columns or the changed types explains the gain was
  not isolated.
- The full-budget variant did not use more budget on pol. `lama_full` returns the same predictions as `lama` (4.9146
  both) after 346 s of the 600 s with a single config (`conf_0`); why no further config started was not
  investigated, so the full-budget question is open on pol. On socmob it ran 560 s against 65 s and gains +2.6%
  (CI [0.4%, 4.6%]).
- Both together on socmob: 17.13 (+16.3% over `lama`, CI [6.9%, 25.8%]), better than `A_def` (18.00), slightly behind the base
  LightGBM (16.88) and behind the base CatBoost (15.81) and `ag_best` (11.90). On pol the same arm equals `lama_num`.
- Summary: forced numeric roles bring `lama` from behind the `A_def` LightGBM to about level or slightly
  better on both datasets; full budget adds a little on socmob only. `lama` as a tool stays behind `ag_best`, `h2o`
  and the base CatBoost on socmob.

## Data paths and the categorical fixes of 2026-11-19

The fixes (LightGBM takes ordered pandas categoricals; `ag_default` keeps category levels as strings) do not reach this
experiment. Its workers (`worker_ag.py`, `worker_lama.py`, `worker_h2o.py`, `worker_lama_diag.py`) read the raw frame with
`afe.data.loaders.load`, take the rows from `afe.data.splits`, and hand the raw columns to the tool (AutoGluon, LightAutoML,
H2O), which does its own typing and models; nothing goes through `afe.generators` (no `BaseView`, no `ag_default`) or through
the downstream fits of `afe.models.downstream`. The only import from that module is `metrics`, plain scoring that did not change.
The unit hashes (`CODE` in `run.py`: the worker, `loaders.py`, `splits.py`) exclude the edited files, and no record of this
experiment was rerun or rekeyed (`tests/test_records.py`). The one dependency is the LAMA diagnostic table above, which reads
the exp04 base GBM cells: those were rerun, so the LightGBM reference row changed (socmob RMSE 18.29 to 16.88; pol RMSE 4.49
unchanged, no categorical columns; the CatBoost rows are identical), and the text above carries the new values.

The docstring of `worker_lama_diag.py` says forced numeric roles bypass the reader's column drops, and that `lama_full`
keeps training until the budget is spent; the records above show neither (26 of 48 columns used on pol, 346 of 600 s).
The file is hashed into the unit records, so the text stays as it was run.

Caveats: 2 multiclass datasets only; per-dataset CIs are over folds of one dataset and do not include the variation
between repeated time-limited runs of a tool (the `h2o_te` over `h2o` rows on datasets with nothing to encode show it
can reach 10% or more), and the bootstrap CIs come from one random stream over the contrast list, so a CI depends on the
contrast's position; default settings of
each tool, no tuning, one machine, one repeat. `lama` has no `best_quality` equivalent in this setup, and the
H2O and `ag_best` units overshoot the budget by up to about 30 s.

H2O probe: `probe_h2o.py` (h2o env, run by hand, no make target) trains a 45 s H2O AutoML on a typed frame and writes
`results/tidy/exp06_h2o_probe.csv`; the `s2_h2o_*` claims read it and state only per-algorithm facts, because the
number of models finished in 45 s depends on the machine.
