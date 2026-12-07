# exp02 AutoGluon ablation

Article: ["AutoGluon beat a default LightGBM on 12 of 12 datasets. I took the ensemble apart to see why"](https://iliaekhlakov.medium.com/autogluon-beat-a-default-lightgbm-on-12-of-12-datasets-i-took-the-ensemble-apart-to-see-why-4887dc9d046e).

What in AutoGluon's gain comes from new features, from model diversity, from stacking, and from the
portfolio. 12 datasets (4 per task type, rule below), repeat 0, 5 outer folds, `time_limit=600`,
log loss or RMSE as the eval metric, one unit at a time on the whole machine. Arms: 7 main ones (`worker.py`
docstring), `A_bag` (`worker_bag.py`, added 2026-12-02), 4 single-model diagnostics on all datasets (`worker_single.py`) and 4 hyperparameter-group arms on
elevators, kr-vs-kp and socmob (`worker_hp.py`, `hp_groups` in `config.yaml`). 780 units, all ok (420 + 60 + 240 + 60).
`make exp02` runs it, `make aggregate` writes the tables and `results/figures/exp02/*`, `make article` the article
PNGs.

Dataset rule (plan section 8, `config.yaml`): from the 50 primary datasets (`results/datasets.csv`, `primary`), those with at most
60,000 rows, ordered by OpenML data id; per task type the first two with a categorical column of 10 or more levels (`hicard`) and
the first two without; multiclass has only one such dataset under 60,000 rows (okcupid-stem), so its other three come from those
without. That gives kr-vs-kp, credit-g, sick and bank-marketing (binary; credit-g and bank-marketing are the high-cardinality
pair), mfeat-fourier, cmc, pendigits and okcupid-stem (multiclass), pol, elevators, socmob and Moneyball (regression; socmob and
Moneyball). Recomputing the rule from `datasets.csv` gives exactly this list.

Contrast = relative improvement of the first arm over the second on the eval metric (positive favours the
first), mean over folds per dataset with a fold-bootstrap 95% CI. Per task type the result is `N better of M`
datasets (`n_better` of `n_datasets`, the sign of the mean effect), and for single-model contrasts the number of them
clearly better or clearly worse (the fold CI excludes zero) is given in brackets, with the per-dataset table beside it.
The median over 4 datasets is a secondary column, not a result. Numbers live in
`results/tidy/exp02_contrasts_summary.csv` and `results/claims.yaml` (`s2_*`; `*_median` entries are
`role: secondary`). The fold CI covers the variation between folds only. For `C`, `D`, `D0` and `E` (time-limited ensembles) the variation
between repeated runs of the same unit was measured on pol and credit-g for `D` and `E` only (noise section below): at most 0.4
percentage points; `C` and `D0` were not repeated (the noise runs reuse the run 0 of `D0`), and credit-g finishes before the time
limit and repeats identically, so the bound rests on pol alone. On that basis the text may say "clearly better" or "clearly worse" (in v1.2 by the Nadeau-Bengio test, below) for these contrasts,
with the caveat that the spread is measured on 2 datasets of 12; the sign count stays the headline and the CI count is given
next to it (decided by the author 2026-11-19). The tables and dots colour by the fold CI.

From v1.2 (external review, 2026-12-02) "clearly better" and "clearly worse" mean the Nadeau-Bengio corrected t-test over
the 5 folds rejects zero at p < 0.05 (`article/README.md`; `exp02_contrasts_nb.csv`, `exp02_contrasts_summary_nb.csv`, claims
`s2_*_nb_*`); the fold-bootstrap counts below are kept after a slash as `NB/bootstrap`. Binary datasets also get AUC
(`metric == 'auc'` in the same tables, `exp02_contrasts_nb_table`).

The article tables are anchored on `A_def`, AutoGluon's default LightGBM: `B_def` over `A_def` (new features with
default hyperparameters) and `D` over `A_def` (the full ensemble) are the main contrasts, next to `D` over `D0`,
`E` over `D0` and `B` over `B2`. `B` over `A` and `D` over `A`, which use the `_r13` baseline, are in a separate table
(`_r13` in a single model, below).

## Findings (descriptive; 4 datasets per task type)

Counts are better by sign on binary, multiclass and regression; the number clearly better follows in brackets as
`NB/bootstrap` for single-model contrasts, and for `D` over `A_def` (clearly better 3/3, 3/4, 4/4 of 4, none clearly worse),
`D` over `D0` (clearly better 0/0, 1/2, 2/2; clearly worse 0/0, 1/1, 0/0) and `E` over `D0` (clearly better 0/0, 1/1, 0/0;
clearly worse 0/4, 0/1, 1/2), in the order binary, multiclass, regression (`s2_*_nb_*`, `s2_*_clear_*`).

- `D` over `A_def`: 4, 4 and 4 of 4 by sign (`s2_d_a_def_*`). `D` is `best_quality` with the 2023 portfolio, bagging
  and stacking; it has no TabPrep model, and it bundles many models, so it does not say which part helps.
- `B_def` over `A_def` (the `_r13` feature group with default hyperparameters, one model against one model): 1 (0/0), 2
  (1/2) and 2 (1/2) of 4 (`s2_single_b_def_a_def_*`).
- Bagging alone (`A_bag` over `A_def`; `A_bag` is the default LightGBM bagged as `best_quality` bags, 8 folds, no stacking,
  `worker_bag.py`): 4, 4 and 4 of 4 by sign, clearly better 1/4, 2/4 and 3/4, none clearly worse (`s2_abag_adef_*`; at the edge:
  okcupid-stem p 0.049). The portfolio on top of the same bagging (`D0` over `A_bag`): 4, 4 and 4 of 4, clearly better 3/3, 3/4
  and 3/3, none clearly worse (`s2_d0_abag_*`; at the edge: credit-g p 0.047, pendigits p 0.040). So bagging one default model
  is better by sign on all 12 datasets (clearly on 6) and the 2023 portfolio adds to it on all 12 (clearly on 9).
- `B` over `A_def` (the full `_r13` model against AutoGluon's default LightGBM): 1, 4 and 2 of 4 by sign, clearly better 1/1,
  2/4, 0/2, clearly worse 1/3, 0/0, 1/1 (`s2_b_adef_*`; at the edge: credit-g p 0.043; the regression loss is elevators, where `B` trains to AutoGluon's 10,000-round cap).
- Stacking over the same portfolio (`D` over `D0`): 1, 2 and 3 of 4 by sign. On all four binary datasets `D`
  trained no level-2 models (model counts equal `D0`'s, for example 109 and 109 on credit-g), so there `D` over `D0`
  compares two runs of the same configuration, and two datasets are exactly equal. It is a stacking comparison on
  multiclass and regression only. Why (found 2026-12-02): `D` never sets `num_stack_levels`; `best_quality` sets
  `auto_stack=True`, and AutoGluon 1.6.3 then chooses the levels in `get_validation_and_stacking_method`
  (`autogluon/tabular/configs/pipeline_presets.py`): the size curve allows one level from 750 training rows, but it is used
  only if dynamic stacking is on, or a bag holdout is used (from 1,000,000 rows), or the problem is not binary. `D` turns
  dynamic stacking off (`dynamic_stacking=False`, so that `D` and `D0` spend the same budget), so on a binary problem the
  level count stays 0. Calling the function with the outer-train sizes of the exp02 datasets gives 8 bag folds, 1 set and 0
  stack levels on the four binary ones and 1 level on the others; with dynamic stacking left on (the preset's `auto`) every
  dataset gets 1 level. So the "1 level" of `best_quality` holds only with its dynamic stacking. Largest gains: pol +17.5%, pendigits +10.3%;
  cmc is -1.6% (`s2_d_d0_*`).
- The 2025 portfolio with `GBM_PREP` and no stacking (`E` over `D0`): 0, 2 and 1 of 4 by sign; negative on all 4
  binary datasets, on pendigits and cmc (-24.9% and -0.03%) and on 3 of 4 regression datasets (`s2_e_d0_*`). The arms are not matched in
  effort: `E` trains 6 to 18 models (including ensembles) and stops early (mean 346 s), `D0` 14 to 109 and runs to the
  budget (mean 559 s), so the contrast mixes the portfolio with the amount of search.
- `B` over `B2` changes the features and the hyperparameters (`B2` is the portfolio's `_r21`: `extra_trees=False`,
  learning rate 0.013, 20 leaves, no feature group): 1 (0/0), 4 (2/4) and 4 (2/4) of 4; clearly worse on 2/2 binary datasets (`s2_b_b2_*`). The
  single-model section below separates features from hyperparameters.
- Cost: mean wall per unit `A` 23 s, `B` 40 s, `B2` 21 s, `C` 83 s, `E` 346 s, `D0` 559 s, `D` 611 s;
  `D` and `D0` sit at the 600 s budget on most sets and overshoot it by up to about 110 s (`s2_wall_*`).

## Single-model diagnostics: why `_r13` is weak

`A` and `B` carry the `_r13` hyperparameters (a member of AutoGluon's 2025 portfolio, which it fits bagged:
`extra_trees=True`,
learning rate 0.019, 64 leaves, `lambda_l1` 0.91, `lambda_l2` 1.90), so `B - A` is the feature effect on top of that
configuration (2 (1/2), 3 (2/3) and 4 (2/2) of 4, `s2_b_a_*`) and `D - A` the ensemble's gain over that baseline (4, 4 and 4
of 4 by sign, `s2_d_a_*`; cmc +0.7%). Arms: `A_def` (GBM, AutoGluon defaults, no bagging), `B_def` (`_r13` feature group, default
hyperparameters), `A_et0` and `B_et0` (`A` and `B` with `extra_trees=False`), and four arms that return one
`_r13` group to the default while keeping `A_et0`: sampling (`feature_fraction`, `bagging_*`), capacity (learning
rate, leaves, `min_data_in_leaf`), regularization (`lambda_l1`, `lambda_l2`) and categorical (`cat_*`,
`max_cat_to_onehot`, `min_data_per_group`). Per-dataset numbers: `s2_single_*`, `s2_hp_*`, `s2_mean_loss_*`,
`s2_rounds_*`, images `exp02_single_model*` and `exp02_hp_groups_table`.

- `_r13` is not uniformly weak. Under the corrected test, on the eval metric, `A` against `A_def` is clearly worse on 2 datasets
  (pol, elevators, both at AutoGluon's 10,000-round cap, below) and clearly better on 2 (Moneyball, mfeat-fourier; credit-g just
  outside at p 0.052, though on AUC it is clearly better, p 0.018). By the fold bootstrap it is clearly worse on 5 datasets: pol (-64.8%), sick (-68.0%),
  elevators (-68.2%), kr-vs-kp (-61.8%) and bank-marketing (-0.8%, CI upper bound -0.02%: at the edge, other bootstrap seeds put it on zero, so 4 or 5); clearly better on 3: credit-g (+4.9%),
  mfeat-fourier (+10.1%) and Moneyball (+5.8%); the CI includes zero on the other 4 (pendigits +18.0%, socmob
  -33.2%).
- `extra_trees=False` explains pol and sick. `A_et0` over `A`: pol RMSE 7.06 to 4.59 (`A_def` 4.30), sick log loss
  0.0548 to 0.0351 (`A_def` 0.0352). It does not explain elevators (0.0034 against 0.0021) or kr-vs-kp (0.0350
  against 0.0248).
- On elevators and kr-vs-kp returning the regularization group to default closes the gap. With `lambda_l1` and `lambda_l2` at default, `A_et0`
  reaches 0.00214 and 0.0242 (`A_def` 0.00212 and 0.0248); against `A_def` the paired difference is -0.9%
  (CI [-3.1%, +0.6%]) and -0.3% (CI [-9.8%, +7.1%]), so no difference is detectable with 5 folds. The other groups
  do not close the gap: sampling +1.9% and +2.5%, capacity +0.3% and +6.6% over `A_et0` (elevators, kr-vs-kp), and
  the categorical group changes nothing (identical predictions). That fits how LightGBM treats categoricals: a feature with at most
  `max_cat_to_onehot` levels (4 by default, 18 in `_r13`) gets one-vs-rest splits, and kr-vs-kp has at most 3 levels per
  column while elevators has no categorical column, so the `cat_*` values never apply there.
- A confound: the four datasets where `A` loses by more than 60% are the ones where it trains to AutoGluon's
  10,000-round cap (median rounds 9,997 on elevators, 9,967 on kr-vs-kp, 10,000 on pol, 9,966 on sick); on the
  other datasets it stops at 639 to 6,845 rounds, except pendigits (9,976 rounds, `A` better). `A_et0` on sick stops at 2,613 rounds,
  where the gap closes; `A_et0_noreg` stops at 2,397 and 902 rounds; `A_def` stops at 1,082 (elevators), 154
  (kr-vs-kp), 4,261 (pol) and 122 (sick). So the cases the groups fix are models still improving at the cap. The cap
  is not specific to `A`: `A_et0` (elevators 9,990, kr-vs-kp 9,967, pol 10,000), `B` (9,995, 9,967) and `B2` (10,000,
  9,998, pol 9,999) reach it too, while `B` stops at 4,322 rounds on pol and `B_et0` at 1,826 (`s2_rounds_*`). This
  is a pattern in the records; whether the regularization values or the cap drive the loss was not tested.
- socmob is unresolved: the categorical group moves the mean from 19.8 to 17.0 (`A_def` 18.0), but the fold CI of
  the improvement is [-1.2%, +29.9%] and the sd of the fold RMSE is 4.9. Its categorical columns have up to 17 levels,
  one-hot under `_r13` (at most 18) and not by default (4), which is consistent with that group mattering here; this was
  not isolated. pol after `extra_trees=False` still
  trails `A_def` (4.59 against 4.30).
- The feature-group effect depends on the hyperparameters under it. On pol the `_r13` features improve RMSE by
  42.1% on the full `_r13` set, by 12.0% with `extra_trees=False`, and worsen it by 9.3% with default
  hyperparameters (`s2_single_features_pol_*`). With default hyperparameters (`B_def` over `A_def`) the features
  are better on 1 (0/0), 2 (1/2) and 2 (1/2) of 4 datasets. `B - A` is therefore not a measure of the feature group alone: the
  same features give +42.1%, +12.0% and -9.3% on pol under three hyperparameter settings. On pol `B` over `A` compares a model that
  stops at 4,322 rounds with one at the 10,000 cap, and `B_et0` over `A_et0` 1,826 with 10,000, so those two gains
  mix the features with the cap; `B` over `B2` on pol (4,322 against 9,999) likewise. On elevators and kr-vs-kp both
  arms of `B` over `B2` sit at the cap.

Scope of the hyperparameter-group arms: they ran on elevators, kr-vs-kp and socmob, three of the datasets where
`A_et0` still trailed `A_def` (pol and okcupid-stem also trail and were not run); each group is removed on its
own, so interactions between groups are untested, and `extra_trees` belongs to no group.

## Run-to-run noise

The fold CI covers the variation between folds, not between repeated runs of a time-limited ensemble. `make exp02-noise`
runs the 20 units of each of `D` and `E` on pol and credit-g twice more (unit key `rep` = 1, 2: own hashes and records,
excluded from every main table; `exp06` adds `ag_best`, `lama`, `h2o` the same way, `make exp06-noise`), and
`afe.analysis.noise` (in `make aggregate`) writes `results/tidy/noise_runs.csv`, `noise_arms.csv` (spread of the mean loss
between runs) and `noise_contrasts.csv` (per contrast and dataset the effect in each run, the spread in percentage points
and the fold CI of the original run beside it). Where the reference was not repeated (`A_def`, `A`, `D0`) every run uses
the original reference. The measurement is meant for a quiet machine: another job on the cores adds noise of its own;
short commands (tests, table builds, seconds of one core) did run during it.

Results (`noise_contrasts.csv`, `exp02_noise_table`; pol and credit-g only, two repeats each, all 40 units ok): the effect
of `D` over `A_def`, `D` over `A`, `D` over `D0` and `E` over `D0` moves by at most 0.4 percentage points between the three
runs (`s2_noise_*`), far inside the fold CIs (0.7 to 5.1 points wide; zero for `D` over `D0` on credit-g, where the two arms are the same model), and every run lies inside the CI of run 0. On
credit-g the three runs of `D` and `E` are identical to six digits (the same fold losses); on pol the mean loss of `D`
differs by 0.4% between runs and that of `E` by 0.05%. So for these two datasets the fold CI is not understating the
run-to-run variation of AutoGluon. Two datasets cannot say the same for the rest; the author decided (2026-11-19) that
"clearly better" is allowed for `C`, `D`, `D0`, `E` with that caveat stated, the sign count staying the headline. Where the two
arms are the same model (`D` over `D0` on the four binary datasets, see above) the CI says nothing about stacking.

Caveats: 4 datasets per task type make the medians descriptive; the CIs are over folds of one dataset and say
nothing about other datasets. `D` and `D0` turn dynamic stacking off so that both spend the full budget;
AutoGluon's default would stop earlier. Timing is one machine with all cores and no other job (the run was paused
for other jobs; each paused unit was recomputed from scratch). The bootstrap CIs come from one random
stream over `CONTRASTS`, so a CI depends on the contrast's position: add new contrasts at the end.

## Data paths and the categorical fixes of 2026-11-19

The fixes (LightGBM takes ordered pandas categoricals; `ag_default` keeps category levels as strings) do not reach this
experiment. `worker.py` and `worker_single.py` read the raw frame with `afe.data.loaders.load`, take the rows from
`afe.data.splits` and fit AutoGluon's `TabularPredictor` on the raw columns, so the GBMs inside it see AutoGluon's own feature
generation and category handling; the only generator code used is `prep_config` of `afe.generators.ag_tabprep` (the `_r13`
group, passed to AutoGluon as `ag.prep_params`). Nothing goes through `BaseView`, the `ag_default` arm or the downstream fits of
`afe.models.downstream`; the only import from that module is `metrics`, plain scoring that did not change. The unit hashes
(`CODE` in `run.py`: the worker files, `ag_tabprep.py`, `loaders.py`, `splits.py`) exclude the edited files, and no record of
this experiment was rerun or rekeyed (`tests/test_records.py`). Nothing in the exp02 analysis reads exp04 results.
