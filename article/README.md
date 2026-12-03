# Article

One Medium article, ["Inside six automatic feature engineering tools: nine families of tricks tested on 50 datasets"](https://iliaekhlakov.medium.com/inside-six-automatic-feature-engineering-tools-nine-families-of-tricks-tested-on-50-datasets-a6ac9404bb22). Every number in it is a
claim id in `results/claims.yaml`; every image is a PNG of at least 1400 px in `results/figures/article/` with a
hand-written `<name>.alt.txt` next to it (`make article` writes the PNGs and the data tables they render, as the text of the cells for the table images;
the figure claims hash those tables). Section 4 carries `preview.png` (1500 x 680 px, white margins) in the text.

| section | topic | experiments | claim ids | images (`results/figures/article/`) |
|---|---|---|---|---|
| 1 | Introduction: what the tools promise, what is compared | - | - | - |
| 2 | What the tools do under the hood; AutoGluon | exp01, exp02, probes of exp03, exp05 and exp06, exp09 (types) | `s2_*` | `transform_map_automl`, `transform_map_generators`, `exp02_contrasts`, `exp02_single_model`, `exp02_contrasts_table`, `exp02_single_model_table`, `exp02_hp_groups_table`, `exp02_noise_table`, `exp09_types_table` |
| 3 | LightAutoML | exp03 | `s3_*` | - |
| 4 | Open benchmark: do the generated features help | exp04, exp07, exp09, probe exp08 | `s4_*` | `preview`, `median_effect_lgbm`, `median_effect_catboost`, `win_tie_loss_lgbm`, `win_tie_loss_catboost`, `effect_vs_gen_time`, `effect_vs_n_features`, `coverage_table`, `ctr_ablation_table`, `cat_subgroup_table`, `numcast_table` |
| 5 | Leakage checks and planted signals | exp05 | `s5_*` | `permuted_labels`, `planted_signals` |
| 6 | AutoML end to end | exp06 | `s6_*` | `exp06_contrasts`, `exp06_contrasts_table`, `exp06_lama_diag_table`, `exp06_noise_table` |

Results for the contrasts of sections 2 and 6 are given as "N better of M datasets" (the main claim) with the
per-dataset table beside it; the median over datasets is a secondary claim (`role: secondary`), because four
datasets per task type, or two for multiclass in section 6, are too few for a median to carry a conclusion.

The transformation map is built, not edited: `make article` first runs `afe.analysis.transform_map_build`, which holds
every cell (text, short label, status, evidence), resolves the cited source lines by searching the installed tool envs
(`make env` first) and writes `results/tidy/transform_map.csv` and `transform_map_evidence.csv`; a correction goes into that
script. Evidence is exp01, exp03 and exp05 outputs, the probe tables `exp03_dates_text.csv` and `exp06_h2o_probe.csv`
(run by hand, no make target) and source lines. `afe.analysis.transform_map` then draws two PNGs, `transform_map_automl`
(ag_default, ag_tabprep, ag_extreme, lama, h2o) and `transform_map_generators` (openfe, autofeat, mljar_golden, skrub_tv, manual_baseline),
each with a CSV of the rendered cells. Only the cell colour carries a status (green done, amber partial, grey not
done); whether a cell rests on a run output or on source code is the `status` column of the evidence table (two values,
plus not confirmed), which the `s2_map_*` claims count; unverified parts of a cell are in its `note` column. The `ag_extreme`
column is the plain `GBM` Prep config of `extreme_quality` and `noncommercial` (second route, `s2_fg_kwargs_configs`); all nine of its cells
are `confirmed_source`, nothing in it was run (`exp01_portfolio.csv`, cited in its note, is a config dump). It is one config of
the preset's portfolio: the preset caps the number of models fitted on up to 2000 training rows, failed models are not
counted, and this config comes after the foundation models by priority (3rd or 4th, `noncommercial` one later). So on such
data it is fitted only if enough of them fail or are skipped, as they do when their packages are missing (the `tabarena`
extra installs them, `[all]` does not). The `h2o`
column covers the default run and the run with target encoding together, and some `lama` cells come from the `lama_adv`
arm of exp05.

The main exp02 table (`exp02_contrasts_table`, `exp02_contrasts`) is anchored on `A_def`, AutoGluon's default LightGBM
(`B_def` over `A_def`, `D` over `A_def`, then `D` over `D0`, `E` over `D0`, `B` over `B2`); `B` over `A` and `D` over `A`
sit in `exp02_single_model_table` and `exp02_single_model` ("`_r13` in a single model"). For `C`, `D`, `D0`, `E` (exp02)
and `lama` over `ag_best` (exp06) the text may say "clearly better" or "clearly worse" (author's decision 2026-11-19): the noise
measurement (pol and credit-g) shows AutoGluon and LAMA repeating to within 0.4 points, a caveat to state because it covers two
datasets. For `h2o` (5 to 10 points between runs, `exp02_noise_table`, `exp06_noise_table`) the text uses sign counts only. The
tables and dots colour by the fold CI, which covers folds only.

The noise measurement behind "clearly" repeated D and E (exp02) and `ag_best`, `lama`, `h2o` (exp06) on pol and credit-g; D0
and C were not repeated (the noise runs reuse the run 0 of D0), and credit-g finishes before the time limit and repeats
identically, so the 0.4-point bound rests on pol alone. The fold CI is a percentile bootstrap over 5 folds, narrower than a
t-interval: a few "clearly" counts sit at the edge and move by one under other bootstrap seeds (the claim texts mark them), and
for H2O the claim register keeps the clear counts for the tables only.

In the contrast tables `better (sign)` counts datasets whose mean effect is above zero; `clearly better` and
`clearly worse` count datasets whose fold CI excludes zero (the v1.0 and v1.1 meaning, superseded by the section below). Dots in the contrast figures use the same colours.

## "Clearly" after the external review of 2026-12-02: Nadeau-Bengio

The fold bootstrap calls too many datasets "clearly" different, for two reasons: a percentile bootstrap over 5 or 10 values
is too narrow even when the splits are independent, and the splits are not independent, since they share training rows. From v1.2 "clearly better" or "clearly worse" means the Nadeau-Bengio corrected resampled t-test (`afe.analysis.stats.nb_test`)
rejects zero at alpha 0.05: the variance of the mean of the J per-split values (the per-split relative improvement in exp02
and exp06, the per-split difference elsewhere) is taken as (1/J + n_test/n_train) s^2 instead of s^2/J, J = 10 splits for
exp04 and exp07 (repeats 0 and 1 times 5 folds; ratio about 0.294) and J = 5 for exp02 and exp06 (repeat 0; ratio about 0.25).
exp07 has 10 splits and uses J = 10, not the 5 the review asked for. The `*_nb_table` images (`exp02_contrasts_nb_table`,
`exp06_contrasts_nb_table`, `cat_subgroup_nb_table`, `ctr_ablation_nb_table`) show both counts; claims `*_nb_*`, with the
bootstrap counts kept under their old ids (for AUC, where
the old register had no bootstrap count, under `*_binary_auc_clear_*`). AUC rows for the binary datasets of exp02 and exp06 are in the same tables.

False-positive rate under a true zero effect (`afe.analysis.nb_sim`, `results/tidy/nb_sim.csv`, 5,000 simulations each;
the per-split differences are equicorrelated normals, correlation 0 or r / (1 + r) with r = n_test / n_train, the value the
correction assumes; `s4_nb_sim_*`):

| splits | correlation | fold bootstrap CI excludes zero | Nadeau-Bengio p < 0.05 |
|---|---|---|---|
| 5 | 0 | 16.4% | 1.4% |
| 5 | 0.2 | 32.9% | 4.8% |
| 10 | 0 | 9.6% | 0.2% |
| 10 | 0.227 | 37.9% | 5.1% |

So with 5 folds the bootstrap calls 16 to 33% of null datasets "clearly" different, the corrected test about 5% or less. The 5%
at the assumed correlation holds by construction; the simulation does not test whether that correlation is the right one for
these data, nor two repeats of 5-fold CV taken as J = 10 (exp04, exp07). n_train is the fit rows in exp04 and exp07 but the
outer training rows in exp02 and exp06, where an unbagged AutoGluon model fits on less (it holds out 10 to 20% for early
stopping); with that smaller n_train a few p values just under 0.05 move above it, so the claim texts mark counted cells
with 0.04 <= p < 0.05 as "at the edge".

Arm names on the images are the readable labels of `ARM_LABEL` in `src/afe/analysis/figures.py` (one mapping for every image); the CSVs behind the images, the tidy tables and the claims keep the arm names, except that the CSV of a table image is the text of its cells and so carries the labels.
