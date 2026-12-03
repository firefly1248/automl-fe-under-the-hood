# Progress

## 2026-12-03: map column for the plain `GBM` Prep config

- `transform_map_automl.png` gains a third AutoGluon column, `ag_extreme`: the plain `GBM` Prep config of
  `extreme_quality` and `noncommercial`, nine cells read from AutoGluon 1.6.3 source, not run. It notes that on up to
  2000 training rows the preset's model cap lets it fit only if enough foundation models before it fail, as they do
  when the `tabarena` extra is missing. Re-approved by unanimous three-model check (reviews 19 to 21):
  `s2_map_cells` 81 -> 90 (text "10 tool columns"), `s2_map_confirmed_source` 22 -> 31, `s2_fig_transform_map_automl`
  (new data hash, text names the column).

## 2026-12-03: second route to the TabPrep generators

- `inventory.py` now records `ag.model_specific_feature_generator_kwargs` (`exp01_presets.csv`: `has_fg_kwargs`;
  `exp01_portfolio.csv`: `prefix`, `has_fg_kwargs`, `fg_chain`); the other exp01 outputs are unchanged. 4 claims added
  (1,009 in the register), approved by unanimous three-model check (review 18): `s2_fg_kwargs_configs` (2 plain `GBM` Prep configs), `s2_fg_kwargs_groupby_configs` (2, with
  GroupBy), `s2_tabprep_route_presets` (12 preset names by either route), `s2_tabprep_route_default_presets` (6 without
  `_v150`). They refine the approved `s2_gbm_prep_presets` and `s2_gbm_prep_default_presets`, which stay as they are.
  The exp01 README, IMPLEMENTATION_PLAN.md section 1.2 and the alt text of `transform_map_automl.png` (group-by cell
  holds for `GBM_PREP` only) say so; the map image is unchanged.

## 2026-12-03: why `_r13`

- The reason for `_r13` as the `GBM_PREP` configuration used was not recorded; reconstructed in the exp01 README from
  a new inventory table, `exp01_portfolio.csv` (every portfolio config with its priority). 7 claims added (1,005 in the
  register), approved by unanimous three-model check (reviews 16 and 17): `s2_r13_shared_prep_configs` (7 of 14 share its prep chain), `s2_portfolio_cpu_n_configs` (50),
  `s2_r13_priority_cpu` (-2), `s2_portfolio_cpu_above_r13` (1, CatBoost `_c1`), `s2_gbm_prep_above_r13_cpu` (0),
  `s2_r13_priority_gpu` (-14), `s2_gbm_prep_above_r13_gpu` (0).
- Open then, resolved in the entry above: AutoGluon 1.6.3 `extreme_quality` and `noncommercial` reach a TabPrep-style chain through a plain `GBM` config
  (`ag.model_specific_feature_generator_kwargs`), which the inventory missed. The approved text of
  `s2_gbm_prep_presets` ("the only model that reaches the TabPrep generators") is wrong as written; that of
  `s2_gbm_prep_default_presets` is true but incomplete (values unchanged). IMPLEMENTATION_PLAN.md section 1.2 (heading
  "only behind `GBM_PREP`", "used only by model key `GBM_PREP`") said the same. The exp01 README bullet then said
  "through `ag.prep_params`".

## 2026-12-03: v1.2 round after the external review

- Added 475 claims (998 in the register), all approved by unanimous three-model check (reviews 12 to 15); the 523 earlier claims
  are unchanged. Groups: `*_nb_*` (Nadeau-Bengio
  counts beside the bootstrap ones, plus AUC for binary in exp02 and exp06), `s4_cap_*` and `s4_cap10_*` (round cap, exp10),
  `s4_nb_sim_*`, `s4_holm72_*`, `s4_range_*`, `s4_tabprep_probe_*`, `s2_b_adef_*`, `s2_abag_adef_*`, `s2_d0_abag_*`,
  `s6_lama_diag_rel_of_means_*`, `s5_planted_runs_*`.
- Round cap: exp10 refits fps_benchmark and auction_verification with LightGBM 50,000 and CatBoost 30,000 rounds, then fps at
  doubled and at 0.3 / 0.5 learning rates (`experiments/exp10_round_cap/README.md`). No auction effect changes sign (LightGBM TabPrep
  moves most, -204% to -221%, because `base` improves); on fps LightGBM `skrub_tv` goes from -20.6% to +9.4% (p 0.12, still
  capped) and `base_codes` from -60% to -25%; TabPrep with LightGBM stays 2.6 to 5.3 times worse. The sensitivity rerun of the other capped
  datasets (about 59 fit-hours or more) was not run.
- "Clearly" now means the Nadeau-Bengio corrected t-test (`article/README.md`); with 5 folds the bootstrap had a 16 to 33% false-
  positive rate in simulation. exp07 uses J = 10 (its 10 splits), not 5.
- New exp02 arm `A_bag` (default LightGBM bagged as in best_quality, no stacking), 60 units ok; README notes on binary stacking and
  the dataset selection rule.
- Facts: LAMA 0.4.2 roles after `fit_predict` (exp03), H2O reproducibility quote (exp06), socmob 12.7% on the means against the
  12.0% fold mean (exp06), planted runs per pattern (exp05).

## 2026-11-20: v1.1 round, seven gaps of the article frame closed

- Added 25 claims, 523 in the register, all approved by unanimous three-model check (reviews 8 to 11): `s4_holm_cells`, `_positive_cells`
  (0) and `_negative_cells` (1) over the 72 primary-effect cells; six facts of the AutoGluon default generator on the `hard_columns` frame
  (`s2_ag_default_*`, five runs); `s2_gbm_prep_presets` (6 names) and `s2_gbm_prep_default_presets` (0); `s2_types_max_levels_amazon_employee_access`
  (7,518, RESOURCE); `s4_lgbm_ordered_cat_columns` (301) and `_datasets` (28); eleven `s5_transductive_*`. New claims stat `sum` in `claims.py`.
- Article images use one label mapping, `ARM_LABEL` in `afe.analysis.figures`; alt texts follow; five table claims got new hashes and were
  re-approved. The exp04 README now links the LightGBM source lines (v4.7.0) that skip ordered categoricals.
- Did not confirm, then fixed: the first transductive OpenFE comparison. In 26 of 50 units the `Combine` columns lost their category type
  in the parquet cache (kick on LightGBM read +0.0215 AUC); `afe.generators.openfe_transductive` now renames the levels to strings and all 50
  units were rerun (145 records). The rerun has only small differences (kick -0.0032, most of it from the level -1.0 that OpenFE's transform
  gives a missing Combine pair, -0.0005 without it; `kick_missing_level.py`). The `n_clear_*` counts are descriptive (5 folds).
- Noted, not changed: 301 ordered category columns against 303 non-numeric ones in `datasets.csv` (two all-missing object columns);
  `s2_types_ordered_datasets` still says "every categorical column"; the ctr and types tables are wider than 2,000 px.

## 2026-11-19 (late night): probe claims approved, final README

- Five claims `s4_numcast_onehot255_*` added for the fps_benchmark one-hot probe (effect over `base` with CI, and the per-split RMSE
  range of the one-hot fits and of `base`). Their source is `results/tidy/exp09_onehot_probe_effects.csv`, written by `afe.analysis.exp09`
  from the by-hand probe csv; the `base_codes` effect stays the registered `s4_numcast_base_codes_catboost_fps_benchmark`. Two rounds of
  opus, sonnet and fable: round 1 corrected the effect wording (reduction of the mean RMSE, not the mean of per-split reductions), added
  the split-independence caveat and the FPS unit, and fixed the README column count (six string columns with more than two levels, five
  columns cast by `base_numcast`); round 2 was unanimous OK. All five are approved; the register has 498 claims.
- Root `README.md` rewritten as the final version.

## 2026-11-19 (night): claims register closed by three-model consensus

- On the author's instruction ("close claims.yaml by the consensus of three strong models"), all 493 claims have `approved_value` (figures:
  `approved_data_hash`) set equal to the recomputed value, `approved_git_sha` `5960498-dirty` (the reviewed working tree on top of that
  commit). A claim was approved only when opus, sonnet and fable (Opus 5.5, Sonnet 5.5, Fable) all judged OK on its current text, value,
  CI and figure data hash; `make claims` now exits 1 if any value moves.
- Rounds: (1) all 463 claims, three reviewers, 402 unanimous OK, 61 with at least one PROBLEM, 27 findings; (2) 92 edited, new or
  objected claims, fresh reviewers, 78 unanimous OK, 14 findings, 7 not fully fixed; (3) 45 claims, 43, 42 and 44 OK per reviewer; the one
  real error, a range quoted for the wrong arm, was flagged by all three; (4) 19 claims, 19 of 19 OK from all three; two figure claims whose alt text was
  edited afterwards judged OK by all three. Every reviewer recomputed all claim values from claims.yaml: 0 mismatches; 26 figure
  hashes current. The reviewers' files (`review2_*` to `review5_*`) stay untracked.
- What changed on the way (all findings accepted unless noted): stale `ci` on a p-value claim and `claims.py` now clears `ci`/`coverage`
  it does not set; `n_equal` (ties within 1e-9) in the cat subgroup summary, table and claims; per-task and per-dataset exp05 TE
  claims (flags concentrate in credit-g, cmc, house_prices_nominal, mfeat-fourier); planted reach per downstream model with its
  threshold; caveats for seed-fragile "clearly" counts, for D0/A/A_def not repeated in the noise runs and for h2o clear counts; corrected
  LightAutoML wording (`top_intersections` counts columns; `drop_score_co` is strict); A_def holdout (72% and 64% of the data);
  autofeat/mljar not_applicable units; alt texts, READMEs and docstrings. Not applied (author-level choices, stated as limits): exact
  enumeration instead of the percentile bootstrap over 5 folds, dependence between splits, openfe coverage rule.
- Known note, not changed: the `numcast_table` alt text lists skrub_tv +20.7% on Brazilian_houses (CatBoost) with the gains although
  its interval includes zero; the table shades only clear cells.

## 2026-11-19 (evening): fps_benchmark one-hot probe, exp02 and exp06 scope of the categorical fixes

- Probe `experiments/exp09_numcast/probe_onehot.py` (by hand, `results/tidy/exp09_onehot_probe.csv`): CatBoost with
  `one_hot_max_size=255` on `base` over the same 10 fps_benchmark splits gives +68.8% RMSE (CI [65.8, 71.4]) against `base_codes`
  +60.2% (CI [52.3, 65.7]); control fit equals the exp04 record. The gap between `base_codes` and `base_numcast` is CatBoost's
  target statistics on the six string columns with more than two levels. Added to `claims.yaml` (`s4_numcast_onehot255_*`, five claims,
  read from `results/tidy/exp09_onehot_probe_effects.csv`, written by `afe.analysis.exp09`); numbers also in the exp09 README.
- exp02 and exp06 READMEs now state their data paths (raw frame to the tool, only `metrics` from `downstream.py`, hashes exclude the
  edited files, no rerun or rekey). One dependency found: the exp06 LAMA diagnostic table reads the exp04 base GBM cells, so its
  LightGBM reference on socmob changed (18.29 to 16.88); the exp06 README text was updated, the claims recompute from the table.

## 2026-11-19 (later): categorical handling fixed, `base_codes`, reruns

Author decision after the round below: fix both protocol artifacts (B and C) and run the extra arm.

- C: `afe.models.downstream._lgbm` makes ordered pandas categoricals unordered before the fit, so LightGBM's
  `categorical_feature="auto"` takes them (all 301 category-dtype columns of the 28 datasets are ordered; they were integer codes
  before). Done in the downstream, not in `BaseView`, so no generator hash changed. Test `test_lgbm_ordered_categorical_is_used_as_categorical`.
- B: `ag_default` renames the levels of its category columns to strings, so they survive the parquet cache as categories instead of
  becoming `int64`; contract test 1 now rejects numeric levels in any arm output (it fails on the old `ag_default`).
- Extra arm `base_codes` (`base` with every categorical as integer codes) in exp09, on the same five datasets (200 fit units).
- Hashes: changing `downstream.py` changes the fit code hash of every fit unit. Rerun: all LightGBM units (5000 exp04, exp05, exp09,
  timing), the `ag_default` generator (500) and CatBoost units. The CatBoost records of the other arms were moved to the new hash with
  `experiments/exp04_open_benchmark/rekey.py` (`rekeyed_from` in the record; 5,011 exp04/exp05/exp09/timing, 670 exp07); 36 of
  them (nine arms, repeat 0), recomputed, matched exactly on test metrics, inner loss and best iteration, and every CatBoost effect
  of an arm other than `ag_default` in `exp04_effects.csv` is identical to the first run (0 of 1568 differ). Stale records pruned
  (12,550 files), archives repacked, `tests/test_records.py` passes. Chain `logs/rerun_catfix.sh`: exp09, exp04 full_r0 and full_r1
  (2,864 units each), exp05 (1,029), timing pass with `--jobs 1` (79), 06:42 to 15:05 UTC, no failures.
- Effects: `ag_default` on CatBoost was +59.7 / +49.4 / +39.6% RMSE on fps_benchmark / auction_verification / Brazilian_houses and is
  +1.0 / 0.0 / +3.4 with categoricals kept; `skrub_tv` (numbers) keeps +68.8 / +51.2 / +20.7; `base_codes` gives +60.2 / +49.4 / +35.1.
  So the large CatBoost effect is its categorical handling against plain numbers, not generated features. LightGBM goes the other
  way on fps_benchmark and socmob (`base_codes` -59.7, -14.0). Details and the five-dataset tables: `experiments/exp09_numcast/README.md`.
- Subgroup counts (better by sign / clearly better / clearly worse): `ag_default` LightGBM 1/1/1 of 28, CatBoost 15/3/2 of 27;
  `skrub_tv` LightGBM 12/6/10, CatBoost 11/5/7. Median CIs exclude zero in 9 of 72 cells (5 before); the one Holm-significant effect is
  still `lama_adv` on regression with LightGBM, now -2.1% (was -1.1%). The exp07 CatBoost ablation is unchanged.
- Docs: exp04 and exp09 READMEs, plan section 7.3 (base view), `rekey.py` docstring. Claims: 463, 0 differ from approved (none
  approved); `s2_types_lgbm_*` removed, `s4_numcast_base_codes_*` (10) added.

## 2026-11-19: round after 737a375

- Text policy (author): "clearly better/worse" (fold CI excludes zero) allowed for AutoGluon and LAMA contrasts (exp02 C, D, D0,
  E; exp06 lama over ag_best) with the caveat that run-to-run spread (at most 0.4 points) is measured on 2 datasets; `h2o` keeps
  sign counts. READMEs of exp02, exp06 and article updated.
- skrub_tv and ag_default on the 28 primary datasets with categorical columns (`afe.analysis.cat_subgroup`, `exp04_cat_*.csv`,
  `cat_subgroup_table`, claims `s4_cat_*`): better by sign / clearly better / clearly worse, ag_default LightGBM 9/2/2 of 28, CatBoost
  10/5/8 of 27; skrub_tv LightGBM 13/8/5 of 28, CatBoost 11/5/7 of 27. The `s4_skrub_tv_*` medians (per task type, over all datasets of the type) are `role: secondary`.
- exp09 (`experiments/exp09_numcast`): type diagnostic on fps_benchmark, auction_verification, Brazilian_houses, socmob,
  Amazon_employee_access, arm `base_numcast` (100 fit units ok), `exp09_types_table`, `numcast_table`, claims `s2_types_*`,
  `s4_numcast_*`. Findings: auction_verification +49.4% on CatBoost is the cast of its two number-like columns alone;
  Brazilian_houses partly (+15.4 of +39.6); fps_benchmark not (+2.3 of +59.7); Amazon_employee_access loses 5.3 AUC points either way.
- Two things found on the way (both fixed in the entry above; the counts of this entry are the values before the fixes): (1) every category-dtype column of the 28 datasets is an
  ordered pandas category, which LightGBM's `categorical_feature="auto"` skips, so downstream LightGBM saw integer codes in exp04
  and exp07, for every arm that keeps categoricals; (2) the `ag_default` output (a category with integer categories) comes back
  from the parquet cache as `int64`, so neither model sees a categorical column under that arm.
- exp07 `ctr_ablation_table`: units labelled per task type (AUC points for binary, % log loss, % RMSE), effects now in the primary
  metric (binary was log loss), median dropped (mixed units), fps_benchmark moved to a note under the table (counted in the summary
  rows). Counts now: base 4 better / 1 clearly better / 7 clearly worse of 17; paired difference 11/5/0, 12/7/1 (of 17), 12/6/1 (of 16).
- 455 claims, 0 differ from approved (none approved).


## 2026-11-18: skrub_tv and exp07 done

- `skrub_tv` (A4): env `envs/skrub` (skrub 0.11.0), arm `src/afe/generators/skrub_tv.py`, probe exp08 on `hard_columns()` and the
  typed datasets (0 of 114 columns dropped, all outputs float32), new transform-map column (every cell confirmed by run or
  source), exp04 on all 50 datasets: 990 of 990 fit units ok. Median effects are 0 in all cells but one (-0.008%; -0.026% after the reruns of 2026-11-19).
  Claims `s2_skrub_*` (9) and `s4_skrub_tv_*` (8).
- exp07 (A4): 680 units, 670 ok, 10 `no_generator` (openfe on fps_benchmark, failed in exp04). CatBoost default
  `max_ctr_complexity` is 4 (docstring; `get_all_params()` of an unset model prints 1, which training does not use; checked by
  a direct fit on credit-g). Result (`s4_ctr_*`, `ctr_ablation_table`): `base` with `ctr=1` is better on 3 of 17 datasets
  and clearly worse on 8; the arms help more with `ctr=1` on 13, 13 and 12 of 17, 17 and 16 datasets (`ag_tabprep_keepcat`,
  `lama_adv`, `openfe`), clearly so on 6, 8 and 6, clearly less on 0, 0 and 2; median shift about half a point.
- 376 claims, 0 differ from approved (none approved yet). Nothing committed since f7bcbd9; commit awaits approval.

## 2026-11-18: noise measurement done

100 of 100 repeat units ok, no failures (exp02 D and E: 40; exp06 ag_best, lama, h2o: 60; pol and credit-g, runs 1 and 2).
- AutoGluon `D`, `E` and `ag_best`, and `lama`: effects move by at most 0.4 percentage points between runs, always inside
  the fold CI of run 0; on credit-g (and `lama` on pol) the fold losses are identical across runs.
- `h2o` moves by 9.7 points (credit-g) and 5.0 points (pol) in its effect over `ag_best`, on a fold CI 25 points wide.
- Two datasets of ten, so the text keeps sign counts as the headline for C, D, D0, E and exp06; whether to say "clearly
  better" on this basis is for the author. Tables and dots still colour by the fold CI.
- Added: `exp02_noise_table`, `exp06_noise_table` (+ alt texts), 16 claims `s2_noise_*`, `s6_noise_*`, two figure claims
  (338 claims). READMEs of exp02, exp06 and article updated. Both then done, see the entry above.

## 2026-11-17 (next round): noise measurement set up, tables re-anchored, map split

Done without compute:
1. Cause of the broken cmc `D` and `D0` records (exp02 timing check of 2026-11-11): reproduced by running the worker in a
   directory outside the project without `RAY_ENABLE_UV_RUN_RUNTIME_ENV=0`. Every Ray-based bagged model (LightGBM,
   CatBoost, XGBoost, neural nets) failed at `ray.init` in Ray's uv runtime-env hook; AutoGluon logged "Exception caused
   ... to fail during training... Skipping this model", fitted random forests and extra trees only and exited 0. The
   reproduction gave the old record's fold-0 log loss to the last digit (0.9817811250686646). `E` (GBM_PREP only) failed
   outright in the same session, which is how the hook was found; unbagged arms (A, B, B2, C) never start Ray.
2. `afe.run.checks` (called by the exp02 and exp06 orchestrators, not by the hashed workers): a unit whose result lists no
   LightGBM, CatBoost, XGBoost or neural-net model (AutoGluon dict, H2O list or LAMA text) is stored as failed. It rejects
   all 10 old cmc records and none of the 950 stored ok records; `tests/test_checks.py`.
3. Noise measurement prepared: `noise` in both configs, unit key `rep` (own hashes and records, kept out of every main
   table by `exp02.records`), `run.py --noise`, `make exp02-noise` and `make exp06-noise` (D and E on pol and credit-g
   twice more; `ag_best`, `lama`, `h2o` likewise), `afe.analysis.noise` (in `make aggregate`) and two article tables.
   Until it is in, the text for `C`, `D`, `D0`, `E` and exp06 uses sign counts only.
4. exp02 article tables anchored on `A_def` (`B_def` over `A_def`, `D` over `A_def`, `D` over `D0`, `E` over `D0`, `B` over
   `B2`); `B` over `A` and `D` over `A` moved to the `_r13` single-model table.
5. The transform map is built by `src/afe/analysis/transform_map_build.py` (run by `make article`; no hand edits remain,
   the three earlier corrections are in the definitions) and drawn as two PNGs, AutoML tools and feature generators, with
   colour as the only status; the confirmation type is in the evidence CSV.
6. exp07 (CatBoost `max_ctr_complexity=1` against the default, protocol change A4 approved 2026-11-17) written, not run:
   `experiments/exp07_ctr_ablation` (config, `run.py` planning 680 fit units from the exp04 plan, `worker_ctr.py`,
   README), `afe.analysis.exp07` (effects of the arm over `base` with both settings and their paired difference, fold
   bootstrap CIs, counts), `make exp07`, test on a toy table. It needs the exp04 generator caches and runs after the noise
   measurement. (Done 2026-11-18.)
7. skrub `TableVectorizer` arm (`skrub_tv`, own env `envs/skrub`, exp04, probe table, map column, claims): done
   2026-11-18.
8. The noise measurement runs on one machine that was not completely idle: short commands (tests, table builds, seconds
   of one core) ran during it.

## 2026-11-16 to 2026-11-17: one Medium article, single-model and LAMA diagnostics, transform map

Done without compute:
1. Claim ids renamed from posts to article sections (`s2_*` to `s6_*`, figures `s<N>_fig_*`, field `section`);
   `posts/README.md` replaced by `article/README.md`; plan header notes the change. `claims.py` reads yaml sources.
2. `stats.py`: `share_win` and `share_loss` are shares of the datasets with data. exp04 figures mark arms under
   80% coverage (hollow marker and the coverage). exp04 README: NB ratio is n_test / n_fit = 0.294 (fit rows are
   68% of a dataset), not 0.68; 0.25 would be the ratio with the outer train.
3. exp03 claims `s3_*` (config, roles, step-3 feature counts); exp03 README step 3 filled in.
4. `afe.analysis.exp02.records` no longer counts a record twice when loose and packed copies coexist.
5. `afe.analysis.article` (`make article`): PNGs of at least 1400 px, tables as PNG, `preview.png` 1500 x 680,
   a hand-written `<name>.alt.txt` for each.
6. exp02 README: `A` is weaker than plain LightGBM on the same folds (pol, sick, elevators, kr-vs-kp, and
   bank-marketing at the edge of the CI); `B - A` and `B - B2` are different comparisons.

Compute (one job at a time on a quiet machine):
- exp02 single-model arms `A_def`, `B_def`, `A_et0`, `B_et0` (`worker_single.py`, own code hash; the 420 old
  records stayed valid): 240 units (60 per arm), all ok, about 2 h.
- exp06 arms `lama_num`, `lama_full`, `lama_num_full` on pol and socmob (`worker_lama_diag.py`): 30 units, all ok,
  about 3 h on a quiet machine.
- exp02 hyperparameter-group arms `A_et0_nosamp`, `A_et0_nocap`, `A_et0_noreg`, `A_et0_nocat` on elevators,
  kr-vs-kp and socmob (`worker_hp.py`, own hash; `hp_groups` in the config): 60 units, all ok. Added because `extra_trees=False` left the gap
  on elevators and kr-vs-kp.

Results (details in the exp02 and exp06 READMEs):
- `_r13` weak in a single model: `extra_trees=True` explains pol and sick; the regularization group (`lambda_l1`,
  `lambda_l2`) explains elevators and kr-vs-kp (no difference detectable against `A_def` with 5 folds); socmob is
  unresolved; pol keeps a small residual gap (4.59 against 4.30). The four datasets where `A` loses by more than 60%
  are the ones where it trains to the 10,000-round cap, so whether the values or the cap drive the loss was not
  tested. The feature-group effect on pol depends on the hyperparameters: +42.1%, +12.0%, -9.3% (RMSE improvement).
- LAMA on pol and socmob: forced numeric roles are what helps (pol 4.91 to 4.07, socmob 20.59 to 17.98); against the
  same-rows `A_def` (4.30, 18.00) that is a modest gain on pol and a tie on socmob. The full-budget variant did not use
  more budget on pol (identical predictions, 346 s of 600 s, one config), +2.6% on socmob; both together 17.13 on
  socmob. The exp04 base GBMs fit on 68% of the rows, the exp06 arms on 80%, so they are indicative only.

Fixes made while preparing the commit: `figure()` no longer overwrites the file name (`make aggregate` had written
`B-B2.*` instead of `contrasts.*`); hp-group arms moved to `hp_groups` in the config (plan is 720 units for exp02);
`n_better` is reported with `n_clear_better` and `n_clear_worse`; exp02 `A_def` added as the LAMA reference; stack
levels parsed from model names (`n_stack_levels` was 0 for D); table images about 1540 px wide with CSVs of the
rendered text; map inputs and probe tables documented as not regenerated by make; `review*` files gitignored. Not
changed: the order dependence of the bootstrap CIs (documented), the two-value status of map cells (unverified parts
stay in the `note` column), the `worker_lama_diag.py` docstring (hashed into the records, so the README corrects it).

Data defect found and repaired: the 10 cmc records of arms D and D0 (stored ok since the timing check of 2026-11-11)
held only RandomForest and ExtraTrees models (38 and 19 models, 28 s and 15 s per unit). They were replaced by reruns
with the full portfolio (145 to 157 models per D unit, about 700 s). cmc `D` over `A` went from -6.0% to +0.7%,
`D` over `D0` from -6.9% to -1.6%; the counts for multiclass `D` over `A`, `D` over `A_def` and `E` over `D0` changed
accordingly (exp02 README). Other records checked: every D, D0, C, E and `ag_best` unit has a GBM, CatBoost, XGBoost or
neural-net model. On the binary datasets D trains no level-2 models, so `D` over `D0` is a stacking comparison on
multiclass and regression only. In exp06 target encoding in H2O touches a column on 2 of 10 datasets only.

Analysis and claims: `afe.analysis.exp02` and `exp06` carry the new contrasts (`DIAG`, hyperparameter groups) and the
tables `exp02_arm_means.csv`, `exp02_arm_wall.csv`, `exp02_rounds.csv`, `exp06_arm_means.csv`, `exp06_arm_wall.csv`,
`exp06_lama_diag.csv`. claims.yaml has 321 entries: for every s2/s6 contrast and task a primary `N better` entry
(`n_better`, sign only), `*_clear_better` and `*_clear_worse` entries, a `*_median` entry with `role: secondary`,
`s2_n_datasets_*`/`s6_n_datasets_*` (the M; multiclass has 2 datasets in exp06), per-dataset entries for the
diagnostics and the README numbers, figure claims pointing at the article PNG and its CSV. `make claims`: no value
differs from approved (none approved). `make article` renders 19 PNGs (20 after the map split), each with an alt text.

Transform map (done): `results/tidy/transform_map.csv` (9 families by 8 tools, full cells with refs and status),
`transform_map_evidence.csv` (72 rows: 50 confirmed by a run, 22 by source, 0 unconfirmed), built by
`src/afe/analysis/transform_map_build.py` (run by `make article`; it resolves source lines in the installed tool envs)
and drawn as two PNGs, `transform_map_automl.png` and `transform_map_generators.png` (colour = done, partial, not done;
the confirmation type is in the evidence CSV), probes `experiments/exp03_lama_probe/probe_dates_text.py` and
`experiments/exp06_automl_end_to_end/probe_h2o.py`; 18 claims `s2_map_*`, `s2_lama_*`, `s2_h2o_*`. "Not done" cells are
confirmed by the absence of code in the cited place or by a probe, not by a positive line.

## 2026-11-16: exp06 complete (200 of 200 ok); phase 6 pieces written

1. exp06 finished: 200 units, all ok. Mean wall per unit: `ag_best` 588 s, `h2o` 611 s, `h2o_te` 609 s,
   `lama` 213 s (52 to 450 s): LightAutoML stops on its own well under the 600 s budget. The run was paused twice
   for other jobs (the in-flight unit was recomputed each time).
2. `afe.analysis.exp06` (in `make aggregate`) writes tidy/exp06.parquet, exp06_contrasts*.csv and
   figures/exp06/contrasts.*; `afe.analysis.exp02` helpers (`records`, `contrasts`, `figure`) take the experiment
   and the contrast pairs as parameters. Contrasts: `lama` and `h2o` against `ag_best`, `h2o_te` against `h2o`.
3. claims.yaml: 24 new entries (`s2_*`, `s6_*` medians of the contrast summaries, figures `s2_fig_contrasts`,
   `s6_fig_contrasts`); `make claims` recomputes all 48, none approved yet (the `approved_*` fields are Ilia's).
4. READMEs written for exp02 and exp06; `posts/README.md` lists the claim ids per post.
5. Fresh-clone check (local clone of HEAD with the working-tree changes overlaid; `make env`, the documented torch
   libomp symlink, `make data`, `make unpack`, `make exp01`, `make exp04-smoke`): every step ran; the smoke ran its 24
   generator units, all ok. Differences against the committed tables are not results: `exp01_tabprep.csv` differs only
   in `fit_transform_s`; `exp01_types.csv` only in the order of the column lists (exp01 runs without
   `PYTHONHASHSEED=0`) and in the random `__nlp__` column names of 4 rows; `datasets.csv` only in `did`/`version`
   written as floats now that the planted frames are in the registry, and `datasets.md` was stale (case studies 2,
   now 14). `results/datasets.csv` and `datasets.md` were replaced by the regenerated versions. `make test`: all six
   stages pass. `make pack` wrote exp02 and exp06 `fit.jsonl.gz`; the records test passes on them.
6. Nothing is committed. The commit set is shown to Ilia for approval; `review*_plan_*.md` stay out of it.

## 2026-11-11: A4 for exp02 (decided by the agent under the autonomous-finish authorization)

Ilia chose "decide yourself and launch" for A4; this entry records what was decided.

1. Datasets: the 12 of `experiments/exp02_autogluon_ablation/config.yaml`, chosen by the plan 8 rule (<= 60,000 rows;
   per task type the first 2 with a categorical of >= 10 levels and the first 2 without, by OpenML id; multiclass has
   one such dataset, okcupid-stem): kr-vs-kp, credit-g, sick, bank-marketing (binary); mfeat-fourier, cmc, pendigits,
   okcupid-stem (multiclass); pol, elevators, socmob, Moneyball (regression).
2. Settings as in the plan: repeat 0, 5 outer folds, 7 arms (A, B, B2, C, D, D0, E), `time_limit=600`, log loss /
   RMSE as eval metric, `num_cpus=12` (physical cores - 2), memory watchdog 20 GB, unit timeout 1800 s, one unit at a
   time, no thread variables, no other job on the machine. 420 units.
3. Timing check on cmc (1,473 rows, 35 units, all ok): mean wall per unit A 9 s, B 7 s, B2 11 s, C 45 s, D 28 s,
   D0 15 s, E 50 s; D builds 38 models, E and C 12. cmc is the smallest set, so this is a floor: on the larger sets
   C, D, D0 and E are bounded by the 600 s budget (plus AutoGluon's overshoot, hard kill at 1800 s). Upper bound of
   the run: 420 units at about 11 minutes.
4. Fault found by the check: arm E failed on all 5 folds after 5 s (`No models were trained successfully`). Ray's
   uv runtime-env hook refuses a worker cwd outside the project (the unit runs in a temp dir). Fix in both
   orchestrators: `RAY_ENABLE_UV_RUN_RUNTIME_ENV=0` in the unit's environment (orchestration, not hashed; it changes how
   Ray workers start, not what is fitted). The 5 failed E records were rerun with `--retry-failed`. exp06 `ag_best`
   would have failed the same way.
5. First reading (cmc only, not for the article; superseded, see 2026-11-17: the cmc D and D0 records of this check
   were broken and rerun): D - D0 = -0.069 relative log loss,
   E - D0 = +0.013, B - A = +0.007, B - B2 = +0.021.
6. Launch: `make exp02` (385 units left), detached.
7. Paused at 163 of 420 units (cmc, kr-vs-kp, credit-g, sick done; bank-marketing in progress at arm D fold 4) at Ilia's
   request, to free the machine for another job (another session's feature-selection runs). Stopped by terminating the
   orchestrator and its workers right after a unit finished; no unit record was corrupted. One record caused by the kill
   (bank-marketing D fold 3, `killed by SIGKILL`) was deleted, so it reruns. Resume: `make exp02`, which skips finished
   units. `time_limit` is wall-clock, so units must never be frozen with SIGSTOP; each unit ran alone before the pause.

## 2026-11-11: exp03 step 3 (LAMA fit probe), OpenMP deadlock on macOS

`make exp03-step3`: default `TabularAutoML` (timeout 600, cpu_limit 12) on adult, diamonds, Amazon_employee_access.

1. OOF blend (`exp03_fit_oof.csv`): adult AUC 0.9317 / log loss 0.2696; diamonds RMSE 541.89 / R2 0.9815;
   Amazon AUC 0.8860 / log loss 0.1514. Reruns reproduce these to 4 digits.
2. Per model (`exp03_fit_models.csv`): the GBMs get the `LGBAdvancedPipeline` columns (`oof__inter__(a__b)` target-encoded
   interactions, `freq__`, `ord__`); `linear_l2` gets `le__` and scaled columns. LAMA keeps the features on the
   algo (`algo.features`), not on the pipeline.
3. Selector (`selector` in `fit_probe.json`): kept every input column on all three datasets (nothing dropped at
   cutoff 0), for each pipeline that has one (adult: linear and GBM; diamonds, Amazon: the GBM pipeline).
4. Environment fault, found while running this: in the lama env torch ships its own `libomp.dylib` and LightGBM
   loads the Homebrew one. Two OpenMP runtimes in one process deadlocked (twice, hours of idle CPU) and then
   segfaulted in `__kmp_suspend_64` (crash report, 12 threads; one thread of one runtime in code of the other).
   Fix: in `envs/lama/.venv/.../torch/lib` replace `libomp.dylib` with a symlink to
   `/opt/homebrew/opt/libomp/lib/libomp.dylib` (noted in `envs/lama/pyproject.toml`). It is a local, untracked step
   after `uv sync`; any rebuild of the lama env needs it again (exp03 step 3 and exp06 `lama` arm).

## 2026-11-09: exp04 `full_r1`

Repeat 1, same grid and caps as `full_r0`. Generator units match `full_r0` status for status: 1,869 ok, 75
timeout, 35 not_applicable, 16 failed, 5 oom, on the same arms and datasets. Fit units: 4,173 ok, 30 timeout
(all CatBoost on `ag_tabprep`, `ag_tabprep_keepcat` and `openfe`, the `full_r0` datasets plus satimage).
The laptop hibernated for 5 h mid-run and the run resumed on wake. The limits use `time.monotonic`, which
stops during sleep: the 3 `autofeat` units that spanned it (OnlineNewsPopularity) timed out at 3,600 s of
run time, about 6 h of wall time, as all 5 folds did in `full_r0`.

Generator coverage per arm over both repeats: 100% for 5 arms, `openfe` 94%, `mljar_golden` 92%, `autofeat`
62%; every gap is explained (`experiments/exp04_open_benchmark/README.md`: tool failures, numeric-column
requirements; `autofeat` timeouts at the 3,600 s cap). CatBoost on connect-4 stays excluded by config.

Records of `full_r1` carry git_sha 7b510ee and 6be24fe, commits later squashed into 1b50cfb with the same
code; `tests/test_records.py` checks each record's `code_hash` against the committed code.

Next: A4 for exp02 (dataset list, settings, measured time of one dataset); exp04 and exp05 aggregates and
figures while exp02 runs.

## 2026-11-06: record hygiene before `full_r1`

- Home path: `limits` stripped the home path after cutting the error log, so a cut kept a piece of it in 13
  `openfe` records (sick 5, fps_benchmark 5, yeast 3). It now strips before the cut, and `strip_home` also
  removes the pieces a cut leaves at either end; every record rewritten.
- `make test` scans every tracked file, including the records inside `*.jsonl.gz`, for home and temp paths
  (whole or cut), the user name and the host name (`tests/test_privacy.py`).
- Records carry git_sha "...-dirty". `tests/test_records.py`: each record's `code_hash` equals the hash of the
  committed code; 0 of 8,809 records differ, in every arm.
- `openfe` failures on sick, yeast and fps_benchmark reproduce with a direct `OpenFE().fit` without the
  wrapper: tool failures, causes in `experiments/exp04_open_benchmark/README.md`; no rerun.
- README states that the numbers are not final.

## 2026-11-06: exp04 `full_r0`

Repeat 0, 50 datasets x 5 folds x 8 generator arms, 3 jobs. Generator units: 1,869 ok, 75 timeout (all
`autofeat`, 15 datasets), 35 not_applicable (`autofeat` on Amazon_employee_access, connect-4, kr-vs-kp;
`mljar_golden` on the same three and socmob), 16 failed (`openfe` inside the library on sick, yeast and
fps_benchmark, every fold; `autofeat` on one yeast fold), 5 oom (`autofeat`, numerai28.6). Fit units: 4,166
ok, 37 timeout (all CatBoost: `ag_tabprep` and `ag_tabprep_keepcat` on GesturePhaseSegmentationProcessed,
pendigits, texture and wall-robot-navigation, `openfe` on texture), 252 without a
generator output. The timing stage is complete as well (45 ok, 1 oom, 2 not_applicable).

## 2026-11-03: code review after A3 (`/code-review`, `/simplify`)

**openfe fix** (results change: `openfe` and `openfe_transductive` rerun in every stage)
- `GroupByThenRank` on inner and test rows was (below + equal / 2) / n, on fit rows pandas' (below +
  (equal + 1) / 2) / n: each new-row rank 0.5 / n lower than the same value on fit rows (0.025 in a group of
  20), a train/test shift made by the inductive evaluator. Fixed and vectorized (26x faster at 15k rows,
  2,000 groups). Test 7 had encoded the same formula; a new test (fit rows through `transform` get their
  `fit_transform` values) fails on the old code.
- Gain filter rewritten as one pass; kept features and gains equal the pilot records on
  concrete_compressive_strength, cmc and credit-g (test 7). `openfe_transductive` turns an exit() in
  OpenFE's `transform` into an exception, as the search already did.

**PYTHONHASHSEED**: every arm and both downstream models on the contract frames (synthetic, credit-g,
Moneyball), two processes with hash seeds 1 and 2: identical outputs except `autofeat` (3 of 3 frames).
`PYTHONHASHSEED=0` for every child, in the protocol hash. Records of the other arms moved to the new hashes
by unit key (1,016 gen, 2,300 fit); 10 of 10 random moved pilot units rerun from scratch under hash seed 0
matched bitwise (metrics and generator parquet, 6 arms). `autofeat` rerun in every stage.

**Watchdog**: each record keeps the watchdog's marker (`watchdog`: reason, peak tree RSS); `oom` and
`timeout` come only from it, any other SIGKILL is `failed` (before, exit code -9 or 137 counted as `oom`).
The 6 `oom` of pilot and timing are all `autofeat` on numerai28.6, killed by the watchdog at a peak of
6,195-6,952 MB (cap 6,144).

**Other**: `pack` merges into the existing archive (tests: a repeated pack adds nothing, `*.json.tmp` is
left alone); hashed files must have distinct names (asserted in `code_hash`); slow arms (`autofeat`,
`openfe`) are launched first; the report scripts share `cli.records`, outputs byte-identical except the
check 3 heading (now repeat 0) and `exp04_smoke.md` (older than the smoke records it summarized).
exp05 results and the estimate below are recomputed after the `openfe` and `autofeat` reruns (2026-11-06):
per-unit metrics moved by up to a few thousandths, no check changed its verdict; check 5 byte-identical.

**Known limitations, not fixed (each would rerun everything)**
- Seeds: `repeat_seed(0) = tool_seed(0, 0) = 1000` and `repeat_seed(1) = tool_seed(0, 1)`, so one seed draws
  the outer folds of a repeat and the inner rows (and exp05 permuted labels) of a fold. No test row leaks;
  the draws are not independent streams.
- `splits_hash` covers the whole splits file: adding a repeat changes every unit hash (handled at A3 by
  moving records by unit key).
- `code_hash` hashes file names without their directories; distinct names are now asserted.
- Records before this change took `oom` from the exit code; all 6 were watchdog kills (above).

## 2026-11-03: exp04 pilot, exp05 leakage checks, full-run estimate -> A3

**A3 decisions (Ilia), applied**
- `autofeat`: limits not raised, arm kept; failures are results (section 7.6: base fallback main, complete
  cases secondary, coverage alongside).
- connect-4: base CatBoost timed out at 1800 s on 5 of 5 pilot folds, so connect-4 x CatBoost is in the config
  `exclude` list (not run, not compared). Fit limit 3600 s for all datasets.
- The `not_applicable` bug fixed (a skipped generator wrote no `describe()`); status `not_applicable`, counted as
  base in aggregates, its own coverage row.
- `code_hash` per arm: the arm module + shared code that affects results (`generators/base.py`,
  `run/worker.py`, `data/loaders.py`, `data/splits.py`; fit units add `models/`). Before migration 25 of 25
  random pilot units rerun from scratch matched bitwise (metrics and generator parquet); records moved to the
  new hashes, stale ones removed.
- OpenFE deviations accepted; `openfe_transductive` built as a separate exp05 arm, its time not published.
- LAMA pandas 2 bug: minimal reproduction in `experiments/exp03_lama_probe/pandas2_bug.py` and its README.

**Found on the way**
- `autofeat` output depended on the per-process str/set hash seed: 3 of 3 rerun units differed (14 vs 28
  features on one concrete fold). Contract test 2 runs both fits in one process, so it missed this. Every
  child now gets `PYTHONHASHSEED` = the unit's tool seed; repeat runs are bitwise identical. `autofeat`
  records were not migrated and were rerun.
- `lama_adv` on Moneyball: digit-valued categoricals read as Numeric by LAMA's reader; the arm coerces them.

**Pilot** (10 datasets x 5 folds): 370 of 400 generator units ok. `autofeat`: timeout on albert, kick,
mfeat-fourier (15), oom on numerai28.6 (5), not applicable on connect-4 (5); `mljar_golden` not applicable on
connect-4 (5). All 805 fit units ok, including the two mfeat-fourier CatBoost fits that needed more than 1800 s.

**exp05** (`results/tidy/exp05_report.md`)
1. Permuted labels (6 datasets x 5 folds): every arm x model x task has a 95% bootstrap CI containing 0 or
   below it.
2. TE delivery: median gap fit - test about 0 for `ag_tabprep` and `lama_adv`; flags sit on the four datasets
   under 1,500 rows, where raw columns flag at a similar overall rate (per dataset: cmc 21% TE against 6% raw, credit-g 12% against 14%; `s5_*_cmc`, `s5_*_credit_g`), and none on the large ones (kick, 1,063 levels:
   max gap 0.048). Only `lama_adv` on credit-g is above the raw-column level (median gap +0.024).
3. Transductive OpenFE (repeat 0, 5 folds): the same columns as inductive in 50 of 50 units; 0 difference on
   mfeat-fourier (row-wise operators). The first run had a typing artifact and was repeated on 2026-11-20; the result is in the exp05
   README Check 3 and claims `s5_transductive_*`. One coding difference remains: OpenFE's own transform gives a missing Combine pair the
   level -1.0 where the inductive arm keeps it missing, which explains the one clear loss (kick, LightGBM; refit in
   `kick_missing_level.py`).
4. Planted signals (4 kinds x 3 seeds x 5 folds, oracle R2 0.76-0.80). The true feature is created on ratio
   and product by every arm except `ag_default` and `lama_adv`; on cat_interaction by `ag_tabprep`, `lama_adv`
   and `openfe` (2 of 3 units); on group_dev by `openfe` always and `manual_baseline` in 47%. Base CatBoost
   reaches the oracle R2 (within 1%) on ratio in 73% of folds, so reaching it is a weak signal there; on
   group_dev only `openfe` with LightGBM (73%) and `manual_baseline` (47-53%) reach it often; `openfe` with
   CatBoost reaches it in 20%, with the feature created in every unit.
5. OpenFE operators: 23 of 23 equal to the reference on fit rows (compared as category codes, where a missing pair is -1 in both; the
   transductive transform's -1.0 level against the inductive arm's missing is not seen by this check).

**Estimate** (`results/tidy/exp04_estimate.md`): per-dataset interpolation of pilot times in rows x columns;
about 20 unit-hours per fold, 3 jobs: 34 h for 5 splits, 68 h for 10 (24 h / 58 h left after the pilot).
`autofeat` is a third of it and the least certain part.

**After A3 (Ilia)**
- 5 x 2 restored (plan v3 had cut it to 1 repeat; section 7.1): `full_r0`, commit, `full_r1`, commit;
  per-dataset test back to J = 10. Splits regenerated: repeat 0 identical in 64 of 64 files. Protocol and
  splits hashes changed, unit results did not; records moved to the new hashes by unit key, statuses per
  stage unchanged; 10 of 10 random moved units rerun from scratch matched bitwise.
- `openfe_transductive` extended to the 5 folds of repeat 0, run alongside `full_r0`.
- Removed records are kept in `results/stale/` (git-ignored) until the full run ends. A cleanup script
  had first moved live record directories as well; they were moved back, and every exp05 output and the
  estimate recomputed from them match the pre-incident files byte for byte; all record hashes match.
- `experiments/exp05_leakage_checks/README.md` defines "found" and "reach" for check 4.
- Run records are committed as `results/raw/<exp>/{gen,fit}.jsonl.gz` (`make pack`, 20 MB of JSON ->
  1.5 MB); per-unit JSON is the git-ignored working store (`make unpack` restores it byte for byte).

## 2026-11-01: Phase 3 done (arm wrappers, exp04 smoke) -> A2

**What was built**
- Plan v4 run-store changes: `code_hash` in gen and fit units, `arm` and `view` in fit units, `not_applicable`
  status (`applicable()`), `--retry-status`, RAM-budgeted jobs (3 on this laptop), stdout into the error log,
  first traceback kept in error text, SIGKILL outside the watchdog = `oom`, missing `out.json` = `failed`.
- Arms: `ag_default`, `ag_tabprep` (+ fit-only `ag_tabprep_keepcat`, new columns by provenance), `lama_adv`
  (exp03 step 4), `openfe` (inductive evaluator), `autofeat`, `mljar_golden`, `manual_baseline`.
- Contract tests rewritten to plan section 6 (synthetic frame + credit-g); test 7 in `test_openfe_equivalence.py`.
- `registry.save` recomputes categorical stats per variant; `make data` rerun: only the
  `Amazon_employee_access_int` row changed (`max_cat_levels` 7518 -> 0, `hicard` -> False).
- `smoke_report.py` -> `results/tidy/exp04_smoke.md`.

**Tests**: core 35 passed; autogluon 22; mljar 10; autofeat 10; openfe 12 (incl. test 7); lama 11 of 12
(test 6 fails on credit-g, see below). `make env-check` green.

**Smoke** (credit-g, cmc, Moneyball, fold 0, 9 arms, 2 models): 78 of 78 units ok. Slowest generator: autofeat
on credit-g, 72 s; slowest fit: CatBoost on the 1,981 `ag_tabprep` columns of Moneyball, 83 s, 0.84 GB.

**Deviations and surprises**
- `openfe` env pins `scikit-learn<1.6`: OpenFE 0.0.12 calls `mean_squared_error(squared=False)`, so every
  regression unit failed in the first smoke run. The contract frames are binary only, so tests did not catch it.
- `autofeat` env pins `scikit-learn<1.8` (`force_all_finite`). The wrapper drops constant columns: autofeat
  standardizes every column and a zero std turns its selection input into NaN.
- LightAutoML 0.4.2 bug under pandas 2: `OrdinalEncoder.fit` reads the `count` column of
  `value_counts().reset_index()` instead of the values (`transformers/categorical.py:1053`), so every string
  categorical is NaN in `LGBSimpleFeatures` and selection drops them all. `lama_adv` on credit-g keeps 4
  features; test AUC 0.66 vs 0.79 for `base`. A plain `TabularAutoML` run shows the same selection. The same
  encoder feeds the reader's role scores, so `exp03_roles.csv` was computed with the bug.
- `ag_default`: unseen values of a two-valued column map to 0, not NaN (AutoGluon's bool mapping).
- `manual_baseline`: the key rule (categorical with the highest MI) picks near-unique columns, because
  discrete MI grows with the number of levels (`uid` on the synthetic frame; credit-g picks `checking_status`).

**A2 decisions (Ilia), applied after commit bfbedb1**
1. `lama` env pins `pandas<2` (1.5.3), where LAMA's own code path is correct. `lama_adv` passes 12 of 12
   contract tests; credit-g keeps 16 selected features with OOF encodings of category intersections. exp03
   rerun: the encoding subtype of 10 categorical columns changed in `exp03_roles.csv`; the numeric ->
   category changes and dropped columns did not. The bug itself is a finding for article section 3.
2. `manual_baseline` key candidates: categoricals with at most 50% unique values on fit rows.
3. Contract tests also run on Moneyball (regression).
4. The 9 Phase 2 `base` records in the old unit format were removed in bfbedb1.

## 2026-09-30: Phase 2 done (splits, run store, worker, limits, tests)

**What was built**
- `make splits`: `results/splits/<key>.parquet` for all 52 frames (one row per row and repeat: `outer_fold`,
  `inner_mask` bit per fold). Stratified per-class round-robin folds, 15% inner per class; numpy only.
- `afe.run`: `unit.py` (hashes), `store.py` (atomic JSON/parquet, skip rules), `limits.py` (tree-RSS watchdog,
  wall clock, free-RAM launch gate), `worker.py` (gen stage in the arm env, fit stage in core), `cli.py`
  (`make exp04-smoke ARGS="--jobs N --retry-failed"`).
- `afe.generators.base` (interface, `BaseView`, `finalize`, `combine`), arm registry, `base` arm;
  `afe.models.downstream` (LightGBM, CatBoost; early stop on inner; metrics of 7.4).
- `experiments/exp04_open_benchmark/config.yaml` (protocol, limits, stages; only `base` so far).
- Tests (`make test`): splits, base view, limits (ok/failed/timeout/oom), downstream (3 tasks x 2 models, missing
  class), contract tests per env, kill-and-resume (orchestrator killed mid-run; rerun skips finished units, 15 of 15
  records, no duplicates). All green.

**Smoke with `base`** (credit-g, cmc, Moneyball, fold 0): 9/9 ok; generator 0.7 s, LightGBM ~2 s, CatBoost ~7 s per unit.

**Deviations and surprises**
- `protocol_hash` hashes the `protocol:` section of the exp config, not the whole file, so editing stage lists or
  limits does not invalidate finished units. Limits are stored in every record instead.
- Free-RAM launch gate is `min_free_gb: 2` in the config: with other apps open only ~7 GB of 24 GB is free, and a
  6 GB gate stalled the smoke run for 9 minutes. The full run needs the laptop mostly free.
- LightGBM 4.7 deprecates `eval_set`; the code uses `eval_X` / `eval_y`.

**Next**: Phase 3 (arm wrappers, exp04 smoke with all arms) -> A2.

## 2026-09-29: plan v3 after a second review (all 14 findings accepted)

Plan changes (A4-level, approved by Ilia): pool extended with OpenML suites 271, 269 (AMLB), 334, 335
(tabular benchmark, categorical); filters for duplicate rows (> 5%), optdigits as image, electricity excluded
(temporal); one dataset per family in the primary aggregate; quotas 20/10/20 with >= 10-level categoricals first;
1 repeat x 5 folds; AUC raw difference instead of gap closed; descriptive per-dataset tests without Holm;
both failure rules with equal weight; timing from a separate jobs=1 pass; jobs = min(cores - 2, 10) with a
free-RAM launch gate; generator cap 3,600 s in smoke/pilot, full cap from pilot p95; CatBoost lr 0.1 / 3,000
iterations; `core_lock_hash` in the fit unit; arm `ag_tabprep_keepcat` added, `ag_tabprep_groupby` dropped,
`cheap_manual` renamed `manual_baseline`; exp05 check 1 restated, OpenFE equivalence test added; figures get
claims entries; improvement vs n new features figure; exp02 600 s caveat; untuned downstream stated as a design choice.

New registry run (`results/datasets.md`): 50 primary datasets (20 binary, 10 multiclass, 20 regression) + 2 case
studies (`Amazon_employee_access_int`, `house_sales_42092` with the date string; exp03 now uses the latter).
23 candidates rejected for > 5% duplicate rows (all NASA MDP, spambase, wine sets, PhishingWebsites, ...).
Only 17 primary datasets (34%) have a categorical column with >= 10 levels: every such candidate in the six suites
is already selected, so the 50% target is not reachable with this pool. Decision (Ilia): keep 50 datasets; claims
about categoricals use the 17-dataset subgroup.

## 2026-09-29: Phases 0 and 1 done, A1 approved

**What ran** (locked envs, this laptop): `make env env-check data exp01 exp03`. All six envs import
(`results/ENVIRONMENT.md`). `h2o` env deferred (no Java; exp06 is optional).

**Env fixes** (lockfiles updated)
- `openfe`: added `matplotlib` (imported by openfe, not declared). OpenFE uses LightGBM callbacks, so LightGBM 4.7 is fine.
- `lama`: `numpy<2`, `pandas<3`, `scipy<1.16`. statsmodels 0.14.0 (LAMA dep) fails to import with scipy 1.16
  (`_lazywhere` removed) and with pandas 3 (`deprecate_kwarg` signature).

**Datasets** (`results/datasets.md`): 35 frames. Suites: 12 binary, 6 multiclass, 12 regression; 14 with categoricals
(no swaps needed). Typed: adult (did 1590), Amazon_employee_access (+ `_int`), diamonds, house_sales (did 42092);
bank-marketing and credit-g were already selected from CC18.

**For A1: corrections to plan section 1 and decisions**
1. 1.2 is wrong on selection: with default `selection_method="random"`, `ArithmeticFeatureGenerator` does not apply
   `corr_threshold` (only `spearman_selection` does). Row `subsample` is implemented despite the TODO comment.
2. 1.2/1.3 confirmed by `exp01_prep_configs.csv` / `exp01_presets.csv`: 14 cpu `GBM_PREP` configs
   (7 both, `_r47/_r27/_r37` Arithmetic, `_r1/_r19/_r14` CatInt+TE, `_r21` empty); gpu portfolio has 5.
3. 1.4 confirmed and extended (`exp01_types.csv`): `const` dropped as useless; `dup_num` and `uid` dropped as unused;
   int-coded `city_code` and `date_int` stay int64; `date_str` -> int64 + year/month/day/dayofweek;
   two-valued `cat_binary` and `near_const` -> int8 (`bool` special type); `text_short` -> category;
   `num_as_str` -> category (not numeric). New: `mixed` (numbers with "n/a") is typed as a datetime on every seed;
   the number of date parts kept varies by seed. `text_long` gives 503 columns at n = 5000, 12 at n = 500;
   `cat_rare` with singletons only is dropped.
4. exp01 step 4 (`exp01_tabprep.csv`): Arithmetic recovers the planted `a/b` on `hard_columns()`; the `_r13` group leaves
   no `category` columns (TE replaces them), as in 1.2.
5. 1.5 answered (`exp03_config.yaml`): all GBM algos (lgb, lgb_tuned, cb, cb_tuned) get `LGBAdvancedPipeline`;
   `linear_l2` gets `LinearFeatures`; selection mode 1 (LightGBM gain importance on `LGBSimpleFeatures`, cutoff 0);
   reader `drop_score_co` 0.0 (class default 0.01); `use_groupby` off.
6. exp03 roles (`exp03_roles.csv`): numeric -> category for `city_code`, Amazon ids, adult `age,fnlwgt,capital-gain,capital-loss`,
   bank-marketing `V1,V10,V14`, credit-g `residence_since`. LAMA keeps `dup_num` and `uid` (as ordinal category);
   `near_const` (99.9%) dropped by the constant-rate check; `text_long` becomes a category (no text role without
   a manual role).
7. Typed `adult` resolved by name to did 179 (v1), a binned version. A1 decision: pin CC18 did 1590.
8. Bike_Sharing_Demand has no date-typed column (only integer year/month/hour/weekday). A1 decision: replace it with
   `house_sales` did 42092 (date string `20141013T000000`, int-coded zipcode). LAMA reads its `date` as Datetime and
   turns `zipcode`, `yr_built`, `long` into categories.

**A1 decisions applied**: items 7 and 8; plan sections 1.2, 4.2 and 7.3 corrected. exp01 and exp03 rerun.
Remote: GitHub repo `automl-fe-under-the-hood`; commits use a repo-local author config.

**Next**: Phase 2 (splits, run store, worker, limits, contract tests, kill-and-resume test).
