# exp01: AutoGluon probe (article section 2)

**Question.** What does AutoGluon 1.6.3 do to raw columns by default, and which presets reach the
TabPrep generators (`GBM_PREP`)?

**Method.** `run.py`: `AutoMLPipelineFeatureGenerator` on `hard_columns()` (3 seeds, plus
`cat_rare` singletons-only and n = 500 variants); `ArithmeticFeatureGenerator` alone and the `_r13`
group (built by AutoGluon's own `get_preprocessor_tabprep`) on `hard_columns()`, `adult`, `diamonds`.
`inventory.py`: generator defaults, preset -> portfolio resolution, every `ag.prep_params` chain, every
portfolio config with its priority and its `ag.model_specific_feature_generator_kwargs` chain.

**Outputs.** `results/tidy/exp01_types.csv`, `exp01_feature_metadata.json`, `exp01_generators.csv`,
`exp01_presets.csv`, `exp01_prep_configs.csv`, `exp01_portfolio.csv`, `exp01_tabprep.csv`; AutoGluon logs in
`results/raw/exp01/`.

**How to read.** `exp01_types.csv`: one row per input column: action (`kept`, `retyped`, `expanded`,
`dropped`) and the stage that dropped it.

**Findings.**
- Default preprocessing builds no new features; it retypes and drops (`exp01_types.csv`). `const` is
  dropped as useless, `dup_num` and `uid` as unused. Int-coded `city_code` and `date_int` stay int64;
  `date_str` becomes int64 plus year/month/day/dayofweek. Two-valued columns become int8 (`bool` special
  type); `text_short` and `num_as_str` become category. `mixed` (numbers with "n/a") is typed as a
  datetime on every seed. `text_long` gives n-gram columns only at the larger n; `cat_rare` with
  singletons only is dropped.
- Only `GBM_PREP` reaches the TabPrep generators through `ag.prep_params`: 14 cpu configs (7 both branches,
  3 Arithmetic only, 3 CatInteraction + TE only, `_r21` empty), reached only by the `*_v150` presets
  (`exp01_prep_configs.csv`, `exp01_presets.csv`).
- A second route bypasses `GBM_PREP`: `ag.model_specific_feature_generator_kwargs`, a generator chain that the base
  model class (`AbstractModel.preprocess`) fits before training. Two configs carry it, one plain `GBM` config
  (`name_prefix` Prep) in each of `commercial_2026_08_05` (`extreme_quality`) and `noncommercial_2026_08_05`
  (`noncommercial`). Both run GroupBy, RandomSubsetFeatureCompression, Arithmetic, and CategoricalInteraction feeding
  OOF target encoding as parallel branches, then a Spearman selector on their joined output (`exp01_portfolio.csv`;
  `s2_fg_kwargs_configs`, `s2_fg_kwargs_groupby_configs`). Counting both
  routes, 12 preset names reach the TabPrep generators, 6 of them without the `_v150` suffix (`exp01_presets.csv`;
  `s2_tabprep_route_presets`, `s2_tabprep_route_default_presets`). This project did not study that chain; GroupBy,
  unused by every `GBM_PREP` config, is in the chain there.
- Why `_r13` is the `GBM_PREP` configuration used. The plan calls it "the typical config" (IMPLEMENTATION_PLAN.md,
  section 1.2) without giving a reason; what follows is a reconstruction, not the original rationale. Its feature chain
  is the most common one: 7 of the 14 cpu configs (`_r13`, `_r41`, `_r31`, `_r17`, `_r34`, `_r32`, `_r7`) have
  identical `ag.prep_params*` keys and differ only in model hyperparameters and `ag_args` name and priority
  (`s2_r13_shared_prep_configs`). It comes first of all 14 `GBM_PREP` configs in AutoGluon's fit order: priority -2,
  second of the 50 configs of `zeroshot_2025_12_18_cpu` after CatBoost `_c1`, and the first `GBM_PREP` config in the
  gpu portfolio too (`exp01_portfolio.csv`; `s2_r13_priority_cpu`, `s2_portfolio_cpu_n_configs`,
  `s2_portfolio_cpu_above_r13`, `s2_gbm_prep_above_r13_cpu`, `s2_r13_priority_gpu`, `s2_gbm_prep_above_r13_gpu`).
  Priority is the order in which AutoGluon fits configs, so under a time limit `_r13` is the `GBM_PREP` config most
  likely to be fitted; it is not a quality ranking that this project measured or that AutoGluon documents.
  The choice matters differently by experiment. The `ag_tabprep` generator (exp01, exp04, exp05, exp07, exp10) and exp02
  `B_def` take only the `ag.prep_params*` keys (chain and `passthrough_types`), which the 7 share, so any of them gives
  the same features. exp02 `A`, `B` and the arms derived from them (`A_et0`, `B_et0`, `A_et0_*`) carry the `_r13`
  model hyperparameters too, and another of the 7 could give other numbers there (not tested; exp02 README,
  "why `_r13` is weak").
- `ArithmeticFeatureGenerator` with the default `selection_method="random"` applies no correlation
  filter; it recovers the planted `a/b` on `hard_columns()`. The `_r13` group leaves no `category`
  columns: TE replaces them (`exp01_tabprep.csv`).

**Caveats.** Feature counts depend on the input width after `AutoMLPipelineFeatureGenerator` (n-grams
count as inputs). Row `subsample` is implemented despite its TODO comment.
