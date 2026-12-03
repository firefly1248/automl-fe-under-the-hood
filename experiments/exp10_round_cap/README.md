# exp10: round cap (external review, 2026-12-02)

`make exp10` refits the exp04 arms and the exp09 arms (`base_numcast`, `base_codes`, the CatBoost one-hot probe
`base_onehot255`) on fps_benchmark and auction_verification, all 10 splits, from the cached generator outputs. Each fit is the
exp04 fit unit (same base view, seed, early stopping 200 on the inner rows) with the round limit raised. `make aggregate` writes
`results/tidy/exp10_effects.csv` (effect over `base` refit at the same settings, fold bootstrap CI, Nadeau-Bengio p, share of
capped fits, the exp04 effect beside it); claims `s4_cap10_*`. A fit is capped when its best iteration is within 25 rounds of the
limit (`results/tidy/cap_share*.csv`, claims `s4_cap_*` for exp02, exp04, exp07, exp09 and exp10). With early stopping 200 a fit
whose best iteration is within 200 rounds of the limit never stopped early either; the 25-round rule counts only those at the
limit itself, so it is the stricter count (exp04 CatBoost 520 fits against 614 within 200).

Share of fits within 25 rounds of the limit, finished fits of all arms pooled: exp04 CatBoost 11.3% (9 datasets over 20%; 67
more fits timed out and are not counted), LightGBM 4.1% (3 datasets); exp07 CatBoost 3.9% (1); exp09 CatBoost 30% and LightGBM
32% (2 each); exp02, AutoGluon's 10,000-round limit, single-model arms and C, LightGBM 13.0% (3 datasets) and LightGBMPrep 11.7%
(3), the other families at most 6.7%.

Stages (`config.yaml`):

| stage | datasets | arms | LightGBM | CatBoost |
|---|---|---|---|---|
| `rerun` | both | all | 50,000 rounds, lr 0.05 | 30,000 rounds, lr 0.1 |
| `lr` | fps | all | 50,000, lr 0.1 | 30,000, lr 0.2 |
| `lr2` | fps | base, base_codes, skrub_tv, probe | 50,000, lr 0.3 | 30,000, lr 0.5 |

OpenFE has no generator output on fps_benchmark (exp04 failure), so its units are skipped (`no_generator` in the run log,
no record).

## Findings

- `base` is never capped at the raised limits (`s4_cap10_base_never_capped`), so the reference is sound.
- auction_verification: no fit is capped at the raised limits (`s4_cap10_auction_n_capped_rows`) and no effect changes sign. CatBoost effects move by under 2
  points; LightGBM effects move most for the arms that were already far behind `base`: `ag_tabprep` -204% to -221%,
  `ag_tabprep_keepcat` -145% to -159%, OpenFE -80% to -91%, `manual_baseline` -42% to -50%, `lama_adv` -30% to -37%. For these
  five the ratio of arm RMSE to base RMSE grows by the same factor (1.06): `base` gains from the extra rounds, the arms do not.
  The cap did not drive any auction conclusion.
- fps_benchmark at the raised limits, original learning rates: `base_codes`, the probe and `skrub_tv` are still capped on 8 to
  10 of 10 splits (LightGBM `mljar_golden` on 2). Two LightGBM results change materially: `skrub_tv` goes from -20.6% to +9.4% (p 0.12),
  and `base_codes` from -60% to -25%. The LightGBM TabPrep arms move about 20 points with `base` (-385% to -405%, -408% to -428%)
  and keep their sign. The CatBoost effects move by at most a few points, except `lama_adv` (+3% to -22%, p 0.19)
  and the two TabPrep arms (-113% to -184%, -116% to -187%).
- Doubled learning rate (`lr`): `base` is not capped; `base_codes`, the probe and `skrub_tv` still are on 2 to 8 of 10 splits.
  At `lr2` (LightGBM 0.3, CatBoost 0.5) nothing is capped (`s4_cap10_fps_lr2_n_capped_rows`). LightGBM `skrub_tv` is +14% at lr 0.1 and +18% at lr 0.3, `base_codes`
  -16% and -9%; the CatBoost gains of `base_codes`, the probe and `skrub_tv` (+63% to +72%) hold at every rate. A higher rate
  makes `base` itself worse (LightGBM RMSE 0.56 at lr 0.05, 0.71 at 0.1, 1.30 at 0.3), so the headline numbers are those at the
  original rates and the raised limit. Where the higher rates remove the caps, the signs of `skrub_tv` and `base_codes` are
  unchanged, but against a weaker `base`, so the size of these effects without a cap at the original rate is not known.
- TabPrep stays several times worse than `base` with LightGBM on fps (`ag_tabprep` -405%, keepcat -428%) and auction (-221%,
  -159%) at the raised limit: not a cap artifact.

## Which part of TabPrep hurts LightGBM

`probe_tabprep.py` (`make exp10-probe`, run by hand; `results/tidy/exp10_tabprep_probe.csv`, means in
`exp10_tabprep_probe_means.csv`, claims `s4_tabprep_probe_*`) splits the cached `ag_tabprep` output into three inputs, each fit
with the `rerun` LightGBM on all 10 splits. Mean test RMSE:

| input | fps_benchmark | auction_verification |
|---|---|---|
| `base` | 0.556 | 658 |
| `te_replace`: categoricals replaced by their own target encoding | 0.856 | 1,726 |
| `te_add`: base plus every TE column (single and pairs), categoricals kept | 2.940 | 1,165 |
| `arith_add`: base plus the arithmetic columns, no TE | 0.835 | 1,341 |
| `ag_tabprep` (whole output) | 2.804 | 2,114 |
| `ag_tabprep_keepcat` | 2.937 | 1,704 |

On fps the loss appears once all TE columns, single columns and category pairs, are in the input: `te_add` alone gives 2.94
(5.3 times `base`), the whole output 2.80 and 2.94. Single-column TE in place of the categoricals (`te_replace`, 0.86) and the
arithmetic columns (0.83; 2 of the 10 `arith_add` fits reach the 50,000-round cap) each cost about 1.5 times. Since `ag_tabprep`
drops the categoricals and is still 2.80, the pair TE columns are the likely carrier; the probe has no pairs-only variant to
confirm it. On auction no single part reproduces the `ag_tabprep` loss (3.2 times `base`): the TE columns added to the
categoricals give 1.8 times, the arithmetic columns alone 2.0 times, and replacing the categoricals by their TE 2.6 times, as
much as `ag_tabprep_keepcat`; that variant also removes the native categoricals (`base_codes`, which keeps them as integer codes,
is 17% better than `base`, 544). So target encoding, most likely of category pairs, is the link on fps; on auction TE and the
arithmetic columns both hurt. What in the TE columns misleads LightGBM (out-of-fold values on the fit rows against full-fit values
elsewhere, sparse pair levels) was not isolated.

The sensitivity rerun of the other exp04 cells with more than 20% capped fits was not run. Besides fps and auction they are 7
datasets with CatBoost (airfoil_self_noise, banknote-authentication, pendigits, pol, texture, visualizing_soil,
wall-robot-navigation) and 1 with LightGBM (visualizing_soil): 716 fits, 396 of them capped, 31 CPU hours at the exp04 limits,
13.9 of them in the capped fits (`fit_wall_s` in `results/tidy/exp04.parquet`; each fit is single-threaded), plus 54 CatBoost
fits on pendigits, texture and wall-robot-navigation that timed out at 3,600 s. With limits ten times higher, and taking three
times as long per capped fit as a floor, the rerun is about 59 fit-hours or more without the timed-out fits, about 15 hours at 4 fits
in parallel, over the 6 hours the review request set as the bound for running it.
