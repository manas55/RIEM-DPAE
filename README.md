# RIEM-DPAE – code & data for reproducibility

Companion code for *"RIEM-DPAE: Riemannian Metric-Guided Differential Privacy for Physiological Signal Autoencoders in Medical IoT"* (IJCNIS 2026).

## 1. READ THIS FIRST 
* It is a **complete, executable implementation** of the method (Phase 1 patient-level DP-SGD with an RDP accountant → Phase 2 randomised pullback-metric estimation + k-NN smoothing → Phase 3 Riemannian Gaussian release → Phase 5 accounting), the four baselines, the ablations, GNP/GD/CEF metrics, three membership-inference audits, the Assumption-1 audit, Hedges' g, and the latent-dimension / probe sweeps.


## 2. Verification status 
| Component | Status |
|---|---|
| RDP accountant, σ-calibration, Eq. 23–24 | executed; ε_total reproduces target exactly (e.g. ε=1 → 1.000) |
| DP-SGD (patient-level Poisson, clip, noise) | executed; with σ≈0 reaches the non-private test MSE (0.456 vs 0.521) |
| Forward-mode Jacobian vs reverse-mode | max abs diff 1e-10 |
| Theorem 5 numerical check (`--stages thm5`) | executed: GD(RIEM)=1.52e6 vs dσ₀²=1.86e6 (ratio 0.82); isotropic/RIEM gain 582 vs tr(G)/(dλ_min)=483 → algebra confirmed up to metric-estimation error |
| All stages (`main`, `table2`, `table6`, `thm5`, `assump1`) on **synthetic** data | executed end-to-end, small scale (`results_smoke/`) |
| Real-data loaders (PTB-XL / MIMIC-III / OhioT1DM) | **written, NOT executed** (no PhysioNet access) – smoke-test before use |
| Full-scale runs (21,799 patients, 30 epochs, 5 seeds, 4 shadow models) | **NOT executed** (CPU-only sandbox; est. several GPU-hours) |
| Figures 1–10 | not generated (`per_seed_results.csv` / `aggregate_long.csv` contain all plotted quantities) |

**Smoke-scale outcome (synthetic data, 672 training patients, 10–15 epochs).** At ε=1 and ε=10 *every* private method, including RIEM-DPAE, is at chance (AUC≈0.50, MSE≈1.0, GNP@10≈0.03–0.05; `results_smoke/ptbxl_eps*`). This is a property of the tiny cohort, not of the code: with 672 patients ε_AE=0.5 forces σ_AE≈9.5 (with 21,799 patients σ_AE≈1), and with such noise DP-SGD does not learn a decoder (the Assumption-1 audit shows the collapsed decoder: λ_min at the ε-floor, convexity radius 0.005). Meaningful utility comparisons therefore need the full-size cohort.

## 3. Values the paper does not report (assumed here; all in `Cfg`, `riem_dpae.py`)
Clipping C=1.0 · expected batch 64 patients (Poisson) · 30 epochs · Adam lr 3e-3 · λ_KL=1e-3 (AE) / 1e-2 (DPVAE) · **Phase-1 gets 50 % of ε** (`ae_share`) · latent clip radius = 95-th percentile of reference norms · K=5 regions for σ(z) · h expressed in units of the median k-NN distance (paper's grid {0.1,0.5,1,2} is scale-dependent) · k=15 · m=64=2d · AE channels (8,16,32,32) · ≤4 windows per patient in training, **one released window per patient** (so R=1 release; Ohio releases all 10 windows and the accountant composes R=10). These were fixed *a priori*; the paper's `[AUTHORS TO INSERT]` items (baseline protocol, grids, repository URL) must be filled by the authors.

## 4. Operationalisations of under-specified quantities (please confirm they match the experiments you ran)
* **CEF %** – not defined in the paper. Here: balanced accuracy ×100 of a logistic-regression event detector (AF, ST, ABP-abnormal, Hypo) trained *and* tested on privatised latents (chance = 50 %, which matches the ≈50 % baselines in Table 4/7).
* **GD** = E[d_g²(z, z̃)] (Eq. 21) with exact-Jacobian midpoint metric; **GNP@10** per Eq. 25 using k-NN-graph (Dijkstra) geodesics, noisy points attached through their 15 nearest clean points; evaluation metric = exact pullback metric of *each method's own decoder*. Plain AE: GNP=1, GD=0 by definition (Table 4 shows 0.981/0.009, i.e. some perturbation was applied there).
* **DP-AE-Euclidean** is implemented in two ways: `dpae_euclid_std` (Euclidean clipping, Δ₂=2C_z, = the "G_ε=I" ablation) and `dpae_euclid_matched` (isotropic noise meeting the *same geodesic-sensitivity requirement* – the Theorem-5 comparison class). The paper's claims mix both (see `reported_results/consistency_report.txt` [C]); the size of the RIEM advantage depends on which is used.
* **DPVAE-SGD**: VAE with DP-SGD on *all* parameters and the full ε budget (an "encoder-only" DP-SGD would leave the decoder non-private); release = posterior sample.
* **MetricDP-Laplace**: multivariate Laplace, pure ε_L-DP over the clipped diameter, ε_L=(1-ae_share)·ε, combined with Phase 1 by basic composition.
* **MIA advantage** = balanced attack accuracy (0.5 = chance): (i) shadow-model attack (log-loss feature, MLP attacker, `--n_shadow` shadows trained on halves of the attacker's auxiliary 20 % patient pool), (ii) loss-threshold (τ = mean training loss), (iii) label-only/confidence threshold. p-values: per-run binomial z-test and across-seed t-test (Bonferroni ×3) in `mia_summary.csv`.
* **Assumption-1 audit**: ‖H‖_op is the spectral norm of the (T×d²) unfolding of the decoder Hessian (a computable proxy).

## 5. Privacy caveats that apply to the *formal* guarantees (also stated in the paper's Sec. 4.2/6)
1. `--reference train` (default, as in the paper) evaluates/smooths the metric on training latents → not covered by Theorem 3. `--reference public` uses the held-out `aux` pool.
2. Position-dependent σ(z) uses region-wise sensitivities (Lemma 2 "tightness note"); this is **not** a worst-case guarantee.
3. Latents are clipped in the local G-norm (first-order approximation of the geodesic ball); Δ_g=2R.
4. `--sens_mode empirical_nn` (Δ = median nearest-neighbour distance) is **not differentially private**; it exists only to let the authors test whether their reported regime corresponds to an empirical-sensitivity calibration.
5. The release is per-record (local-style): Δ=diameter of the clipped region. At ε=1 this yields large noise; this is why full-scale cohorts and honest reporting of Δ_g, R, σ_min are essential.



 Files
```
riem_dpae.py          core library (accountant, AE, DP-SGD, metric estimation, mechanisms, GNP/GD, Assumption-1 audit)
data_utils.py         loaders for real PTB-XL / MIMIC-III / OhioT1DM; synthetic generator; CSV I/O
run_experiments.py    all experiments & tables (stages: main, table2, table6, thm5, assump1)
check_reported_tables.py   consistency checks of the paper's reported numbers
data/                 SYNTHETIC surrogate datasets in CSV (no patient data): ptbxl_synth, mimic_synth, ohio_synth
                      (+ *_meta.csv, *_release_windows.csv). Columns: patient_id, window_idx, split, label, event_*, s0..s255
reported_results/     the paper's Tables 2,4,5,6,7,8,9 + MIA audit transcribed as CSV; consistency_report.txt
results_smoke/        outputs of the executed small-scale runs 
```

 How to run
```bash
pip install -r requirements.txt
python data_utils.py data                      # regenerate synthetic CSVs (seeded, deterministic)
# smoke test (minutes on CPU)
python run_experiments.py --datasets ptbxl --seeds 1 --epochs 10 --eps 1.0 --n_shadow 2 --n_eval 200 --out results_smoke_new
python run_experiments.py --datasets ptbxl --seeds 1 --epochs 15 --stages thm5,assump1 --out results_smoke_new
# paper protocol (5 seeds, ε-grid, all stages) once real data are converted to the CSV format below
python run_experiments.py --datasets ptbxl,mimic --seeds 5 --epochs 30 --eps 0.5,1.0,2.0,5.0 --n_shadow 4 --stages main,table2,table6,assump1,thm5 --out results
```
**Real data.** PTB-XL (CC-BY, physionet.org/content/ptb-xl) – `data_utils.load_ptbxl(root)`; MIMIC-III Waveform (credentialed PhysioNet access) – `load_mimic_waveform(paths)`; OhioT1DM (data-use agreement) – `load_ohiot1dm(xml_files)`. Write the result with `dataset_to_csv(ds, "data/ptbxl_synth")` (keep the file-name convention `<name>_synth` or edit `load_ds`) and run the commands above. Patient-level splits are 20 % auxiliary (attacker/public) then 70/10/20 train/val/test of the remainder; Ohio uses 8/1/3 patients.
Outputs: `per_seed_results.csv` (long), `aggregate_long.csv`, `table4_like_by_dataset.csv`, `table5_effect_sizes.csv`, `table7_like_cef.csv`, `mia_summary.csv`, `table2_latent_dim.csv`, `table6_metric_estimation.csv`, `theorem5_numerical_check.csv`, `assumption1_verification.csv`.

