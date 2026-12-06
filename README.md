# HCC Liver Transplant Precision Medicine & In-Browser EMR Transfer-Learning Suite

**Live Platform:** https://immuneresponse.github.io/hcc-transplant-ai/  
**Registry Training Cohort:** Harmonized UNOS/OPTN STAR Release (March 31, 2026; October 8, 2015 – December 31, 2025, follow-up through March 31, 2026; Waitlist **Cohort A** `n = 24,749` HCC candidates; Recipient **Cohort B** `n = 22,045` evaluable recipients, `n = 20,367` malignancy/recurrence surveillance, `n = 12,333` explant-linked pathology).  
**Consortium:** Kim S, Park S, Eom TP, Song J, Ku H, Jo C, Lee S, Kim M, Kim HW, Choi A, Kim H, Ku S, Lee D, Park J, Moon HH *(synthesizing ASCO 2026 e23242, e23208, e23251 & AACR 2026 913, 2361)*.

---

## Key Capabilities

### 1. Dual-Arm Competing-Risks Precision Calculators
- **Arm 1 — Waitlist Access & Dropout (`Cohort A`, `n = 24,749`, 0–18 months):**
  - Cause-specific discrete-time neural competing-risks hazard head (`DeepLogHaz-CR`) predicting **Deceased-Donor LT (DDLT)**, **Waitlist Death / Clinical Deterioration**, **LDLT / Other Removal**, and **365-Day Restricted Mean Failure-Free Time (RMFT)**.
  - Reconstructs **MELD 3.0** and **MELD-Na** in real time from Bilirubin, INR, Creatinine, Sodium, Albumin, Sex, and Dialysis status.
  - Evaluates structural policy era contrasts (`Baseline`, `MMaT-3 / NLRB`, `Acuity Circles`, `MELD 3.0`), OPTN region, stature, and sociodemographic counterfactual decomposition.
- **Arm 2 — Post-Transplant Oncology, Donor Counterfactual & Survival (`Cohort B`, `n = 22,045`, 0–5 years):**
  - Predicts **Overall Survival**, **Malignancy-Specific Mortality** (with unknown-COD upper sensitivity bound), **Non-Cancer Mortality**, and **HCC Recurrence CIF**.
  - Supports **Explant Pathology Mode** (RETREAT variables: vascular invasion, viable tumor size, lesion count, necrosis/differentiation, Milan status) alongside **Pre-LT Organ Offer Mode** (when explant pathology is unavailable).
  - Real-time **DBD vs DCD Donor Counterfactual Simulator** holding candidate and tumor biology fixed while comparing expected 2-year/5-year survival and recurrence trade-offs.

### 2. Zero-PHI In-Browser EMR Transfer Learning & Local Adaptation Lab
Built around the **Steyerberg Updating Hierarchy** & **TRIPOD+AI (2024)** transportability principles so institutional teams can recalibrate or fine-tune models directly on local EMR extracts without transmitting any patient data over the network:
- **Zero Server Calls:** CSV/TSV parsing, single-patient EMR entry, discrete-time interval expansion, 5-fold cross-validation, model fitting, and `localStorage` weight persistence run 100% locally inside browser memory.
- **Frozen Representation + Convex Bayesian MAP Updating:** Patients pass through the frozen PyTorch-MPS trunk `z(x) = [x, h(x)]` (`x` standardized clinical inputs plus `24`-dim neural latent representation), then adapt strictly the final competing-risks head `(alpha, w)`:
  1. **Level 1 — Recalibration-in-the-Large:** Exact Newton-IRLS baseline hazard intercept adjustment (`delta_alpha`).
  2. **Level 2 — Calibration Intercept + Slope:** Exact coupled 2x2 Hessian Newton-IRLS calibration `(delta_alpha, gamma)` with post-clamp intercept alignment.
  3. **Level 3 — Prior-Anchored L2 Ridge Head Fine-Tuning (`DeepLogHaz-TL`):** Optimizes the censored multinomial log-likelihood regularized by an event-count-scaled Bayesian UNOS prior `(&lambda;/2)||w - w_UNOS||^2` via **monotone Armijo-backtracking Fisher-preconditioned Newton-IRLS**, preventing sparse-feature overfitting in low-event cohorts (`< 50` events) while capturing institutional covariate shifts (e.g., DCD enrichment, cold ischemia thresholds, local selection phenotypes).
- **Internal 5-Fold Cross-Validation Audit:** Side-by-side out-of-fold **Harrell's C-index**, **Counting-Process O:E Ratio** (ideal `1.00`), **Brier Score**, **Interval Log-Loss**, **Calibration Curve**, **Decision Curve Analysis (DCA)**, and **Top Coefficient Drift (`Delta w`)**.
- **Safe Checkpoint Portability:** Export and import **weights-only** `.json` adaptation bundles containing zero patient records.

---

## National Validation & M4 Max Benchmarks

All deep competing-risks models were trained on **Apple M4 Max GPU (`PyTorch MPS`)** paired with **10 P-core LightGBM (`n=4.6.0`), XGBoost (`3.2.0`), and exact TreeSHAP** benchmarks. Horizon AUROC, Brier, calibration, and DCA evaluations are strictly restricted to cohorts with full potential follow-up `>= tau` to avoid censoring bias.

| Clinical Endpoint & Evaluation Cohort | DeepLogHaz-CR C-index (5-CV) | DeepLogHaz AUROC | LightGBM AUC | XGBoost AUC | Cal Slope | O:E Ratio |
|---|---:|---:|---:|---:|---:|---:|
| **Waitlist DDLT 12m** *(Temporal MELD 3.0, n=3,900)* | `0.693 ± 0.007` | `0.638` | `—` | `—` | `0.73` | `1.348` |
| **Waitlist Death/Deterioration 12m** *(Temporal MELD 3.0, n=3,900)* | `0.724 ± 0.010` | `0.694` | `0.695` | `0.703` | `0.83` | `0.845` |
| **Post-LT Overall Survival 2y** *(Temporal 2020+, n=6,831)* | `0.619 ± 0.006` | `0.638` | `—` | `—` | `1.09` | `1.166` |
| **Post-LT Overall Survival 5y** *(Mature >=5y OOF, n=10,395)* | `0.619` | `0.628` | `0.632` | `0.642` | `0.83` | `1.042` |
| **Post-LT Malignancy Death 5y** *(Mature >=5y OOF, n=10,395)* | `0.652` | `0.649` | `—` | `—` | `0.81` | `1.094` |
| **Post-LT HCC Recurrence 5y** *(All / Explant-linked; Mature >=5y n=10,034)* | `0.682` / **`0.728`** | **`0.676`** | `0.653` | `0.657` | `0.78` | `1.027` |

**5-Fold Out-of-Fold Empirical Risk-Tier Stratification:**
- **Waitlist Dropout (18m CIF):** Low `6.7%` vs Intermediate `12.1%` vs High `23.7%` (`log-rank p = 0.0`)
- **Post-LT 5-Year Overall Survival:** Low `85.2%` vs Intermediate `78.2%` vs High `67.6%` (`log-rank p = 8.24e-136`)
- **Post-LT 5-Year HCC Recurrence CIF:** Low `3.7%` vs Intermediate `6.4%` vs High `14.6%` (`log-rank p = 1.19e-110`)

---

## Repository Structure & Data Privacy Guarantee

```text
hcc-transplant-ai/
├── index.html                        # 4-tab clinical calculator, EMR TL lab & validation UI
├── assets/
│   ├── engine.js                     # Pure-JS DeepLogHaz-CR inference & Fisher-Newton TL engine
│   ├── app.js                        # UI state, MELD reconstruction, SVG curves, CSV/checkpoint I/O
│   └── style.css                     # Clean clinical dashboard styling
├── data/
│   ├── hcc_model_bundle.js           # Client-side UNOS weights & aggregate validation metadata (132 KB)
│   └── hcc_model_bundle.json         # JSON twin of model parameters & validation benchmarks
├── scripts/
│   └── train_and_export_hcc_ai.py    # Reproducible M4 Max MPS + 10-core GBDT training/export pipeline
├── tests/
│   └── verify_engine.js              # Parity & 3-regime EMR transfer-learning verification tests
├── .gitignore                        # Strictly excludes all *.parquet, *.csv, *.db, UNOS/STAR patient files
└── .nojekyll
```

**OPTN Data Use Agreement & Zero-PHI Compliance:** No individual-level STAR records, hospital identifiers, CSVs, or patient datasets are stored in this repository (`data/hcc_model_bundle.json` contains strictly cohort means/scales, neural network weights, and aggregate benchmark tables).

## Local Verification

```bash
node tests/verify_engine.js
```

Cross-runtime inference parity between PyTorch MPS (`scripts/train_and_export_hcc_ai.py`) and JavaScript (`assets/engine.js`) was verified at machine precision (`max_abs_diff <= 5.6e-17`), and synthetic EMR 5-fold CV tests verify calibration convergence (`O:E ~ 1.00`) across low-event (`n=220, events=10`), shifted-prevalence (`n=320, events=56`), and covariate-shift (`n=320, events=57`, C-index `0.2379 -> 0.7621`) regimes.
