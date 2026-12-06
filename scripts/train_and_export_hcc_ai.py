#!/usr/bin/env python3
"""
M4 Max GPU (PyTorch MPS) + Multi-Core Parallel Training & Export Pipeline
=========================================================================
Trains, temporally validates, benchmarks, and exports zero-PHI model weights &
validation telemetry for the HCC Liver Transplant Continuum Precision Medicine
and In-Browser EMR Transfer-Learning Platform (`https://immuneresponse.github.io/hcc-transplant-ai/`).

Models exported:
  1. Waitlist Access & Dropout (`waitlist`): Cohort A (n = 24,749 HCC), 6 quarterly intervals
     up to 1.5y (18 months), competing events {0: Stay, 1: DDLT, 2: Waitlist Death/Det, 3: LDLT/Other}.
  2. Post-Transplant Survival & Malignancy Death (`post_os`): Cohort B (n = 22,045 HCC),
     10 half-year intervals up to 5.0y, competing events {0: Alive, 1: Malignancy Death, 2: Non-Malignancy Death}.
  3. Post-Transplant HCC Recurrence (`post_recur`): Cohort B Surveillance (n = 20,367 HCC; 12,333 explant-linked),
     10 half-year intervals up to 5.0y, competing events {0: Alive Recurrence-Free, 1: HCC Recurrence, 2: Non-Recurrence Death}.

Architecture (`DeepLogHaz-CR` Skip-Connected Hybrid):
  z(x) = [x_std, SiLU(MLP_theta(x_std))]
  eta_{c,k}(x) = alpha_{c,k} + w_c^T z(x)
  softmax over competing causes c in interval k -> exact discrete competing CIFs!
  Exposing z(x) and (alpha_{c,k}, w_c) enables exact convex Prior-Anchored L2 Ridge
  Transfer Learning & Steyerberg Recalibration directly in the browser with zero PHI transfer.

Strictly excludes individual-level patient data (zero PHI / OPTN DUA compliant).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "10")

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
import xgboost as xgb
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test
from lifelines.utils import concordance_index
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold

SEED = 20260331
np.random.seed(SEED)
torch.manual_seed(SEED)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path("/Volumes/a7/MD Research/ASCO_LIVER_AI/HCC_POLICY_DISPARITIES_MANUSCRIPT/data")
OUT_JSON = REPO_ROOT / "data" / "hcc_model_bundle.json"
OUT_JS = REPO_ROOT / "data" / "hcc_model_bundle.js"
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using compute device: {DEVICE} | CPU threads: {os.environ.get('OMP_NUM_THREADS')}", flush=True)


# --------------------------------------------------------------------------- Helpers
def discrete_expand(df: pd.DataFrame, X: np.ndarray, t_col: str, e_col: str, edges: np.ndarray, event_map: dict[int, int]):
    """Expand patient matrix (N, p) -> person-interval long arrays for PyTorch MPS training.
    edges e.g. [0, 0.25, 0.5, ..., 1.5] (K intervals).
    event_map maps raw integer event code -> {1..C}; any non-mapped / censored -> 0.
    Returns X_long, k_long (0..K-1), y_long (0..C), patient_idx_long.
    """
    t = df[t_col].to_numpy(dtype=np.float64)
    ev_raw = df[e_col].to_numpy(dtype=np.int64)
    K = len(edges) - 1
    xs, ks, ys, pids = [], [], [], []
    n = len(df)
    idx_all = np.arange(n)
    for k in range(K):
        lo, hi = edges[k], edges[k + 1]
        # Patient at risk in [lo, hi): t > lo (for k==0 include t >= 0 even if t==0)
        at_risk = (t >= 0.0) if k == 0 else (t > lo)
        if not np.any(at_risk):
            continue
        in_bin = at_risk & (t <= hi)
        yk = np.zeros(at_risk.sum(), dtype=np.int64)
        raw_sub = ev_raw[at_risk]
        in_bin_sub = in_bin[at_risk]
        for raw_c, tgt_c in event_map.items():
            yk[in_bin_sub & (raw_sub == raw_c)] = tgt_c
        xs.append(X[at_risk])
        ks.append(np.full(at_risk.sum(), k, dtype=np.int64))
        ys.append(yk)
        pids.append(idx_all[at_risk])
    return (
        np.vstack(xs).astype(np.float32),
        np.concatenate(ks),
        np.concatenate(ys),
        np.concatenate(pids),
    )


class SkipHybridDiscreteCR(nn.Module):
    """Skip-connected Neural Competing-Risk Logistic-Hazard Model:
    z(x) = [x_std, h_theta(x_std)] where h_theta is a compact SiLU residual block.
    Logits for interval k and cause c in {1..C}:
      eta_{c,k} = alpha_{c,k} + w_c^T z(x)   (eta_{0,k} = 0).
    Crucially, linear-in-z head allows EXACT closed-form / convex browser fine-tuning!
    """
    def __init__(self, p: int, K: int, C: int, hidden: int = 48, rep_dim: int = 24):
        super().__init__()
        self.p = p
        self.K = K
        self.C = C
        self.rep_dim = rep_dim
        self.net = nn.Sequential(
            nn.Linear(p, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Linear(hidden, rep_dim),
            nn.Tanh(),
        )
        # Head over [x_std (p), h (rep_dim)] -> C logits (linear in z for convex in-browser TL)
        self.head_w = nn.Linear(p + rep_dim, C, bias=False)
        self.alpha = nn.Parameter(torch.zeros(C, K))
        nn.init.constant_(self.alpha, -2.9)
        nn.init.xavier_uniform_(self.head_w.weight, gain=0.2)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x)
        return torch.cat([x, h], dim=-1)

    def forward(self, x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        z = self.encode(x)
        lin = self.head_w(z)  # (B, C)
        a = self.alpha[:, k].T  # (B, C)
        logits_c = lin + a
        zeros = torch.zeros((x.shape[0], 1), device=x.device, dtype=x.dtype)
        return torch.cat([zeros, logits_c], dim=-1)  # (B, C+1)


@torch.no_grad()
def predict_cifs(model: SkipHybridDiscreteCR, X_std: np.ndarray, batch_size: int = 8192) -> np.ndarray:
    """Return array shape (N, C, K) of cumulative incidences at each interval endpoint k=0..K-1."""
    model.eval()
    N = X_std.shape[0]
    C, K = model.C, model.K
    cifs = np.zeros((N, C, K), dtype=np.float64)
    for start in range(0, N, batch_size):
        xb = torch.tensor(X_std[start:start + batch_size], dtype=torch.float32, device=DEVICE)
        z = model.encode(xb)
        lin = model.head_w(z)  # (b, C)
        S = torch.ones(xb.shape[0], device=DEVICE)
        c_acc = torch.zeros((xb.shape[0], C), device=DEVICE)
        for k in range(K):
            logits_c = lin + model.alpha[:, k].unsqueeze(0)
            zeros = torch.zeros((xb.shape[0], 1), device=DEVICE)
            probs = torch.softmax(torch.cat([zeros, logits_c], dim=-1), dim=-1)  # (b, C+1)
            pc = probs[:, 1:]  # (b, C)
            c_acc = c_acc + S.unsqueeze(1) * pc
            S = S * probs[:, 0]
            cifs[start:start + batch_size, :, k] = c_acc.cpu().numpy()
    return cifs


def train_mps_model(
    X_std_tr: np.ndarray, df_tr: pd.DataFrame, t_col: str, e_col: str,
    edges: np.ndarray, event_map: dict[int, int],
    epochs: int = 28, lr: float = 2.0e-3, l2_head: float = 2.5e-3,
    batch_size: int = 8192, verbose: bool = False,
) -> SkipHybridDiscreteCR:
    X_l, k_l, y_l, _ = discrete_expand(df_tr, X_std_tr, t_col, e_col, edges, event_map)
    p = X_std_tr.shape[1]
    K = len(edges) - 1
    C = max(event_map.values())
    model = SkipHybridDiscreteCR(p, K, C, hidden=48, rep_dim=24).to(DEVICE)
    opt = torch.optim.AdamW([
        {"params": model.net.parameters(), "weight_decay": 1e-2},
        {"params": [model.head_w.weight], "weight_decay": l2_head},
        {"params": [model.alpha], "weight_decay": 1e-4},
    ], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)
    crit = nn.CrossEntropyLoss()

    tx = torch.tensor(X_l, dtype=torch.float32, device=DEVICE)
    tk = torch.tensor(k_l, dtype=torch.long, device=DEVICE)
    ty = torch.tensor(y_l, dtype=torch.long, device=DEVICE)
    n_rows = tx.shape[0]

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_rows, device=DEVICE)
        tot_loss = 0.0
        steps = 0
        for s in range(0, n_rows, batch_size):
            idx = perm[s:s + batch_size]
            opt.zero_grad(set_to_none=True)
            logits = model(tx[idx], tk[idx])
            loss = crit(logits, ty[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.item())
            steps += 1
        sched.step()
        if verbose and (ep == 0 or (ep + 1) % 7 == 0):
            print(f"    epoch {ep+1:2d}/{epochs} loss={tot_loss/steps:.4f}", flush=True)
    return model


def ipcw_eval_horizon(t: np.ndarray, e: np.ndarray, pred_risk: np.ndarray, target_event: int, tau: float):
    """Evaluate IPCW AUROC, Brier score, O:E ratio, Calibration slope, and DCA net benefit at fixed horizon tau
    for right-censored / competing-risks time-to-event data.
    Uses all cases with event <= tau (or other competing event <= tau) vs censored > tau.
    """
    km_c = KaplanMeierFitter().fit(t, event_observed=(e == 0).astype(int))
    # Binary status at tau among informative patients:
    # Target event by tau -> y=1; competing event by tau OR alive past tau -> y=0; censored before tau -> dropped with IPCW weights
    eval_mask = (t >= tau) | (e != 0)
    t_m = np.minimum(t[eval_mask], tau)
    y_m = ((t[eval_mask] <= tau) & (e[eval_mask] == target_event)).astype(int)
    p_m = np.clip(pred_risk[eval_mask], 1e-6, 1 - 1e-6)
    # IPCW weight G(t_event- or tau)
    g_vals = np.clip(km_c.predict(np.maximum(t_m - 1e-4, 0.0)).to_numpy(dtype=np.float64), 0.15, 1.0)
    w = 1.0 / g_vals
    w = w / w.mean()

    auc = float(roc_auc_score(y_m, p_m, sample_weight=w))
    ap = float(average_precision_score(y_m, p_m, sample_weight=w))
    brier = float(brier_score_loss(y_m, p_m, sample_weight=w))
    obs_w = float(np.sum(w * y_m) / np.sum(w))
    exp_w = float(np.sum(w * p_m) / np.sum(w))
    oe_ratio = float(obs_w / max(exp_w, 1e-8))

    # Calibration slope & intercept (logistic on logit(p_m))
    from sklearn.linear_model import LogisticRegression
    lp = np.log(p_m / (1.0 - p_m)).reshape(-1, 1)
    lr_cal = LogisticRegression(C=1e6, max_iter=500).fit(lp, y_m, sample_weight=w)
    cal_slope = float(lr_cal.coef_[0, 0])
    cal_int = float(lr_cal.intercept_[0])

    # Smoothed / Decile Calibration Curve
    prob_true, prob_pred = calibration_curve(y_m, p_m, n_bins=8, strategy="quantile")

    # Decision Curve Net Benefit across relevant probability thresholds
    thresholds = np.linspace(0.02, min(0.75, float(np.quantile(p_m, 0.96))), 18)
    dca = []
    N_w = float(np.sum(w))
    for pt in thresholds:
        tp = float(np.sum(w[(p_m >= pt) & (y_m == 1)])) / N_w
        fp = float(np.sum(w[(p_m >= pt) & (y_m == 0)])) / N_w
        nb_model = tp - fp * (pt / (1.0 - pt))
        nb_all = obs_w - (1.0 - obs_w) * (pt / (1.0 - pt))
        dca.append({"pt": round(float(pt), 3), "model": round(float(nb_model), 4), "treat_all": round(float(nb_all), 4), "treat_none": 0.0})

    return {
        "n_informative": int(eval_mask.sum()),
        "events_by_tau": int(y_m.sum()),
        "obs_risk_ipcw": round(obs_w, 4),
        "exp_risk_ipcw": round(exp_w, 4),
        "oe_ratio": round(oe_ratio, 3),
        "auroc": round(auc, 4),
        "avg_precision": round(ap, 4),
        "brier": round(brier, 4),
        "cal_slope": round(cal_slope, 3),
        "cal_intercept": round(cal_int, 3),
        "cal_curve": [{"pred": round(float(pp), 4), "obs": round(float(pt_), 4)} for pp, pt_ in zip(prob_pred, prob_true)],
        "dca": dca,
    }


def km_stratify_curves(t: np.ndarray, ev: np.ndarray, risk_score: np.ndarray, max_t: float, quantiles=(0.3333, 0.6667), target_event: int | None = None):
    """Compute KM survival OR Aalen-Johansen / cause-specific curves by predicted risk tertile."""
    q1, q2 = float(np.quantile(risk_score, quantiles[0])), float(np.quantile(risk_score, quantiles[1]))
    tier = np.where(risk_score <= q1, "Low risk", np.where(risk_score <= q2, "Intermediate risk", "High risk"))
    grid = np.linspace(0.0, max_t, 25)
    out_tiers = {}
    for lbl in ["Low risk", "Intermediate risk", "High risk"]:
        m = tier == lbl
        if target_event is None:
            km = KaplanMeierFitter().fit(t[m], event_observed=(ev[m] > 0).astype(int))
            vals = [round(float(100.0 * km.predict(g)), 2) for g in grid]
            s_end = round(float(100.0 * km.predict(max_t)), 1)
        else:
            # Cause-specific Kaplan-Meier 1 - S_cs(t) or AJ CIF
            from lifelines import AalenJohansenFitter
            aj = AalenJohansenFitter(calculate_variance=False).fit(t[m], ev[m], event_of_interest=target_event)
            # Interpolate AJ curve smoothly onto grid
            ct = aj.cumulative_density_.index.to_numpy(dtype=np.float64)
            cy = aj.cumulative_density_.iloc[:, 0].to_numpy(dtype=np.float64)
            vals = [round(float(100.0 * np.interp(g, ct, cy)), 2) for g in grid]
            s_end = round(float(100.0 * np.interp(max_t, ct, cy)), 1)
        out_tiers[lbl] = {"n": int(m.sum()), "events": int((ev[m] > 0 if target_event is None else ev[m] == target_event).sum()), "at_horizon_pct": s_end, "curve": vals}

    lr = multivariate_logrank_test(t, tier, (ev > 0).astype(int) if target_event is None else (ev == target_event).astype(int))
    return {
        "cutoffs": [round(q1, 5), round(q2, 5)],
        "grid_years": [round(float(g), 3) for g in grid],
        "logrank_p": float(lr.p_value),
        "tiers": out_tiers,
    }


def export_model_weights(model: SkipHybridDiscreteCR, feat_names: list[str], mean: np.ndarray, scale: np.ndarray) -> dict:
    """Extract pure JSON weights (Zero PHI) for instant browser inference and convex transfer learning."""
    sd = model.state_dict()
    return {
        "features": feat_names,
        "mean": [round(float(v), 6) for v in mean],
        "scale": [round(float(v), 6) for v in scale],
        "p": int(model.p),
        "K": int(model.K),
        "C": int(model.C),
        "rep_dim": int(model.rep_dim),
        "backbone": {
            "w0": [[round(float(x), 6) for x in row] for row in sd["net.0.weight"].cpu().numpy()],
            "b0": [round(float(x), 6) for x in sd["net.0.bias"].cpu().numpy()],
            "ln_w": [round(float(x), 6) for x in sd["net.1.weight"].cpu().numpy()],
            "ln_b": [round(float(x), 6) for x in sd["net.1.bias"].cpu().numpy()],
            "w1": [[round(float(x), 6) for x in row] for row in sd["net.4.weight"].cpu().numpy()],
            "b1": [round(float(x), 6) for x in sd["net.4.bias"].cpu().numpy()],
        },
        "head_w": [[round(float(x), 6) for x in row] for row in sd["head_w.weight"].cpu().numpy()],
        "alpha": [[round(float(x), 6) for x in row] for row in sd["alpha"].cpu().numpy()],
    }


def compute_gbdt_benchmarks(X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, w_te: np.ndarray, feat_names: list[str]):
    """Run M4 Max 10-core parallel LightGBM & XGBoost + TreeSHAP feature importance."""
    X_tr_df = pd.DataFrame(X_tr, columns=feat_names)
    X_te_df = pd.DataFrame(X_te, columns=feat_names)
    gbm = lgb.LGBMClassifier(
        n_estimators=320, learning_rate=0.035, num_leaves=23, min_child_samples=40,
        subsample=0.85, colsample_bytree=0.8, reg_lambda=2.0, n_jobs=10, random_state=SEED, verbose=-1,
    )
    gbm.fit(X_tr_df, y_tr, sample_weight=w_tr)
    p_lgb = np.clip(gbm.predict_proba(X_te_df)[:, 1], 1e-6, 1 - 1e-6)
    auc_lgb = float(roc_auc_score(y_te, p_lgb, sample_weight=w_te))
    brier_lgb = float(brier_score_loss(y_te, p_lgb, sample_weight=w_te))

    xm = xgb.XGBClassifier(
        n_estimators=260, learning_rate=0.035, max_depth=4, min_child_weight=25,
        subsample=0.85, colsample_bytree=0.8, reg_lambda=3.0, n_jobs=10, random_state=SEED, eval_metric="logloss",
    )
    xm.fit(X_tr_df, y_tr, sample_weight=w_tr)
    p_xgb = np.clip(xm.predict_proba(X_te_df)[:, 1], 1e-6, 1 - 1e-6)
    auc_xgb = float(roc_auc_score(y_te, p_xgb, sample_weight=w_te))

    expl = shap.TreeExplainer(gbm)
    sub_idx = np.linspace(0, len(X_te_df) - 1, min(2500, len(X_te_df)), dtype=int)
    sv = expl.shap_values(X_te_df.iloc[sub_idx])
    if isinstance(sv, list):
        sv = sv[1]
    elif hasattr(sv, "ndim") and sv.ndim == 3:
        sv = sv[:, :, 1]
    mean_abs = np.abs(sv).mean(axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:15]
    shap_top = [{"feature": feat_names[i], "mean_abs_shap": round(float(mean_abs[i]), 4)} for i in top_idx]
    return {"lgb_auc": round(auc_lgb, 4), "lgb_brier": round(brier_lgb, 4), "xgb_auc": round(auc_xgb, 4), "shap_top": shap_top}


def build_standardizer(X_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = X_raw.mean(axis=0)
    scale = np.where(X_raw.std(axis=0) < 1e-6, 1.0, X_raw.std(axis=0))
    return ((X_raw - mean) / scale).astype(np.float32), mean, scale


# --------------------------------------------------------------------------- Feature Builders
def build_cohortA_features(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Exactly reproduces baseline non-leaky features for Waitlist Cohort A."""
    med_hgt = 172.7
    med_bmi = 28.9
    med_meld3 = 11.0
    cols = {}
    cols["age_y"] = df["age"].fillna(63.0).to_numpy(float)
    cols["female"] = df["female"].fillna(0).to_numpy(float)
    cols["hgt_cm"] = df["hgt_cm"].fillna(med_hgt).to_numpy(float)
    cols["bmi"] = df["bmi"].fillna(med_bmi).to_numpy(float)
    cols["meld_na"] = df["meld_na_calc"].fillna(df["meld_lab"]).fillna(10.0).clip(6, 40).to_numpy(float)
    cols["meld3"] = df["meld3_calc"].fillna(df["meld_na_calc"]).fillna(med_meld3).clip(6, 40).to_numpy(float)
    cols["meld3_bonus"] = cols["meld3"] - cols["meld_na"]
    cols["log_bili"] = np.log1p(df["bili"].fillna(1.4).clip(0.1, 60.0).to_numpy(float))
    cols["alb"] = df["alb"].fillna(3.3).clip(1.0, 5.5).to_numpy(float)
    cols["log_creat"] = np.log1p(df["creat"].fillna(0.9).clip(0.2, 12.0).to_numpy(float))
    cols["na"] = df["na"].fillna(137.0).clip(115, 155).to_numpy(float)
    cols["diabetes"] = df["diabetes"].fillna(0).to_numpy(float)
    cols["func_imp"] = (df["func"] == "Impaired").to_numpy(float)
    cols["prior_tx"] = df["prior_tx"].fillna(0).to_numpy(float)
    cols["inactive_init"] = df["inactive_at_listing"].fillna(0).to_numpy(float)
    # Tumor burden & exception
    afp = df["afp_exc"].to_numpy(float)
    cols["afp_missing"] = np.isnan(afp).astype(float)
    cols["log_afp"] = np.log1p(np.where(np.isnan(afp), 6.0, np.clip(afp, 0, 50000)))
    cols["max_tum_cm"] = np.where(df["max_tumor_cm_exc"].isna(), 2.0, df["max_tumor_cm_exc"].clip(0, 15).to_numpy(float))
    cols["tum_num"] = np.where(df["tumor_num_exc"].isna(), 1.0, df["tumor_num_exc"].clip(0, 10).to_numpy(float))
    cols["beyond_milan"] = np.where(df["within_milan_exc"].isna(), 0.0, 1.0 - df["within_milan_exc"].to_numpy(float))
    cols["has_exc_app"] = df["has_hcc_exc_app"].fillna(0).to_numpy(float)
    # Blood group
    for a in ["A", "B", "AB"]:
        cols[f"abo_{a}"] = (df["abo"] == a).to_numpy(float)
    # Policy eras
    for er in ["MMaT-3", "AC", "MELD3.0"]:
        cols[f"era_{er}"] = (df["list_era"] == er).to_numpy(float)
    # Sociodemographics & Region
    for r in ["Hispanic", "Black", "Asian", "Other"]:
        cols[f"eth_{r}"] = (df["eth"] == r).to_numpy(float)
    for p4 in ["Medicaid", "Medicare", "Other public"]:
        cols[f"pay_{p4}"] = (df["payer4"] == p4).to_numpy(float)
    cols["unemployed"] = (df["employed"] == "Not employed").to_numpy(float)
    cols["hs_or_less"] = (df["educ_bin"] == "High school or less").to_numpy(float)
    cols["noncit"] = (df["citizen"] == "Non-US citizen").to_numpy(float)
    for rg in range(1, 12):
        if rg == 4:
            continue  # reference = Region 4 (TX)
        cols[f"reg_{rg}"] = (df["region"] == rg).to_numpy(float)

    names = list(cols.keys())
    X = np.column_stack([cols[k] for k in names])
    return X, names


def build_cohortB_features(df: pd.DataFrame, include_explant: bool = True) -> tuple[np.ndarray, list[str]]:
    """Baseline + donor + (optional) explant pathology features for Cohort B."""
    cols = {}
    cols["age_y"] = df["age"].fillna(63.0).to_numpy(float)
    cols["female"] = df["female"].fillna(0).to_numpy(float)
    cols["hgt_cm"] = df["hgt_cm"].fillna(172.7).to_numpy(float)
    cols["bmi"] = df["bmi"].fillna(28.9).to_numpy(float)
    cols["meld_tx"] = df["meld_lab_tx"].fillna(14.0).clip(6, 40).to_numpy(float)
    cols["log_wait_d"] = np.log1p(df["wait_days"].fillna(218.0).clip(0, 3650).to_numpy(float))
    cols["diabetes"] = df["diabetes"].fillna(0).to_numpy(float)
    cols["func_imp"] = (df["func"] == "Impaired").to_numpy(float)
    cols["prior_tx"] = df["prior_tx"].fillna(0).to_numpy(float)
    # Linked Pre-LT Tumor markers from Cohort A overlap
    afp = df["afp_exc"].to_numpy(float) if "afp_exc" in df.columns else np.full(len(df), np.nan)
    cols["afp_missing"] = np.isnan(afp).astype(float)
    cols["log_afp"] = np.log1p(np.where(np.isnan(afp), 6.0, np.clip(afp, 0, 50000)))
    # Donor & procurement
    cols["donor_age"] = df["donor_age"].fillna(46.0).clip(12, 90).to_numpy(float)
    cols["dcd"] = df["dcd"].fillna(0).to_numpy(float)
    cols["living"] = df["living"].fillna(0).to_numpy(float)
    cols["cit_h"] = df["cit_h"].fillna(6.0).clip(0, 30).to_numpy(float)
    cols["log_dist_nm"] = np.log1p(df["distance_nm"].fillna(85.0).clip(0, 3000).to_numpy(float))
    cols["local_share"] = df["local"].fillna(0).to_numpy(float)
    # Explant pathology (when present)
    if include_explant:
        exp_avail = (df["explant_matched"] == 1).to_numpy(float)
        cols["explant_avail"] = exp_avail
        cols["explant_max_cm"] = np.where(df["explant_max_cm"].isna(), 2.0, df["explant_max_cm"].clip(0, 20).to_numpy(float))
        cols["explant_tum_num"] = np.where(df["explant_n_tum"].isna(), 1.0, df["explant_n_tum"].clip(0, 15).to_numpy(float))
        cols["explant_beyond_milan"] = np.where(df["explant_beyond_milan"].isna(), 0.0, df["explant_beyond_milan"].to_numpy(float))
        cols["vasc_micro"] = (df["explant_vasc_inv"] == "Microvascular").to_numpy(float)
        cols["vasc_macro"] = (df["explant_vasc_inv"] == "Macrovascular").to_numpy(float)
        cols["diff_poor"] = (df["explant_diff"] == "Poor").to_numpy(float)
        cols["complete_nec"] = (df["explant_diff"] == "Complete Tumor Necrosis").to_numpy(float)
    # Eras & equity axes
    for er in ["MMaT-3", "AC", "MELD3.0"]:
        cols[f"era_{er}"] = (df["era"] == er).to_numpy(float)
    for r in ["Hispanic", "Black", "Asian", "Other"]:
        cols[f"eth_{r}"] = (df["eth"] == r).to_numpy(float)
    for p4 in ["Medicaid", "Medicare", "Other public"]:
        cols[f"pay_{p4}"] = (df["payer4"] == p4).to_numpy(float)
    cols["unemployed"] = (df["employed"] == "Not employed").to_numpy(float)
    cols["hs_or_less"] = (df["educ_bin"] == "High school or less").to_numpy(float)
    cols["noncit"] = (df["citizen"] == "Non-US citizen").to_numpy(float)
    for rg in range(1, 12):
        if rg == 4:
            continue
        cols[f"reg_{rg}"] = (df["region"] == rg).to_numpy(float)

    names = list(cols.keys())
    X = np.column_stack([cols[k] for k in names])
    return X, names


# --------------------------------------------------------------------------- Main Execution
def main():
    t0 = time.time()
    print("Loading March 31, 2026 STAR Cohort A & B parquets ...", flush=True)
    A = pd.read_parquet(DATA_DIR / "cohortA_waitlist_all.parquet")
    B = pd.read_parquet(DATA_DIR / "cohortB_recipients_all.parquet")

    Ah = A[A["hcc"] == 1].reset_index(drop=True)
    Bh = B[(B["hcc"] == 1) & B["os_y"].notna() & B["gf_y"].notna()].reset_index(drop=True)
    # Link baseline AFP onto Cohort B via PT_CODE
    afp_map = Ah.drop_duplicates("PT_CODE").set_index("PT_CODE")[["afp_exc"]]
    Bh = Bh.join(afp_map, on="pt_code")

    # =========================================================================
    # ARM 1: WAITLIST ACCESS & DROPOUT (Cohort A, n = 24,749 HCC)
    # =========================================================================
    print(f"\n[Arm 1] Waitlist Competing-Risks Training on {DEVICE} (n = {len(Ah):,}) ...", flush=True)
    XA_raw, names_A = build_cohortA_features(Ah)
    XA_std, mean_A, scale_A = build_standardizer(XA_raw)
    edges_A = np.array([0.0, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50])  # 6 bins -> 1.5y (18m)
    # Remap Cohort A raw event {1:DDLT->1, 3:Death/Det->2, 2/4:LDLT/Other->3, 0->0}
    ev_map_A = {1: 1, 3: 2, 2: 3, 4: 3}
    ev_std_A = Ah["event"].map(lambda v: ev_map_A.get(int(v), 0)).to_numpy(dtype=np.int64)
    Ah_train = Ah.copy()
    Ah_train["ev_cr"] = ev_std_A

    # 1A. Temporal validation: Train pre-MELD 3.0 (2015-Jul 12, 2023), Test mature MELD 3.0 (listed <= Mar 31, 2025 for >=1y potential f/u)
    is_m3_A = (Ah["list_era"] == "MELD3.0").to_numpy()
    m_tr_A = ~is_m3_A
    mat1y_A = (pd.to_datetime(Ah["list_date"]) <= pd.Timestamp("2025-03-31")).to_numpy()
    m_te_A = is_m3_A & mat1y_A
    tr_mu_A, tr_sc_A = XA_raw[m_tr_A].mean(0), np.where(XA_raw[m_tr_A].std(0) < 1e-6, 1.0, XA_raw[m_tr_A].std(0))
    XA_tr_z = ((XA_raw[m_tr_A] - tr_mu_A) / tr_sc_A).astype(np.float32)
    XA_te_z = ((XA_raw[m_te_A] - tr_mu_A) / tr_sc_A).astype(np.float32)

    mod_A_temp = train_mps_model(XA_tr_z, Ah_train.loc[m_tr_A], "time_y", "ev_cr", edges_A, {1: 1, 2: 2, 3: 3}, epochs=28, verbose=True)
    cifs_A_te = predict_cifs(mod_A_temp, XA_te_z)
    t_A_te = Ah_train.loc[m_te_A, "time_y"].to_numpy(float)
    e_A_te = Ah_train.loc[m_te_A, "ev_cr"].to_numpy(int)

    eval_A_ddlt_12m = ipcw_eval_horizon(t_A_te, e_A_te, cifs_A_te[:, 0, 3], 1, 1.0)
    eval_A_det_12m = ipcw_eval_horizon(t_A_te, e_A_te, cifs_A_te[:, 1, 3], 2, 1.0)
    cidx_A_ddlt = float(concordance_index(t_A_te, -cifs_A_te[:, 0, 3], (e_A_te == 1).astype(int)))
    cidx_A_det = float(concordance_index(t_A_te, -cifs_A_te[:, 1, 3], (e_A_te == 2).astype(int)))

    # 1B. 5-Fold Stratified CV on Full Cohort A
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_A_cifs = np.zeros((len(Ah), 3, 6), dtype=np.float64)
    cv_cidx_ddlt, cv_cidx_det = [], []
    for fold, (itr, ite) in enumerate(skf.split(XA_std, ev_std_A), 1):
        mu_f, sc_f = XA_raw[itr].mean(0), np.where(XA_raw[itr].std(0) < 1e-6, 1.0, XA_raw[itr].std(0))
        m_f = train_mps_model(((XA_raw[itr] - mu_f) / sc_f).astype(np.float32), Ah_train.iloc[itr], "time_y", "ev_cr", edges_A, {1: 1, 2: 2, 3: 3}, epochs=24)
        c_f = predict_cifs(m_f, ((XA_raw[ite] - mu_f) / sc_f).astype(np.float32))
        oof_A_cifs[ite] = c_f
        cv_cidx_ddlt.append(float(concordance_index(Ah_train.iloc[ite]["time_y"], -c_f[:, 0, 3], (ev_std_A[ite] == 1).astype(int))))
        cv_cidx_det.append(float(concordance_index(Ah_train.iloc[ite]["time_y"], -c_f[:, 1, 3], (ev_std_A[ite] == 2).astype(int))))
    print(f"  [Arm 1 CV] DDLT C-index = {np.mean(cv_cidx_ddlt):.4f}±{np.std(cv_cidx_ddlt):.4f} | Waitlist Death/Det C-index = {np.mean(cv_cidx_det):.4f}±{np.std(cv_cidx_det):.4f}", flush=True)

    eval_A_oof_ddlt_12m = ipcw_eval_horizon(Ah.loc[mat1y_A, "time_y"].to_numpy(float), ev_std_A[mat1y_A], oof_A_cifs[mat1y_A, 0, 3], 1, 1.0)
    eval_A_oof_det_12m = ipcw_eval_horizon(Ah.loc[mat1y_A, "time_y"].to_numpy(float), ev_std_A[mat1y_A], oof_A_cifs[mat1y_A, 1, 3], 2, 1.0)
    strat_A_det = km_stratify_curves(Ah["time_y"].to_numpy(float), ev_std_A, oof_A_cifs[:, 1, 3], 1.5, target_event=2)
    strat_A_ddlt = km_stratify_curves(Ah["time_y"].to_numpy(float), ev_std_A, oof_A_cifs[:, 0, 3], 1.5, target_event=1)

    # GBDT benchmark for 12m Waitlist Death/Deterioration on identical mature temporal split
    inf_det = mat1y_A & ((Ah["time_y"].to_numpy(float) >= 1.0) | (ev_std_A != 0))
    y_det_12 = ((Ah["time_y"].to_numpy(float)[inf_det] <= 1.0) & (ev_std_A[inf_det] == 2)).astype(int)
    km_cA = KaplanMeierFitter().fit(Ah.loc[mat1y_A, "time_y"].to_numpy(float), event_observed=(ev_std_A[mat1y_A] == 0).astype(int))
    w_det_12 = 1.0 / np.clip(km_cA.predict(np.maximum(np.minimum(Ah["time_y"].to_numpy(float)[inf_det], 1.0) - 1e-4, 0)).to_numpy(float), 0.15, 1.0)
    gb_tr = ~is_m3_A[inf_det]
    gbdt_A_det = compute_gbdt_benchmarks(XA_raw[inf_det][gb_tr], y_det_12[gb_tr], w_det_12[gb_tr], XA_raw[inf_det][~gb_tr], y_det_12[~gb_tr], w_det_12[~gb_tr], names_A)
    print(f"  [Arm 1 GBDT Temp Holdout Det 12m] LGB AUC={gbdt_A_det['lgb_auc']} XGB AUC={gbdt_A_det['xgb_auc']} vs MPS DeepLogHaz-CR AUROC={eval_A_det_12m['auroc']}", flush=True)

    # Final Export Model Arm 1 trained on ALL 24,749 HCC candidates
    mod_A_full = train_mps_model(XA_std, Ah_train, "time_y", "ev_cr", edges_A, {1: 1, 2: 2, 3: 3}, epochs=32, verbose=True)

    # =========================================================================
    # ARM 2A: POST-TRANSPLANT OVERALL & MALIGNANCY MORTALITY (Cohort B, n = 22,045)
    # =========================================================================
    print(f"\n[Arm 2A] Post-Transplant Mortality Competing-Risks Training on {DEVICE} (n = {len(Bh):,}) ...", flush=True)
    XB_raw, names_B = build_cohortB_features(Bh, include_explant=True)
    XB_std, mean_B, scale_B = build_standardizer(XB_raw)
    edges_B = np.arange(0.0, 5.5, 0.5)
    ev_os_B = Bh["cancer_death_event"].to_numpy(dtype=np.int64)
    Bh_os = Bh.copy()
    Bh_os["ev_os"] = ev_os_B

    # Mature >=2y cohort (tx_date <= 2024-03-31) for 2y temporal eval, and >=5y cohort (tx_date <= 2021-03-31) for 5y OOF eval
    tx_dt = pd.to_datetime(Bh["tx_date"])
    mat2y_B = (tx_dt <= pd.Timestamp("2024-03-31")).to_numpy()
    mat5y_B = (tx_dt <= pd.Timestamp("2021-03-31")).to_numpy()
    is_post2020 = (Bh["tx_year"] >= 2020).to_numpy()
    te2y_mask = is_post2020 & mat2y_B

    mu_btr, sc_btr = XB_raw[~is_post2020].mean(0), np.where(XB_raw[~is_post2020].std(0) < 1e-6, 1.0, XB_raw[~is_post2020].std(0))
    mod_Bos_temp = train_mps_model(((XB_raw[~is_post2020] - mu_btr) / sc_btr).astype(np.float32), Bh_os.loc[~is_post2020], "os_y", "ev_os", edges_B, {1: 1, 2: 2}, epochs=26, verbose=True)
    cifs_Bos_te = predict_cifs(mod_Bos_temp, ((XB_raw[te2y_mask] - mu_btr) / sc_btr).astype(np.float32))
    risk_os_te_2y = cifs_Bos_te[:, 0, 3] + cifs_Bos_te[:, 1, 3]
    ev_death_te = (ev_os_B[te2y_mask] > 0).astype(int)
    t_os_te = Bh["os_y"].to_numpy(float)[te2y_mask]
    eval_Bos_temp_2y = ipcw_eval_horizon(t_os_te, ev_death_te, risk_os_te_2y, 1, 2.0)
    cidx_Bos_temp = float(concordance_index(t_os_te, -risk_os_te_2y, ev_death_te))

    # 5-Fold CV Full Cohort B OS & Malignancy Death
    oof_Bos_cifs = np.zeros((len(Bh), 2, 10), dtype=np.float64)
    cv_cidx_os, cv_cidx_mal = [], []
    for fold, (itr, ite) in enumerate(skf.split(XB_std, ev_os_B), 1):
        mu_f, sc_f = XB_raw[itr].mean(0), np.where(XB_raw[itr].std(0) < 1e-6, 1.0, XB_raw[itr].std(0))
        m_f = train_mps_model(((XB_raw[itr] - mu_f) / sc_f).astype(np.float32), Bh_os.iloc[itr], "os_y", "ev_os", edges_B, {1: 1, 2: 2}, epochs=22)
        c_f = predict_cifs(m_f, ((XB_raw[ite] - mu_f) / sc_f).astype(np.float32))
        oof_Bos_cifs[ite] = c_f
        cv_cidx_os.append(float(concordance_index(Bh["os_y"].iloc[ite], -(c_f[:, 0, 9] + c_f[:, 1, 9]), (ev_os_B[ite] > 0).astype(int))))
        cv_cidx_mal.append(float(concordance_index(Bh["os_y"].iloc[ite], -c_f[:, 0, 9], (ev_os_B[ite] == 1).astype(int))))
    print(f"  [Arm 2A CV] OS C-index = {np.mean(cv_cidx_os):.4f}±{np.std(cv_cidx_os):.4f} | Malignancy-Death C-index = {np.mean(cv_cidx_mal):.4f}±{np.std(cv_cidx_mal):.4f}", flush=True)

    eval_Bos_oof_5y = ipcw_eval_horizon(Bh.loc[mat5y_B, "os_y"].to_numpy(float), (ev_os_B[mat5y_B] > 0).astype(int), oof_Bos_cifs[mat5y_B, 0, 9] + oof_Bos_cifs[mat5y_B, 1, 9], 1, 5.0)
    eval_Bmal_oof_5y = ipcw_eval_horizon(Bh.loc[mat5y_B, "os_y"].to_numpy(float), ev_os_B[mat5y_B], oof_Bos_cifs[mat5y_B, 0, 9], 1, 5.0)
    strat_Bos = km_stratify_curves(Bh["os_y"].to_numpy(float), ev_os_B, oof_Bos_cifs[:, 0, 9] + oof_Bos_cifs[:, 1, 9], 5.0, target_event=None)

    # Zero-censoring-leakage GBDT benchmark on >=5y mature cohort (mat5y_B)
    inf_os5 = mat5y_B & ((Bh["os_y"].to_numpy(float) >= 5.0) | (ev_os_B > 0))
    y_os5 = ((Bh["os_y"].to_numpy(float)[inf_os5] <= 5.0) & (ev_os_B[inf_os5] > 0)).astype(int)
    km_cB = KaplanMeierFitter().fit(Bh.loc[mat5y_B, "os_y"].to_numpy(float), event_observed=(ev_os_B[mat5y_B] == 0).astype(int))
    w_os5 = 1.0 / np.clip(km_cB.predict(np.maximum(np.minimum(Bh["os_y"].to_numpy(float)[inf_os5], 5.0) - 1e-4, 0)).to_numpy(float), 0.15, 1.0)
    gbdt_Bos_5y = compute_gbdt_benchmarks(XB_raw[inf_os5][0::2], y_os5[0::2], w_os5[0::2], XB_raw[inf_os5][1::2], y_os5[1::2], w_os5[1::2], names_B)
    print(f"  [Arm 2A GBDT Mature >=5y OS] LGB AUC={gbdt_Bos_5y['lgb_auc']} XGB AUC={gbdt_Bos_5y['xgb_auc']} vs MPS DeepLogHaz-CR 5y OOF AUROC={eval_Bos_oof_5y['auroc']}", flush=True)

    mod_Bos_full = train_mps_model(XB_std, Bh_os, "os_y", "ev_os", edges_B, {1: 1, 2: 2}, epochs=28, verbose=True)

    # =========================================================================
    # ARM 2B: POST-TRANSPLANT HCC RECURRENCE (Malignancy Surveillance, n = 20,367)
    # =========================================================================
    Bh_mal = Bh[Bh["n_malig_forms"] > 0].reset_index(drop=True)
    print(f"\n[Arm 2B] Post-Transplant HCC Recurrence Training on {DEVICE} (n = {len(Bh_mal):,}) ...", flush=True)
    XR_raw, names_R = build_cohortB_features(Bh_mal, include_explant=True)
    XR_std, mean_R, scale_R = build_standardizer(XR_raw)
    ev_rec_R = Bh_mal["recur_e"].to_numpy(dtype=np.int64)
    Bh_rec = Bh_mal.copy()
    Bh_rec["ev_rec"] = ev_rec_R
    mat5y_R = (pd.to_datetime(Bh_mal["tx_date"]) <= pd.Timestamp("2021-03-31")).to_numpy()

    oof_R_cifs = np.zeros((len(Bh_mal), 2, 10), dtype=np.float64)
    cv_cidx_rec, cv_cidx_rec_exp = [], []
    exp_flag = (Bh_mal["explant_matched"] == 1).to_numpy()
    for fold, (itr, ite) in enumerate(skf.split(XR_std, ev_rec_R), 1):
        mu_f, sc_f = XR_raw[itr].mean(0), np.where(XR_raw[itr].std(0) < 1e-6, 1.0, XR_raw[itr].std(0))
        m_f = train_mps_model(((XR_raw[itr] - mu_f) / sc_f).astype(np.float32), Bh_rec.iloc[itr], "recur_y", "ev_rec", edges_B, {1: 1, 2: 2}, epochs=24)
        c_f = predict_cifs(m_f, ((XR_raw[ite] - mu_f) / sc_f).astype(np.float32))
        oof_R_cifs[ite] = c_f
        cv_cidx_rec.append(float(concordance_index(Bh_mal["recur_y"].iloc[ite], -c_f[:, 0, 9], (ev_rec_R[ite] == 1).astype(int))))
        em_te = exp_flag[ite]
        cv_cidx_rec_exp.append(float(concordance_index(Bh_mal["recur_y"].iloc[ite][em_te], -c_f[em_te, 0, 9], (ev_rec_R[ite][em_te] == 1).astype(int))))
    print(f"  [Arm 2B CV] Recurrence C-index (All n={len(Bh_mal):,}) = {np.mean(cv_cidx_rec):.4f}±{np.std(cv_cidx_rec):.4f} | Explant-linked C-index = {np.mean(cv_cidx_rec_exp):.4f}±{np.std(cv_cidx_rec_exp):.4f}", flush=True)

    eval_R_oof_5y = ipcw_eval_horizon(Bh_mal.loc[mat5y_R, "recur_y"].to_numpy(float), ev_rec_R[mat5y_R], oof_R_cifs[mat5y_R, 0, 9], 1, 5.0)
    strat_R_tertiles = km_stratify_curves(Bh_mal["recur_y"].to_numpy(float), ev_rec_R, oof_R_cifs[:, 0, 9], 5.0, quantiles=(0.50, 0.85), target_event=1)

    inf_r5 = mat5y_R & ((Bh_mal["recur_y"].to_numpy(float) >= 5.0) | (ev_rec_R != 0))
    y_r5 = ((Bh_mal["recur_y"].to_numpy(float)[inf_r5] <= 5.0) & (ev_rec_R[inf_r5] == 1)).astype(int)
    km_cR = KaplanMeierFitter().fit(Bh_mal.loc[mat5y_R, "recur_y"].to_numpy(float), event_observed=(ev_rec_R[mat5y_R] == 0).astype(int))
    w_r5 = 1.0 / np.clip(km_cR.predict(np.maximum(np.minimum(Bh_mal["recur_y"].to_numpy(float)[inf_r5], 5.0) - 1e-4, 0)).to_numpy(float), 0.15, 1.0)
    gbdt_R_5y = compute_gbdt_benchmarks(XR_raw[inf_r5][0::2], y_r5[0::2], w_r5[0::2], XR_raw[inf_r5][1::2], y_r5[1::2], w_r5[1::2], names_R)
    print(f"  [Arm 2B GBDT Mature >=5y Recurrence] LGB AUC={gbdt_R_5y['lgb_auc']} XGB AUC={gbdt_R_5y['xgb_auc']} vs MPS DeepLogHaz-CR 5y AUROC={eval_R_oof_5y['auroc']}", flush=True)

    mod_R_full = train_mps_model(XR_std, Bh_rec, "recur_y", "ev_rec", edges_B, {1: 1, 2: 2}, epochs=30, verbose=True)

    # =========================================================================
    # Bundle Zero-PHI Model Weights & Validation Telemetry
    # =========================================================================
    bundle = {
        "metadata": {
            "version": "1.0.0",
            "data_source": "UNOS/OPTN STAR March 31, 2026 Release (Oct 8, 2015 - Dec 31, 2025; follow-up to Mar 31, 2026)",
            "training_device": str(DEVICE),
            "zero_phi_notice": "Contains strictly aggregate cohort parameters, neural backbone weights, and validation summaries; zero individual-level STAR records.",
            "cohortA_n": int(len(Ah)),
            "cohortB_n": int(len(Bh)),
            "cohortB_malig_n": int(len(Bh_mal)),
            "cohortB_explant_n": int((Bh["explant_matched"] == 1).sum()),
            "authors": "Kim S, Park S, Eom TP, Song J, Ku H, Jo C, Lee S, Kim M, Kim HW, Choi A, Kim H, Ku S, Lee D, Park J, Moon HH",
        },
        "waitlist": {
            "edges_years": [round(float(v), 2) for v in edges_A],
            "cause_labels": ["Stay waiting", "DDLT (Deceased-Donor LT)", "Waitlist Death / Deterioration", "LDLT / Other Removal"],
            "model": export_model_weights(mod_A_full, names_A, mean_A, scale_A),
            "validation": {
                "cv5_cindex_ddlt": [round(float(np.mean(cv_cidx_ddlt)), 4), round(float(np.std(cv_cidx_ddlt)), 4)],
                "cv5_cindex_death_det": [round(float(np.mean(cv_cidx_det)), 4), round(float(np.std(cv_cidx_det)), 4)],
                "temporal_meld30_cindex_ddlt": round(cidx_A_ddlt, 4),
                "temporal_meld30_cindex_death_det": round(cidx_A_det, 4),
                "temporal_meld30_ddlt_12m": eval_A_ddlt_12m,
                "temporal_meld30_death_det_12m": eval_A_det_12m,
                "oof_ddlt_12m": eval_A_oof_ddlt_12m,
                "oof_death_det_12m": eval_A_oof_det_12m,
                "gbdt_benchmark_det_12m": gbdt_A_det,
                "stratification_dropout": strat_A_det,
                "stratification_ddlt": strat_A_ddlt,
            },
        },
        "post_os": {
            "edges_years": [round(float(v), 2) for v in edges_B],
            "cause_labels": ["Alive", "HCC Malignancy Death", "Non-Malignancy Death"],
            "unknown_cod_upper_factor": round(float((Bh["cancer_death_event"].eq(1).sum() + Bh["cod_group"].eq("Unknown").sum()) / max(Bh["cancer_death_event"].eq(1).sum(), 1)), 3),
            "model": export_model_weights(mod_Bos_full, names_B, mean_B, scale_B),
            "validation": {
                "cv5_cindex_os": [round(float(np.mean(cv_cidx_os)), 4), round(float(np.std(cv_cidx_os)), 4)],
                "cv5_cindex_malig_death": [round(float(np.mean(cv_cidx_mal)), 4), round(float(np.std(cv_cidx_mal)), 4)],
                "temporal_2020plus_cindex_os": round(cidx_Bos_temp, 4),
                "temporal_2020plus_os_2y": eval_Bos_temp_2y,
                "oof_os_5y": eval_Bos_oof_5y,
                "oof_malig_death_5y": eval_Bmal_oof_5y,
                "gbdt_benchmark_os_5y": gbdt_Bos_5y,
                "stratification_os": strat_Bos,
            },
        },
        "post_recur": {
            "edges_years": [round(float(v), 2) for v in edges_B],
            "cause_labels": ["Recurrence-Free Alive", "HCC Recurrence", "Death without Recurrence"],
            "model": export_model_weights(mod_R_full, names_R, mean_R, scale_R),
            "validation": {
                "cv5_cindex_recur_all": [round(float(np.mean(cv_cidx_rec)), 4), round(float(np.std(cv_cidx_rec)), 4)],
                "cv5_cindex_recur_explant": [round(float(np.mean(cv_cidx_rec_exp)), 4), round(float(np.std(cv_cidx_rec_exp)), 4)],
                "oof_recur_5y": eval_R_oof_5y,
                "gbdt_benchmark_recur_5y": gbdt_R_5y,
                "stratification_recur": strat_R_tertiles,
            },
        },
    }

    OUT_JSON.write_text(json.dumps(bundle, separators=(",", ":")))
    OUT_JS.write_text("window.HCC_MODEL_BUNDLE = " + json.dumps(bundle, separators=(",", ":")) + ";\n")
    print(f"\nExported zero-PHI bundles in {time.time() - t0:.1f}s -> {OUT_JSON} ({OUT_JSON.stat().st_size//1024} KB), {OUT_JS} ({OUT_JS.stat().st_size//1024} KB)", flush=True)


if __name__ == "__main__":
    main()
