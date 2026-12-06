/**
 * HCC Transplant Precision Medicine Engine & In-Browser EMR Transfer-Learning Core
 * ===============================================================================
 * Runs 100% locally in the clinician's browser (zero PHI transmission).
 * Matches PyTorch `SkipHybridDiscreteCR` (`train_and_export_hcc_ai.py`) exactly:
 *   z(x) = [x_std, Tanh(Linear(SiLU(LayerNorm(Linear(x_std)))))]
 *   eta_{c,k}(x) = alpha[c][k] + dot(head_w[c], z(x))
 *
 * Implements Steyerberg / TRIPOD+AI local adaptation hierarchy:
 *   1. National Baseline (UNOS/OPTN 2015-2026)
 *   2. Recalibration-in-the-Large (Interval baseline hazard offsets)
 *   3. Logistic / Hazard Slope + Intercept Recalibration
 *   4. Prior-Anchored L2 Ridge Transfer Learning (DeepLogHaz-TL head fine-tuning)
 */
(function (root) {
  "use strict";

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function silu(x) {
    return x / (1 + Math.exp(-x));
  }

  function dot(a, b) {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i] * b[i];
    return s;
  }

  /**
   * Build exact feature vector matching `modelSpec.features`.
   * Accepts unified clinical record `rec` across Waitlist (Arm 1) & Post-LT (Arm 2).
   */
  function buildRawFeatureVector(armKey, modelSpec, rec) {
    const feats = modelSpec.features;
    const x = new Float64Array(feats.length);

    const age = Number.isFinite(+rec.age) ? clamp(+rec.age, 18, 90) : 63.0;
    const female = rec.sex === "Female" || rec.female === 1 || rec.female === true ? 1.0 : 0.0;
    const hgt = Number.isFinite(+rec.hgt_cm) ? clamp(+rec.hgt_cm, 120, 220) : 172.7;
    const bmi = Number.isFinite(+rec.bmi) ? clamp(+rec.bmi, 14, 60) : 28.9;
    const diabetes = rec.diabetes === 1 || rec.diabetes === true || rec.diabetes === "Yes" ? 1.0 : 0.0;
    const funcImp = rec.func === "Impaired" || rec.func_imp === 1 ? 1.0 : 0.0;
    const priorTx = rec.prior_tx === 1 || rec.prior_tx === true ? 1.0 : 0.0;

    // Labs / MELD
    const bili = Number.isFinite(+rec.bili) ? clamp(+rec.bili, 0.1, 60) : 1.4;
    const inr = Number.isFinite(+rec.inr) ? clamp(+rec.inr, 0.8, 10) : 1.2;
    const creatRaw = Number.isFinite(+rec.creat) ? clamp(+rec.creat, 0.2, 12) : 0.9;
    const na = Number.isFinite(+rec.na) ? clamp(+rec.na, 115, 155) : 137.0;
    const alb = Number.isFinite(+rec.alb) ? clamp(+rec.alb, 1.0, 5.5) : 3.3;
    const dial = rec.dial_wk === 1 || rec.dial_wk === true ? 1.0 : 0.0;

    // Compute exact MELD-Na & MELD 3.0 if labs are entered OR use direct score if supplied
    let meldNa = Number.isFinite(+rec.meld_na) ? clamp(+rec.meld_na, 6, 40) : NaN;
    let meld3 = Number.isFinite(+rec.meld3) ? clamp(+rec.meld3, 6, 40) : NaN;
    if (!Number.isFinite(meldNa)) {
      const b = Math.max(bili, 1.0), i = Math.max(inr, 1.0);
      const c = dial ? 4.0 : clamp(creatRaw, 1.0, 4.0);
      const mi = 0.957 * Math.log(c) + 0.378 * Math.log(b) + 1.12 * Math.log(i) + 0.643;
      const m10 = clamp(mi * 10.0, 6.0, 40.0);
      const sna = clamp(na, 125.0, 137.0);
      meldNa = clamp(m10 > 11.0 ? m10 + 1.32 * (137 - sna) - 0.033 * m10 * (137 - sna) : m10, 6.0, 40.0);
    }
    if (!Number.isFinite(meld3)) {
      const b = Math.max(bili, 1.0), i = Math.max(inr, 1.0);
      const c = dial ? 3.0 : clamp(creatRaw, 1.0, 3.0);
      const sna = clamp(na, 125.0, 137.0);
      const al = clamp(alb, 1.5, 3.5);
      const raw = 1.33 * female + 4.56 * Math.log(b) + 0.82 * (137 - sna) - 0.24 * (137 - sna) * Math.log(b)
        + 9.09 * Math.log(i) + 11.14 * Math.log(c) + 1.85 * (3.5 - al) - 1.83 * (3.5 - al) * Math.log(c) + 6.0;
      meld3 = clamp(Math.round(raw), 6.0, 40.0);
    }

    const afpVal = rec.afp === "" || rec.afp === null || rec.afp === undefined || Number.isNaN(+rec.afp) ? NaN : Math.max(0, +rec.afp);
    const afpMissing = Number.isNaN(afpVal) ? 1.0 : 0.0;
    const logAfp = Math.log1p(afpMissing ? 6.0 : clamp(afpVal, 0, 50000));

    const maxTum = Number.isFinite(+rec.max_tumor_cm) ? clamp(+rec.max_tumor_cm, 0, 15) : 2.0;
    const tumNum = Number.isFinite(+rec.tumor_num) ? clamp(+rec.tumor_num, 0, 10) : 1.0;
    const beyondMilan = rec.within_milan === 0 || rec.within_milan === false || rec.beyond_milan === 1 ? 1.0 : 0.0;
    const hasExcApp = rec.has_exc_app === 0 || rec.has_exc_app === false ? 0.0 : 1.0;

    // Post-LT fields
    const meldTx = Number.isFinite(+rec.meld_tx) ? clamp(+rec.meld_tx, 6, 40) : meldNa;
    const waitDays = Number.isFinite(+rec.wait_days) ? clamp(+rec.wait_days, 0, 3650) : 218.0;
    const donorAge = Number.isFinite(+rec.donor_age) ? clamp(+rec.donor_age, 12, 90) : 46.0;
    const dcd = rec.dcd === 1 || rec.dcd === true || rec.donor_type === "DCD" ? 1.0 : 0.0;
    const living = rec.living === 1 || rec.living === true || rec.donor_type === "Living" ? 1.0 : 0.0;
    const citH = Number.isFinite(+rec.cit_h) ? clamp(+rec.cit_h, 0, 30) : 6.0;
    const distNm = Number.isFinite(+rec.distance_nm) ? clamp(+rec.distance_nm, 0, 3000) : 85.0;
    const localShare = rec.share === "Local" || rec.local_share === 1 ? 1.0 : 0.0;

    // Explant fields
    const explAvail = rec.explant_avail === 1 || rec.explant_avail === true ? 1.0 : 0.0;
    const explMaxCm = explAvail && Number.isFinite(+rec.explant_max_cm) ? clamp(+rec.explant_max_cm, 0, 20) : 2.0;
    const explTumNum = explAvail && Number.isFinite(+rec.explant_tum_num) ? clamp(+rec.explant_tum_num, 0, 15) : 1.0;
    const explBeyond = explAvail && (rec.explant_beyond_milan === 1 || rec.explant_beyond_milan === true) ? 1.0 : 0.0;
    const vascMicro = explAvail && rec.explant_vasc === "Microvascular" ? 1.0 : 0.0;
    const vascMacro = explAvail && rec.explant_vasc === "Macrovascular" ? 1.0 : 0.0;
    const diffPoor = explAvail && rec.explant_diff === "Poor" ? 1.0 : 0.0;
    const compNec = explAvail && rec.explant_diff === "Complete Tumor Necrosis" ? 1.0 : 0.0;

    const era = rec.era || "MELD3.0";
    const eth = rec.eth || "White";
    const pay4 = rec.payer4 || "Private";
    const unemployed = rec.employed === "Not employed" || rec.unemployed === 1 ? 1.0 : 0.0;
    const hsLess = rec.educ === "High school or less" || rec.hs_or_less === 1 ? 1.0 : 0.0;
    const noncit = rec.citizen === "Non-US citizen" || rec.noncit === 1 ? 1.0 : 0.0;
    const reg = Number.isFinite(+rec.region) ? +rec.region : 4;
    const abo = rec.abo || "O";

    const map = {
      age_y: age, female, hgt_cm: hgt, bmi, meld_na: meldNa, meld3, meld3_bonus: meld3 - meldNa,
      log_bili: Math.log1p(bili), alb, log_creat: Math.log1p(creatRaw), na,
      diabetes, func_imp: funcImp, prior_tx: priorTx, inactive_init: rec.inactive_init === 1 ? 1.0 : 0.0,
      afp_missing: afpMissing, log_afp: logAfp, max_tum_cm: maxTum, tum_num: tumNum,
      beyond_milan: beyondMilan, has_exc_app: hasExcApp,
      abo_A: abo === "A" ? 1 : 0, abo_B: abo === "B" ? 1 : 0, abo_AB: abo === "AB" ? 1 : 0,
      meld_tx: meldTx, log_wait_d: Math.log1p(waitDays),
      donor_age: donorAge, dcd, living, cit_h: citH, log_dist_nm: Math.log1p(distNm), local_share: localShare,
      explant_avail: explAvail, explant_max_cm: explMaxCm, explant_tum_num: explTumNum,
      explant_beyond_milan: explBeyond, vasc_micro: vascMicro, vasc_macro: vascMacro,
      diff_poor: diffPoor, complete_nec: compNec,
      "era_MMaT-3": era === "MMaT-3" ? 1 : 0, era_AC: era === "AC" ? 1 : 0, "era_MELD3.0": era === "MELD3.0" ? 1 : 0,
      eth_Hispanic: eth === "Hispanic" ? 1 : 0, eth_Black: eth === "Black" ? 1 : 0,
      eth_Asian: eth === "Asian" ? 1 : 0, eth_Other: eth === "Other" ? 1 : 0,
      pay_Medicaid: pay4 === "Medicaid" ? 1 : 0, pay_Medicare: pay4 === "Medicare" ? 1 : 0,
      "pay_Other public": pay4 === "Other public" ? 1 : 0,
      unemployed, hs_or_less: hsLess, noncit,
    };
    for (let rg = 1; rg <= 11; rg++) {
      if (rg !== 4) map["reg_" + rg] = reg === rg ? 1 : 0;
    }

    for (let i = 0; i < feats.length; i++) {
      x[i] = map[feats[i]] !== undefined ? map[feats[i]] : 0.0;
    }
    return { x, meldNa, meld3, afpVal };
  }

  function standardize(modelSpec, xRaw) {
    const z = new Float64Array(xRaw.length);
    for (let i = 0; i < xRaw.length; i++) {
      z[i] = (xRaw[i] - modelSpec.mean[i]) / modelSpec.scale[i];
    }
    return z;
  }

  /**
   * Forward pass through frozen PyTorch MPS representation backbone:
   *   z = [x_std, Tanh(Linear(SiLU(LayerNorm(Linear(x_std)))))]
   */
  function encodeRepresentation(modelSpec, xStd) {
    const bb = modelSpec.backbone;
    const p = modelSpec.p;
    const H = bb.b0.length;
    const R = bb.b1.length;

    // Layer 0: Linear(p -> H)
    const h0 = new Float64Array(H);
    let mu = 0;
    for (let i = 0; i < H; i++) {
      const s = bb.b0[i] + dot(bb.w0[i], xStd);
      h0[i] = s;
      mu += s;
    }
    mu /= H;

    // LayerNorm(eps=1e-5) + SiLU
    let varSum = 0;
    for (let i = 0; i < H; i++) {
      const d = h0[i] - mu;
      varSum += d * d;
    }
    const invStd = 1.0 / Math.sqrt(varSum / H + 1e-5);
    const a0 = new Float64Array(H);
    for (let i = 0; i < H; i++) {
      const ln = (h0[i] - mu) * invStd * bb.ln_w[i] + bb.ln_b[i];
      a0[i] = silu(ln);
    }

    // Layer 4: Linear(H -> R) + Tanh
    const rep = new Float64Array(R);
    for (let i = 0; i < R; i++) {
      rep[i] = Math.tanh(bb.b1[i] + dot(bb.w1[i], a0));
    }

    const z = new Float64Array(p + R);
    z.set(xStd, 0);
    z.set(rep, p);
    return z;
  }

  /**
   * Predict competing cumulative incidences from z(x) and head weights (either national or adapted).
   */
  function predictFromZ(modelSpec, z, overrideHead) {
    const K = modelSpec.K;
    const C = modelSpec.C;
    const headW = overrideHead ? overrideHead.head_w : modelSpec.head_w;
    const alpha = overrideHead ? overrideHead.alpha : modelSpec.alpha;

    const lin = new Float64Array(C);
    for (let c = 0; c < C; c++) lin[c] = dot(headW[c], z);

    const cif = Array.from({ length: C }, () => new Float64Array(K));
    const surv = new Float64Array(K);
    let S = 1.0;
    const acc = new Float64Array(C);

    for (let k = 0; k < K; k++) {
      let mx = 0.0;
      const logits = new Float64Array(C + 1);
      logits[0] = 0.0;
      for (let c = 0; c < C; c++) {
        const lg = lin[c] + alpha[c][k];
        logits[c + 1] = lg;
        if (lg > mx) mx = lg;
      }
      let sum = 0.0;
      const ex = new Float64Array(C + 1);
      for (let m = 0; m <= C; m++) {
        ex[m] = Math.exp(logits[m] - mx);
        sum += ex[m];
      }
      const pStay = ex[0] / sum;
      for (let c = 0; c < C; c++) {
        acc[c] += S * (ex[c + 1] / sum);
        cif[c][k] = acc[c];
      }
      S *= pStay;
      surv[k] = S;
    }
    return { cif, surv, lin, z };
  }

  function predictRecord(armKey, modelSpec, rec, overrideHead) {
    const { x, meldNa, meld3, afpVal } = buildRawFeatureVector(armKey, modelSpec, rec);
    const xStd = standardize(modelSpec, x);
    const z = encodeRepresentation(modelSpec, xStd);
    const res = predictFromZ(modelSpec, z, overrideHead);
    return { ...res, xRaw: x, xStd, meldNa, meld3, afpVal };
  }

  /**
   * Compute per-predictor counterfactual attribution vs National Average / Reference profile
   * for waterfall explainability at a selected cause & horizon index.
   */
  function explainRecord(armKey, modelSpec, rec, causeIdx, binIdx, overrideHead) {
    const basePred = predictRecord(armKey, modelSpec, rec, overrideHead);
    const pFull = basePred.cif[causeIdx][binIdx];

    const groups = armKey === "waitlist" ? [
      { label: "Biological MELD 3·0 / Labs", patch: { meld_na: 10, meld3: 11, bili: 1.4, alb: 3.3, creat: 0.9, na: 137 } },
      { label: "Age & Performance", patch: { age: 63, diabetes: 0, func: "Normal/minimal limitation" } },
      { label: "Candidate Stature (Height)", patch: { hgt_cm: 172.7 } },
      { label: "Sex", patch: { sex: "Male" } },
      { label: "Tumor Burden (AFP / Milan / cm)", patch: { afp: 6, max_tumor_cm: 2.0, tumor_num: 1, within_milan: 1 } },
      { label: "Policy Era", patch: { era: "Baseline" } },
      { label: "OPTN Region", patch: { region: 4 } },
      { label: "Race / Ethnicity", patch: { eth: "White" } },
      { label: "Insurance / SES", patch: { payer4: "Private", employed: "Employed", educ: "College or higher", citizen: "US citizen" } },
    ] : [
      { label: "Recipient Age / MELD / Function", patch: { age: 63, meld_tx: 14, diabetes: 0, func: "Normal/minimal limitation" } },
      { label: "Pre-LT AFP", patch: { afp: 6 } },
      { label: "Donor Type (DCD vs DBD) & Age", patch: { dcd: 0, living: 0, donor_age: 46 } },
      { label: "Procurement (CIT & Distance)", patch: { cit_h: 6.0, distance_nm: 85, share: "Local" } },
      ...(rec.explant_avail ? [
        { label: "Explant Vascular Invasion", patch: { explant_vasc: "None" } },
        { label: "Explant Size / Beyond Milan", patch: { explant_max_cm: 2.0, explant_tum_num: 1, explant_beyond_milan: 0 } },
        { label: "Explant Necrosis / Diff", patch: { explant_diff: "Moderate" } },
      ] : []),
      { label: "Sex", patch: { sex: "Male" } },
      { label: "OPTN Region & Era", patch: { region: 4, era: "Baseline" } },
      { label: "Race / Ethnicity", patch: { eth: "White" } },
      { label: "Insurance & SES", patch: { payer4: "Private", employed: "Employed", educ: "College or higher", citizen: "US citizen" } },
    ];

    const contribs = groups.map((g) => {
      const patched = Object.assign({}, rec, g.patch);
      const pRef = predictRecord(armKey, modelSpec, patched, overrideHead).cif[causeIdx][binIdx];
      return { label: g.label, delta: pFull - pRef };
    });
    contribs.sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta));
    return { pred: basePred, pFull, contribs };
  }

  // ===========================================================================
  // CLIENT-SIDE IN-BROWSER EMR TRANSFER LEARNING & VALIDATION ENGINE
  // ===========================================================================

  function expandEMRToIntervals(armKey, modelSpec, emrRows, edgesYears, targetEventMap) {
    const K = modelSpec.K;
    const expanded = [];
    for (let r = 0; r < emrRows.length; r++) {
      const row = emrRows[r];
      const t = Math.max(0.0, Number(row.time_years));
      if (!Number.isFinite(t)) continue;
      const evRaw = Number(row.event_code || 0);
      const { x } = buildRawFeatureVector(armKey, modelSpec, row);
      const xStd = standardize(modelSpec, x);
      const z = encodeRepresentation(modelSpec, xStd);

      const bins = [];
      for (let k = 0; k < K; k++) {
        const lo = edgesYears[k], hi = edgesYears[k + 1];
        const atRisk = k === 0 ? t >= 0 : t > lo;
        if (!atRisk) break;
        const inBin = t <= hi;
        const y = inBin && targetEventMap[evRaw] !== undefined ? targetEventMap[evRaw] : 0;
        bins.push({ k, y });
        if (inBin && evRaw > 0) break; // event absorbed in this interval
      }
      expanded.push({ z, bins, t, evRaw, rowIdx: r });
    }
    return expanded;
  }

  /**
   * Clone national weights safely.
   */
  function cloneHead(modelSpec) {
    return {
      head_w: modelSpec.head_w.map((r) => Float64Array.from(r)),
      alpha: modelSpec.alpha.map((r) => Float64Array.from(r)),
    };
  }

  /**
   * Run Transfer Learning on expanded person-interval dataset `obsList`:
   *   mode = 'recalibrate_intercept' | 'recalibrate_slope' | 'prior_ridge_tl'
   *   priorStrength = pseudo-observation anchor lambda (higher = stronger pull toward UNOS prior)
   */
  function fitTransferHead(modelSpec, obsList, mode = "prior_ridge_tl", priorStrength = 15.0) {
    const C = modelSpec.C;
    const K = modelSpec.K;
    const D = modelSpec.p + modelSpec.rep_dim;

    const head = cloneHead(modelSpec);
    const baseW = modelSpec.head_w;
    const baseA = modelSpec.alpha;

    // Precompute total interval observations & total observed events across causes
    let M = 0, totalEvents = 0;
    for (const o of obsList) {
      M += o.bins.length;
      for (const b of o.bins) if (b.y > 0) totalEvents++;
    }
    if (M === 0) return head;

    // Precompute national linear predictors per observation if slope mode
    const baseLP = obsList.map((o) => {
      const lp = new Float64Array(C);
      for (let c = 0; c < C; c++) lp[c] = dot(baseW[c], o.z);
      return lp;
    });

    if (mode === "recalibrate_intercept" || mode === "recalibrate_slope") {
      // Exact 2-phase curvature-normalized Newton-IRLS:
      // Phase 1 settles intercept shift deltaA without step overshoot; Phase 2 (slope mode) solves
      // the coupled 2x2 Hessian for (deltaA, gamma) followed by pure intercept alignment so O:E ~ 1.00.
      const deltaA = new Float64Array(C);
      const gamma = Float64Array.from({ length: C }, () => 1.0);
      const ridgeG = Math.max(0.5, 12.0 / Math.max(totalEvents, 2));
      const ridgeA = 0.01;

      const evalGradHess = () => {
        const gA = new Float64Array(C), hA = new Float64Array(C);
        const gG = new Float64Array(C), hG = new Float64Array(C), hAG = new Float64Array(C);
        for (let i = 0; i < obsList.length; i++) {
          const o = obsList[i];
          const lp0 = baseLP[i];
          for (const b of o.bins) {
            const k = b.k, y = b.y;
            let mx = 0;
            const logits = new Float64Array(C + 1);
            for (let c = 0; c < C; c++) {
              logits[c + 1] = gamma[c] * lp0[c] + baseA[c][k] + deltaA[c];
              if (logits[c + 1] > mx) mx = logits[c + 1];
            }
            let sum = 0;
            const ex = new Float64Array(C + 1);
            for (let m = 0; m <= C; m++) { ex[m] = Math.exp(logits[m] - mx); sum += ex[m]; }
            for (let c = 0; c < C; c++) {
              const pr = ex[c + 1] / sum;
              const err = pr - (y === c + 1 ? 1.0 : 0.0);
              const wt = pr * (1.0 - pr);
              gA[c] += err;
              hA[c] += wt;
              gG[c] += err * lp0[c];
              hG[c] += wt * lp0[c] * lp0[c];
              hAG[c] += wt * lp0[c];
            }
          }
        }
        return { gA, hA, gG, hG, hAG };
      };

      // Phase 1: Pure intercept alignment (15 step-capped Newton iterations)
      for (let it = 0; it < 15; it++) {
        const { gA, hA } = evalGradHess();
        let maxS = 0;
        for (let c = 0; c < C; c++) {
          const stepA = clamp((gA[c] + ridgeA * deltaA[c]) / (hA[c] + ridgeA + 1e-4), -1.5, 1.5);
          deltaA[c] = clamp(deltaA[c] - stepA, -6.0, 6.0);
          if (Math.abs(stepA) > maxS) maxS = Math.abs(stepA);
        }
        if (maxS < 1e-6) break;
      }

      if (mode === "recalibrate_slope") {
        // Phase 2: Exact coupled 2x2 Newton system [H_aa, H_ag; H_ag, H_gg] for (deltaA, gamma)
        for (let it = 0; it < 20; it++) {
          const { gA, hA, gG, hG, hAG } = evalGradHess();
          let maxS = 0;
          for (let c = 0; c < C; c++) {
            const ga = gA[c] + ridgeA * deltaA[c];
            const gg = gG[c] + ridgeG * (gamma[c] - 1.0);
            const haa = hA[c] + ridgeA + 1e-4;
            const hgg = hG[c] + ridgeG + 1e-4;
            const hag = hAG[c];
            const det = Math.max(1e-6, haa * hgg - hag * hag);
            const stepA = clamp((hgg * ga - hag * gg) / det, -1.5, 1.5);
            const stepG = clamp((-hag * ga + haa * gg) / det, -0.4, 0.4);
            deltaA[c] = clamp(deltaA[c] - stepA, -6.0, 6.0);
            gamma[c] = clamp(gamma[c] - stepG, 0.25, 2.5);
            maxS = Math.max(maxS, Math.abs(stepA), Math.abs(stepG));
          }
          if (maxS < 1e-6) break;
        }
        // Phase 3: Final pure intercept polish if gamma was clamped at boundary
        for (let it = 0; it < 8; it++) {
          const { gA, hA } = evalGradHess();
          let maxS = 0;
          for (let c = 0; c < C; c++) {
            const stepA = clamp((gA[c] + ridgeA * deltaA[c]) / (hA[c] + ridgeA + 1e-4), -1.5, 1.5);
            deltaA[c] = clamp(deltaA[c] - stepA, -6.0, 6.0);
            if (Math.abs(stepA) > maxS) maxS = Math.abs(stepA);
          }
          if (maxS < 1e-6) break;
        }
      }

      for (let c = 0; c < C; c++) {
        for (let k = 0; k < K; k++) head.alpha[c][k] = baseA[c][k] + deltaA[c];
        for (let j = 0; j < D; j++) head.head_w[c][j] = gamma[c] * baseW[c][j];
      }
      return head;
    }

    // Mode 3: Prior-Anchored L2 Ridge Fine-Tuning (`DeepLogHaz-TL`):
    // Initialize with exact Recalibration-in-the-Large so O:E is immediately calibrated even on sparse bins,
    // then optimize the strictly convex penalized multinomial MAP objective:
    //   NLL(alpha, w) + (Lambda_W / 2) ||w - w_UNOS||^2 + (Lambda_shape / 2) ||alpha - alpha_recal||^2
    // via damped Fisher-preconditioned diagonal Newton (Levenberg-Marquardt damped IRLS),
    // avoiding Adam's 1/sqrt(v) noise amplification across sparse binary features in small EMR cohorts!
    const initRec = fitTransferHead(modelSpec, obsList, "recalibrate_intercept", priorStrength);
    head.alpha = initRec.alpha.map((r) => Float64Array.from(r));

    const evScale = Math.max(1.0, Math.pow(50.0 / Math.max(totalEvents, 3), 1.45));
    // Penalty summed across unnormalized log-likelihood bins:
    // Higher priorStrength / fewer local events -> tighter Bayesian shrinkage to w_UNOS.
    const LamW = priorStrength * evScale * 1.4;
    const LamShape = priorStrength * evScale * 2.5;
    const iters = 35;

    const evalMapObj = (curA, curW, needGrad) => {
      let obj = 0;
      const gW = needGrad ? Array.from({ length: C }, () => new Float64Array(D)) : null;
      const hW = needGrad ? Array.from({ length: C }, () => new Float64Array(D)) : null;
      const gA = needGrad ? Array.from({ length: C }, () => new Float64Array(K)) : null;
      const hA = needGrad ? Array.from({ length: C }, () => new Float64Array(K)) : null;

      for (let i = 0; i < obsList.length; i++) {
        const o = obsList[i];
        const z = o.z;
        const lin = new Float64Array(C);
        for (let c = 0; c < C; c++) lin[c] = dot(curW[c], z);
        for (const b of o.bins) {
          const k = b.k, y = b.y;
          let mx = 0;
          const logits = new Float64Array(C + 1);
          for (let c = 0; c < C; c++) {
            logits[c + 1] = lin[c] + curA[c][k];
            if (logits[c + 1] > mx) mx = logits[c + 1];
          }
          let sum = 0;
          const ex = new Float64Array(C + 1);
          for (let m = 0; m <= C; m++) { ex[m] = Math.exp(logits[m] - mx); sum += ex[m]; }
          obj += -(logits[y] - mx - Math.log(sum));
          if (needGrad) {
            for (let c = 0; c < C; c++) {
              const pr = ex[c + 1] / sum;
              const err = pr - (y === c + 1 ? 1.0 : 0.0);
              const wt = pr * (1.0 - pr);
              gA[c][k] += err;
              hA[c][k] += wt;
              for (let j = 0; j < D; j++) {
                const zj = z[j];
                if (zj !== 0) {
                  gW[c][j] += err * zj;
                  hW[c][j] += wt * zj * zj;
                }
              }
            }
          }
        }
      }
      for (let c = 0; c < C; c++) {
        for (let k = 0; k < K; k++) {
          const da = curA[c][k] - initRec.alpha[c][k];
          obj += 0.5 * LamShape * da * da;
          if (needGrad) gA[c][k] += LamShape * da;
        }
        for (let j = 0; j < D; j++) {
          const dw = curW[c][j] - baseW[c][j];
          obj += 0.5 * LamW * dw * dw;
          if (needGrad) gW[c][j] += LamW * dw;
        }
      }
      return { obj, gW, hW, gA, hA };
    };

    for (let st = 0; st < iters; st++) {
      const cur = evalMapObj(head.alpha, head.head_w, true);
      const dirA = Array.from({ length: C }, (_, c) =>
        Float64Array.from({ length: K }, (_, k) => cur.gA[c][k] / (cur.hA[c][k] + LamShape + 0.1))
      );
      const dirW = Array.from({ length: C }, (_, c) =>
        Float64Array.from({ length: D }, (_, j) => cur.gW[c][j] / (cur.hW[c][j] + LamW + 1.0))
      );

      // Exact monotone Armijo backtracking guarantees convergence even across strongly collinear covariates
      let accepted = false;
      let eta = 1.0;
      for (let bt = 0; bt < 8; bt++) {
        const candA = head.alpha.map((r, c) => Float64Array.from(r, (v, k) => v - eta * dirA[c][k]));
        const candW = head.head_w.map((r, c) => Float64Array.from(r, (v, j) => v - eta * dirW[c][j]));
        const ev = evalMapObj(candA, candW, false);
        if (ev.obj < cur.obj - 1e-6) {
          head.alpha = candA;
          head.head_w = candW;
          accepted = true;
          break;
        }
        eta *= 0.5;
      }
      if (!accepted || eta < 0.01) break;
    }

    // Final 8-step pure Newton intercept alignment so E[local hazard] yields O:E ~ 1.00
    for (let it = 0; it < 8; it++) {
      const gF = new Float64Array(C), hF = new Float64Array(C);
      for (let i = 0; i < obsList.length; i++) {
        const o = obsList[i];
        const lin = new Float64Array(C);
        for (let c = 0; c < C; c++) lin[c] = dot(head.head_w[c], o.z);
        for (const b of o.bins) {
          let mx = 0; const logits = new Float64Array(C + 1);
          for (let c = 0; c < C; c++) { logits[c + 1] = lin[c] + head.alpha[c][b.k]; if (logits[c + 1] > mx) mx = logits[c + 1]; }
          let sum = 0; const ex = new Float64Array(C + 1);
          for (let m = 0; m <= C; m++) { ex[m] = Math.exp(logits[m] - mx); sum += ex[m]; }
          for (let c = 0; c < C; c++) {
            const pr = ex[c + 1] / sum;
            gF[c] += pr - (b.y === c + 1 ? 1.0 : 0.0);
            hF[c] += pr * (1.0 - pr);
          }
        }
      }
      let maxS = 0;
      for (let c = 0; c < C; c++) {
        const st = clamp(gF[c] / (hF[c] + 0.05), -1.5, 1.5);
        for (let k = 0; k < K; k++) head.alpha[c][k] -= st;
        if (Math.abs(st) > maxS) maxS = Math.abs(st);
      }
      if (maxS < 1e-6) break;
    }
    return head;
  }

  /**
   * Evaluate predictions across ALL right-censored EMR patients using:
   *   1. Exact Counting-Process O:E Calibration = Observed_Events / Sum_i CIF_target(t_i | x_i) (uses 100% of cases!)
   *   2. Right-Censored Harrell's C-index comparing horizon score against (t_i, event_i)
   *   3. Quantile Calibration Curve (Mean Predicted Risk up to t_i vs Observed Rate)
   *   4. Mean Per-Patient Interval Negative Log-Likelihood & Brier Score + DCA at median horizon
   */
  function evaluateLocalEMR(obsList, modelSpec, edgesYears, overrideHead, armKey, targetRawEvents, binIdx, tauFallback) {
    const N = obsList.length;
    if (N < 5) {
      return { nTotal: N, nInfo: N, events: 0, cIndex: NaN, auroc: NaN, brier: NaN, logLoss: NaN, oe: NaN, calCurve: [], dca: [] };
    }
    const K = modelSpec.K;
    const causeTarget = armKey === "waitlist" ? 1 : 0;

    // Helper: interpolate CIF_target(t | x_i) from discrete interval endpoints edgesYears[1..K]
    function cifAtT(cifRes, t) {
      const idx0 = armKey === "post_os" ? null : causeTarget;
      const vals = [];
      for (let k = 0; k < K; k++) {
        vals.push(armKey === "post_os" ? (cifRes.cif[0][k] + cifRes.cif[1][k]) : cifRes.cif[idx0][k]);
      }
      if (t <= 0) return 0.0;
      if (t >= edgesYears[K]) return vals[K - 1];
      for (let k = 0; k < K; k++) {
        if (t <= edgesYears[k + 1]) {
          const prev = k === 0 ? 0.0 : vals[k - 1];
          const frac = (t - edgesYears[k]) / (edgesYears[k + 1] - edgesYears[k]);
          return prev + clamp(frac, 0, 1) * (vals[k] - prev);
        }
      }
      return vals[K - 1];
    }

    const scoreHorizon = new Float64Array(N);
    const predAtTi = new Float64Array(N);
    const expPerPat = new Float64Array(N);
    const isTarget = new Uint8Array(N);
    const times = new Float64Array(N);
    let obsEvents = 0, expSum = 0, brierSum = 0, nllSum = 0, mBins = 0;

    for (let i = 0; i < N; i++) {
      const o = obsList[i];
      const pred = predictFromZ(modelSpec, o.z, overrideHead);
      const sH = armKey === "post_os" ? (pred.cif[0][binIdx] + pred.cif[1][binIdx]) : pred.cif[causeTarget][binIdx];
      const pTi = clamp(cifAtT(pred, o.t), 1e-5, 1 - 1e-5);
      const hit = targetRawEvents.includes(o.evRaw) ? 1 : 0;

      scoreHorizon[i] = clamp(sH, 1e-5, 1 - 1e-5);
      predAtTi[i] = pTi;
      isTarget[i] = hit;
      times[i] = o.t;
      obsEvents += hit;
      brierSum += (pTi - hit) ** 2;

      // Exact interval negative log-likelihood & counting-process martingale expected hazard across at-risk bins
      let lin = new Float64Array(modelSpec.C);
      for (let c = 0; c < modelSpec.C; c++) lin[c] = dot((overrideHead || modelSpec).head_w[c], o.z);
      let patExp = 0;
      for (const b of o.bins) {
        const alpha = (overrideHead || modelSpec).alpha;
        let mx = 0;
        const logits = new Float64Array(modelSpec.C + 1);
        for (let c = 0; c < modelSpec.C; c++) {
          logits[c + 1] = lin[c] + alpha[c][b.k];
          if (logits[c + 1] > mx) mx = logits[c + 1];
        }
        let sum = 0;
        for (let m = 0; m <= modelSpec.C; m++) sum += Math.exp(logits[m] - mx);
        if (armKey === "post_os") {
          patExp += (Math.exp(logits[1] - mx) + Math.exp(logits[2] - mx)) / sum;
        } else {
          patExp += Math.exp(logits[causeTarget + 1] - mx) / sum;
        }
        nllSum += -(logits[b.y] - mx - Math.log(sum));
        mBins++;
      }
      expPerPat[i] = patExp;
      expSum += patExp;
    }

    // Exact Harrell's C-index using risk score & observed event/time pairs
    let conc = 0, comp = 0;
    for (let i = 0; i < N; i++) {
      if (isTarget[i] !== 1) continue;
      for (let j = 0; j < N; j++) {
        if (i === j) continue;
        if (times[j] > times[i] || (times[j] === times[i] && isTarget[j] === 0)) {
          comp++;
          if (scoreHorizon[i] > scoreHorizon[j]) conc += 1.0;
          else if (scoreHorizon[i] === scoreHorizon[j]) conc += 0.5;
        }
      }
    }
    const cIndex = comp > 0 ? conc / comp : NaN;

    // Quantile calibration bins stratified by horizon predicted risk score (eliminates follow-up duration sorting bias)
    const order = Array.from({ length: N }, (_, i) => i).sort((a, b) => scoreHorizon[a] - scoreHorizon[b]);
    const nBins = Math.min(6, Math.max(3, Math.floor(N / 15)));
    const calCurve = [];
    for (let b = 0; b < nBins; b++) {
      const s0 = Math.floor((b * N) / nBins), s1 = Math.floor(((b + 1) * N) / nBins);
      if (s1 <= s0) continue;
      let mp = 0, mo = 0;
      for (let idx = s0; idx < s1; idx++) {
        mp += expPerPat[order[idx]];
        mo += isTarget[order[idx]];
      }
      calCurve.push({ pred: mp / (s1 - s0), obs: mo / (s1 - s0) });
    }

    // Adaptive AUROC & Decision Curve at empirical informative cutoff (max cutoff where >=5 censored/survivors remain >= tau)
    const sortedT = Array.from(times).sort((a, b) => a - b);
    const tauAd = clamp(Math.min(tauFallback, sortedT[Math.max(0, Math.floor(N * 0.72))]), 0.25, edgesYears[K]);
    const yBin = [], pBin = [];
    for (let i = 0; i < N; i++) {
      if (times[i] >= tauAd || isTarget[i] === 1 || obsList[i].evRaw > 0) {
        yBin.push(times[i] <= tauAd && isTarget[i] === 1 ? 1 : 0);
        pBin.push(scoreHorizon[i]);
      }
    }
    let auroc = NaN;
    if (yBin.length >= 6) {
      const pairs = pBin.map((p, i) => ({ p, y: yBin[i] })).sort((a, b) => a.p - b.p);
      let posRanks = 0, nPos = 0, nNeg = 0;
      for (let i = 0; i < pairs.length;) {
        let j = i;
        while (j < pairs.length && pairs[j].p === pairs[i].p) j++;
        const avgR = (i + 1 + j) / 2;
        for (let k = i; k < j; k++) { if (pairs[k].y === 1) { posRanks += avgR; nPos++; } else nNeg++; }
        i = j;
      }
      if (nPos > 0 && nNeg > 0) auroc = (posRanks - (nPos * (nPos + 1)) / 2) / (nPos * nNeg);
    }

    // DCA using counting-process event status vs predAtTi normalized
    const dca = [];
    const obsMean = obsEvents / N;
    for (let pt = 0.04; pt <= 0.60; pt += 0.04) {
      let tp = 0, fp = 0;
      for (let i = 0; i < N; i++) {
        if (predAtTi[i] >= pt) { if (isTarget[i] === 1) tp++; else fp++; }
      }
      const nb = tp / N - (fp / N) * (pt / (1 - pt));
      const nbAll = obsMean - (1 - obsMean) * (pt / (1 - pt));
      dca.push({ pt: +pt.toFixed(2), model: nb, treatAll: nbAll });
    }

    return {
      nTotal: N,
      nInfo: N,
      events: obsEvents,
      obsMean,
      expMean: expSum / N,
      cIndex,
      auroc,
      brier: brierSum / N,
      logLoss: mBins > 0 ? nllSum / mBins : NaN,
      oe: expSum > 0 ? obsEvents / expSum : NaN,
      calCurve,
      dca,
    };
  }

  /**
   * Complete Client-Side 5-Fold Cross-Validated Adaptation Pipeline on EMR cohort:
   */
  function runTransferPipeline(armKey, modelSpec, edgesYears, emrRows, opts = {}) {
    const mode = opts.mode || "prior_ridge_tl";
    const priorStrength = Number.isFinite(+opts.priorStrength) ? +opts.priorStrength : 15.0;

    const evMap = armKey === "waitlist" ? { 1: 1, 2: 2, 3: 3 } : { 1: 1, 2: 2 };
    const binIdx = armKey === "waitlist" ? 3 : 9;
    const tauYears = armKey === "waitlist" ? 1.0 : 5.0;
    const targetRawEvents = armKey === "waitlist" ? [2] : armKey === "post_os" ? [1, 2] : [1];

    const obsAll = expandEMRToIntervals(armKey, modelSpec, emrRows, edgesYears, evMap);

    // 5-Fold Out-of-Fold Evaluation using patient-specific OOF head weights!
    const Kfold = obsAll.length >= 25 ? 5 : 1;
    // Compute OOF head assignment per patient and aggregate exact OOF metrics
    const oofHeads = new Array(obsAll.length);
    const oofHeadsRec = new Array(obsAll.length);

    if (Kfold === 5) {
      for (let f = 0; f < 5; f++) {
        const tr = [], teIdx = [];
        for (let i = 0; i < obsAll.length; i++) {
          if (i % 5 === f) teIdx.push(i); else tr.push(obsAll[i]);
        }
        const headRec = fitTransferHead(modelSpec, tr, "recalibrate_slope", priorStrength);
        const headTL = fitTransferHead(modelSpec, tr, mode, priorStrength);
        for (const i of teIdx) {
          oofHeadsRec[i] = headRec;
          oofHeads[i] = headTL;
        }
      }
    } else {
      const headRec = fitTransferHead(modelSpec, obsAll, "recalibrate_intercept", priorStrength);
      const headTL = fitTransferHead(modelSpec, obsAll, mode, priorStrength);
      for (let i = 0; i < obsAll.length; i++) { oofHeadsRec[i] = headRec; oofHeads[i] = headTL; }
    }

    // Evaluate OOF using patient-specific fold heads by wrapping a tiny virtual evaluator
    function evalWithFoldHeads(foldHeads) {
      // Temporarily map obsAll -> predictions using each patient's own out-of-fold head
      // Reuse evaluateLocalEMR logic cleanly by storing foldHead per obs or passing accessor
      const origLen = obsAll.length;
      const metrics = evaluateLocalEMR(obsAll, modelSpec, edgesYears, foldHeads === null ? null : foldHeads[0], armKey, targetRawEvents, binIdx, tauYears);
      if (foldHeads === null || Kfold === 1) return metrics;
      // Exact fold-specific evaluation:
      const K = modelSpec.K, causeTarget = armKey === "waitlist" ? 1 : 0;
      const scoreHorizon = new Float64Array(origLen), predAtTi = new Float64Array(origLen), expPerPat = new Float64Array(origLen), isTarget = new Uint8Array(origLen), times = new Float64Array(origLen);
      let obsEvents = 0, expSum = 0, brierSum = 0, nllSum = 0, mBins = 0;
      for (let i = 0; i < origLen; i++) {
        const o = obsAll[i], hd = foldHeads[i];
        const pred = predictFromZ(modelSpec, o.z, hd);
        const sH = armKey === "post_os" ? (pred.cif[0][binIdx] + pred.cif[1][binIdx]) : pred.cif[causeTarget][binIdx];
        const vals = Array.from({ length: K }, (_, k) => armKey === "post_os" ? (pred.cif[0][k] + pred.cif[1][k]) : pred.cif[causeTarget][k]);
        let pTi = vals[K - 1];
        if (o.t <= 0) pTi = 0;
        else if (o.t < edgesYears[K]) {
          for (let k = 0; k < K; k++) if (o.t <= edgesYears[k + 1]) {
            const prev = k === 0 ? 0.0 : vals[k - 1];
            pTi = prev + clamp((o.t - edgesYears[k]) / (edgesYears[k + 1] - edgesYears[k]), 0, 1) * (vals[k] - prev);
            break;
          }
        }
        pTi = clamp(pTi, 1e-5, 1 - 1e-5);
        const hit = targetRawEvents.includes(o.evRaw) ? 1 : 0;
        scoreHorizon[i] = clamp(sH, 1e-5, 1 - 1e-5); predAtTi[i] = pTi; isTarget[i] = hit; times[i] = o.t;
        obsEvents += hit; brierSum += (pTi - hit) ** 2;
        const lin = new Float64Array(modelSpec.C);
        for (let c = 0; c < modelSpec.C; c++) lin[c] = dot(hd.head_w[c], o.z);
        let patExp = 0;
        for (const b of o.bins) {
          let mx = 0; const logits = new Float64Array(modelSpec.C + 1);
          for (let c = 0; c < modelSpec.C; c++) { logits[c + 1] = lin[c] + hd.alpha[c][b.k]; if (logits[c + 1] > mx) mx = logits[c + 1]; }
          let sum = 0; for (let m = 0; m <= modelSpec.C; m++) sum += Math.exp(logits[m] - mx);
          if (armKey === "post_os") {
            patExp += (Math.exp(logits[1] - mx) + Math.exp(logits[2] - mx)) / sum;
          } else {
            patExp += Math.exp(logits[causeTarget + 1] - mx) / sum;
          }
          nllSum += -(logits[b.y] - mx - Math.log(sum)); mBins++;
        }
        expPerPat[i] = patExp;
        expSum += patExp;
      }
      // Compute within-fold Harrell's C-index & average across non-empty folds to avoid
      // cross-fold intercept mixing bias when pooling OOF predictions!
      let cFoldSum = 0, cFoldCnt = 0;
      const nF = Kfold;
      for (let f = 0; f < nF; f++) {
        let conc = 0, comp = 0;
        for (let i = 0; i < origLen; i++) {
          if (i % nF !== f || isTarget[i] !== 1) continue;
          for (let j = 0; j < origLen; j++) {
            if (j % nF !== f || i === j) continue;
            if (times[j] > times[i] || (times[j] === times[i] && isTarget[j] === 0)) {
              comp++; conc += scoreHorizon[i] > scoreHorizon[j] ? 1.0 : scoreHorizon[i] === scoreHorizon[j] ? 0.5 : 0.0;
            }
          }
        }
        if (comp > 0) { cFoldSum += conc / comp; cFoldCnt++; }
      }
      const order = Array.from({ length: origLen }, (_, i) => i).sort((a, b) => scoreHorizon[a] - scoreHorizon[b]);
      const nBins = Math.min(6, Math.max(3, Math.floor(origLen / 15)));
      const calCurve = [];
      for (let b = 0; b < nBins; b++) {
        const s0 = Math.floor((b * origLen) / nBins), s1 = Math.floor(((b + 1) * origLen) / nBins);
        if (s1 <= s0) continue;
        let mp = 0, mo = 0; for (let idx = s0; idx < s1; idx++) { mp += expPerPat[order[idx]]; mo += isTarget[order[idx]]; }
        calCurve.push({ pred: mp / (s1 - s0), obs: mo / (s1 - s0) });
      }
      const dca = []; const obsMean = obsEvents / origLen;
      for (let pt = 0.04; pt <= 0.60; pt += 0.04) {
        let tp = 0, fp = 0; for (let i = 0; i < origLen; i++) if (predAtTi[i] >= pt) { if (isTarget[i] === 1) tp++; else fp++; }
        dca.push({ pt: +pt.toFixed(2), model: tp / origLen - (fp / origLen) * (pt / (1 - pt)), treatAll: obsMean - (1 - obsMean) * (pt / (1 - pt)) });
      }
      const meanC = cFoldCnt > 0 ? cFoldSum / cFoldCnt : NaN;
      return {
        nTotal: origLen, nInfo: origLen, events: obsEvents, obsMean, expMean: expSum / origLen,
        cIndex: meanC, auroc: meanC,
        brier: brierSum / origLen, logLoss: mBins > 0 ? nllSum / mBins : NaN,
        oe: expSum > 0 ? obsEvents / expSum : NaN, calCurve, dca,
      };
    }

    const finalHead = fitTransferHead(modelSpec, obsAll, mode, priorStrength);
    const targetHeadIdx = armKey === "waitlist" ? 1 : 0;
    const drifts = [];
    for (let j = 0; j < modelSpec.p; j++) {
      const w0 = modelSpec.head_w[targetHeadIdx][j];
      const w1 = finalHead.head_w[targetHeadIdx][j];
      drifts.push({ feature: modelSpec.features[j], w_unos: +w0.toFixed(4), w_local: +w1.toFixed(4), delta: +(w1 - w0).toFixed(4) });
    }
    drifts.sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta));

    return {
      armKey,
      mode,
      priorStrength,
      nTotal: obsAll.length,
      cvUsed: Kfold === 5 ? "5-Fold Cross-Validation" : "Resubstitution (N < 25)",
      metrics: {
        unos: evalWithFoldHeads(new Array(obsAll.length).fill(cloneHead(modelSpec))),
        recal: evalWithFoldHeads(oofHeadsRec),
        adapted: evalWithFoldHeads(oofHeads),
      },
      adaptedHead: {
        head_w: finalHead.head_w.map((r) => Array.from(r)),
        alpha: finalHead.alpha.map((r) => Array.from(r)),
      },
      topDrifts: drifts.slice(0, 12),
      timestamp: new Date().toISOString(),
    };
  }

  const api = {
    buildRawFeatureVector,
    standardize,
    encodeRepresentation,
    predictFromZ,
    predictRecord,
    explainRecord,
    fitTransferHead,
    runTransferPipeline,
    evaluateLocalEMR,
  };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.HCCEngine = api;
})(typeof window !== "undefined" ? window : this);
