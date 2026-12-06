/**
 * HCC Liver Transplant Precision Medicine & In-Browser EMR Transfer-Learning UI
 * Hydrated dynamically from zero-PHI `window.HCC_MODEL_BUNDLE` and `window.HCCEngine`.
 */
(function () {
  "use strict";

  const B = window.HCC_MODEL_BUNDLE;
  const E = window.HCCEngine;
  if (!B || !E) {
    document.body.innerHTML = "<p style='padding:24px;color:#B91C1C'>Error: Failed to load HCC model bundle or inference engine.</p>";
    return;
  }

  const STORAGE_KEY = "hcc_transplant_ai_adapted_heads_v1";
  let adaptedHeads = {};
  try {
    adaptedHeads = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
  } catch (_) {
    adaptedHeads = {};
  }

  const $ = (id) => document.getElementById(id);
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const pct = (v, dec = 1) => Number.isFinite(v) ? (100 * v).toFixed(dec) + "%" : "—";
  const fmt = (v, dec = 3) => Number.isFinite(v) ? v.toFixed(dec) : "—";
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  function saveAdaptedStorage() {
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(adaptedHeads)); } catch (_) {}
    refreshAdaptedStatus();
  }

  function refreshAdaptedStatus() {
    const keys = Object.keys(adaptedHeads);
    const badge = $("modelStatusBadge");
    if (keys.length > 0) {
      badge.textContent = "Active Local Adaptations: " + keys.map((k) => `${k} (n=${adaptedHeads[k].nTotal || "?"})`).join(" · ");
      badge.className = "badge adapted";
    } else {
      badge.textContent = "Active Model: UNOS National Baseline";
      badge.className = "badge";
    }

    // Tab 1 toggle
    const hasW = Boolean(adaptedHeads.waitlist);
    $("wUseAdapted").disabled = !hasW;
    if (!hasW) $("wUseAdapted").checked = false;
    $("wAdaptedTag").textContent = hasW
      ? `(adapted on n=${adaptedHeads.waitlist.nTotal}, ${adaptedHeads.waitlist.mode})`
      : "(not yet trained in Tab 3)";

    // Tab 2 toggle
    const hasB = Boolean(adaptedHeads.post_os || adaptedHeads.post_recur);
    $("bUseAdapted").disabled = !hasB;
    if (!hasB) $("bUseAdapted").checked = false;
    const bParts = [];
    if (adaptedHeads.post_os) bParts.push(`OS n=${adaptedHeads.post_os.nTotal}`);
    if (adaptedHeads.post_recur) bParts.push(`Recur n=${adaptedHeads.post_recur.nTotal}`);
    $("bAdaptedTag").textContent = bParts.length ? `(adapted: ${bParts.join(", ")})` : "(not yet trained in Tab 3)";
  }

  // ------------------------------------------------------------------ Tab Switching
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $("tab-" + btn.dataset.tab).classList.add("active");
    });
  });

  // ------------------------------------------------------------------ Helper Plots
  function renderSvgCurve(svgEl, opts) {
    const { maxX, xLabel, series, yMaxFixed } = opts;
    const W = 540, H = 270, L = 48, R = 18, T = 20, Bpad = 42;
    let yMax = yMaxFixed || 0.25;
    if (!yMaxFixed) {
      for (const s of series) for (const pt of s.pts) if (pt[1] > yMax) yMax = pt[1];
      yMax = Math.min(1.0, Math.max(0.15, Math.ceil(yMax * 10) / 10));
    }
    const xs = (x) => L + ((W - L - R) * x) / maxX;
    const ys = (y) => T + (H - T - Bpad) * (1 - y / yMax);

    let out = "";
    const nGrid = 5;
    for (let i = 0; i <= nGrid; i++) {
      const y = (yMax * i) / nGrid;
      out += `<line x1="${L}" x2="${W - R}" y1="${ys(y).toFixed(1)}" y2="${ys(y).toFixed(1)}" stroke="#E2E8F0"/>`;
      out += `<text x="${L - 7}" y="${ys(y) + 4}" font-size="11" text-anchor="end" fill="#475569">${Math.round(100 * y)}%</text>`;
    }
    const xTicks = maxX <= 2 ? [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5] : [0, 1, 2, 3, 4, 5];
    for (const xt of xTicks) {
      const lbl = maxX <= 2 ? Math.round(xt * 12) + "m" : xt + "y";
      out += `<line x1="${xs(xt).toFixed(1)}" x2="${xs(xt).toFixed(1)}" y1="${T}" y2="${H - Bpad}" stroke="#F1F5F9"/>`;
      out += `<text x="${xs(xt).toFixed(1)}" y="${H - Bpad + 16}" font-size="11" text-anchor="middle" fill="#475569">${lbl}</text>`;
    }
    out += `<line x1="${L}" x2="${L}" y1="${T}" y2="${H - Bpad}" stroke="#64748B"/>`;
    out += `<line x1="${L}" x2="${W - R}" y1="${H - Bpad}" y2="${H - Bpad}" stroke="#64748B"/>`;
    out += `<text x="${(L + W - R) / 2}" y="${H - 5}" font-size="11.5" text-anchor="middle" fill="#334155">${esc(xLabel)}</text>`;

    for (const s of series) {
      const d = s.pts.map(([x, y], idx) => `${idx === 0 ? "M" : "L"}${xs(x).toFixed(1)},${ys(y).toFixed(1)}`).join("");
      out += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width || 2.4}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ""}/>`;
      if (!s.noDots) {
        for (const [x, y] of s.pts.slice(1)) {
          out += `<circle cx="${xs(x).toFixed(1)}" cy="${ys(y).toFixed(1)}" r="3.2" fill="${s.color}"/>`;
        }
      }
    }
    // Clean top legend strip
    let lx = L + 4;
    for (const s of series) {
      if (!s.label) continue;
      out += `<line x1="${lx}" x2="${lx + 16}" y1="10" y2="10" stroke="${s.color}" stroke-width="2.5" ${s.dash ? `stroke-dasharray="${s.dash}"` : ""}/>`;
      out += `<text x="${lx + 20}" y="13.5" font-size="11" fill="#1E293B" font-weight="600">${esc(s.label)}</text>`;
      lx += 26 + s.label.length * 6.4;
    }
    svgEl.innerHTML = out;
  }

  function renderWaterfall(el, contribs) {
    const maxAbs = Math.max(0.015, ...contribs.map((c) => Math.abs(c.delta)));
    el.innerHTML = contribs.slice(0, 8).map((c) => {
      const pos = c.delta >= 0;
      const w = Math.min(100, (100 * Math.abs(c.delta)) / maxAbs);
      const col = pos ? "var(--red)" : "var(--blue)";
      const sign = pos ? "+" : "−";
      return `<div class="wf-row">
        <div style="color:var(--ink);font-weight:500;">${esc(c.label)}</div>
        <div class="wf-bar-wrap"><div class="wf-bar" style="width:${w.toFixed(1)}%;background:${col};"></div></div>
        <div class="mono" style="text-align:right;color:${col};font-weight:700;">${sign}${(100 * Math.abs(c.delta)).toFixed(1)}%</div>
      </div>`;
    }).join("");
  }

  function renderCalPlot(svgEl, curves) {
    const W = 360, H = 260, L = 42, R = 16, T = 20, Bp = 38;
    const xs = (v) => L + ((W - L - R) * v);
    const ys = (v) => T + (H - T - Bp) * (1 - v);
    let maxV = 0.2;
    for (const c of curves) for (const pt of c.pts) maxV = Math.max(maxV, pt.pred, pt.obs);
    maxV = Math.min(1.0, Math.max(0.25, Math.ceil(maxV * 5) / 5));
    const sx = (v) => L + ((W - L - R) * v) / maxV;
    const sy = (v) => T + (H - T - Bp) * (1 - v / maxV);

    let s = `<line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(maxV)}" y2="${sy(maxV)}" stroke="#94A3B8" stroke-dasharray="4 3" stroke-width="1.5"/>`;
    for (let t = 0; t <= maxV + 1e-9; t += maxV / 4) {
      s += `<line x1="${L}" x2="${W - R}" y1="${sy(t)}" y2="${sy(t)}" stroke="#F1F5F9"/>`;
      s += `<text x="${L - 5}" y="${sy(t) + 3.5}" font-size="10" text-anchor="end" fill="#475569">${Math.round(100 * t)}%</text>`;
      s += `<text x="${sx(t)}" y="${H - Bp + 14}" font-size="10" text-anchor="middle" fill="#475569">${Math.round(100 * t)}%</text>`;
    }
    s += `<line x1="${L}" x2="${L}" y1="${T}" y2="${H - Bp}" stroke="#64748B"/><line x1="${L}" x2="${W - R}" y1="${H - Bp}" y2="${H - Bp}" stroke="#64748B"/>`;
    s += `<text x="${(L + W - R) / 2}" y="${H - 4}" font-size="11" text-anchor="middle" fill="#334155">Predicted Risk (%)</text>`;
    let lx = L + 4;
    for (const c of curves) {
      if (!c.pts || c.pts.length === 0) continue;
      const d = c.pts.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.pred).toFixed(1)},${sy(p.obs).toFixed(1)}`).join("");
      s += `<path d="${d}" fill="none" stroke="${c.color}" stroke-width="2.2"/>`;
      for (const p of c.pts) s += `<circle cx="${sx(p.pred).toFixed(1)}" cy="${sy(p.obs).toFixed(1)}" r="3.2" fill="${c.color}"/>`;
      s += `<text x="${lx}" y="12" font-size="10.5" fill="${c.color}" font-weight="700">${esc(c.label)}</text>`;
      lx += 16 + c.label.length * 6.5;
    }
    svgEl.innerHTML = s;
  }

  function renderDcaPlot(svgEl, curves) {
    const W = 360, H = 260, L = 44, R = 16, T = 20, Bp = 38;
    let maxPt = 0.6, minNb = -0.02, maxNb = 0.15;
    for (const c of curves) {
      for (const d of c.pts) {
        maxPt = Math.max(maxPt, d.pt);
        minNb = Math.min(minNb, d.val);
        maxNb = Math.max(maxNb, d.val);
      }
    }
    minNb = Math.max(-0.08, Math.floor(minNb * 20) / 20);
    maxNb = Math.min(0.7, Math.ceil(maxNb * 20) / 20 + 0.02);
    const sx = (pt) => L + ((W - L - R) * pt) / maxPt;
    const sy = (nb) => T + (H - T - Bp) * (1 - (nb - minNb) / (maxNb - minNb));

    let s = `<line x1="${L}" x2="${W - R}" y1="${sy(0)}" y2="${sy(0)}" stroke="#94A3B8" stroke-dasharray="4 3" stroke-width="1.3"/>`;
    for (let i = 0; i <= 4; i++) {
      const nb = minNb + ((maxNb - minNb) * i) / 4;
      s += `<text x="${L - 5}" y="${sy(nb) + 3.5}" font-size="10" text-anchor="end" fill="#475569">${nb.toFixed(2)}</text>`;
      const pt = (maxPt * i) / 4;
      s += `<text x="${sx(pt)}" y="${H - Bp + 14}" font-size="10" text-anchor="middle" fill="#475569">${Math.round(100 * pt)}%</text>`;
    }
    s += `<line x1="${L}" x2="${L}" y1="${T}" y2="${H - Bp}" stroke="#64748B"/><line x1="${L}" x2="${W - R}" y1="${H - Bp}" y2="${H - Bp}" stroke="#64748B"/>`;
    s += `<text x="${(L + W - R) / 2}" y="${H - 4}" font-size="11" text-anchor="middle" fill="#334155">Decision Threshold (%)</text>`;
    let lx = L + 4;
    for (const c of curves) {
      const filtered = c.pts.filter((d) => d.val >= minNb - 0.05 && d.val <= maxNb + 0.05);
      if (filtered.length < 2) continue;
      const path = filtered.map((d, i) => `${i === 0 ? "M" : "L"}${sx(d.pt).toFixed(1)},${sy(d.val).toFixed(1)}`).join("");
      s += `<path d="${path}" fill="none" stroke="${c.color}" stroke-width="${c.width || 2.1}" ${c.dash ? `stroke-dasharray="${c.dash}"` : ""}/>`;
      s += `<text x="${lx}" y="12" font-size="10" fill="${c.color}" font-weight="700">${esc(c.label)}</text>`;
      lx += 14 + c.label.length * 6.0;
    }
    svgEl.innerHTML = s;
  }

  // ------------------------------------------------------------------ TAB 1: WAITLIST LOGIC
  function readWaitlistForm() {
    const [prior, inact] = $("wPrior").value.split("_").map(Number);
    const clinOnly = $("wClinOnly").checked;
    return {
      age: +$("wAge").value,
      sex: $("wSex").value,
      hgt_cm: +$("wHgt").value,
      bmi: +$("wBmi").value,
      abo: $("wAbo").value,
      diabetes: +$("wDiab").value,
      func: $("wFunc").value,
      prior_tx: prior,
      inactive_init: inact,
      bili: +$("wBili").value,
      inr: +$("wInr").value,
      creat: +$("wCreat").value,
      na: +$("wNa").value,
      alb: +$("wAlb").value,
      dial_wk: +$("wDial").value,
      afp: $("wAfp").value,
      max_tumor_cm: +$("wTumCm").value,
      tumor_num: +$("wTumN").value,
      within_milan: +$("wMilan").value,
      has_exc_app: +$("wExc").value,
      era: $("wEra").value,
      region: +$("wReg").value,
      eth: clinOnly ? "White" : $("wEth").value,
      payer4: clinOnly ? "Private" : $("wPay").value,
      employed: clinOnly ? "Employed" : $("wEmp").value,
      educ: clinOnly ? "College or higher" : $("wEdu").value,
      citizen: clinOnly ? "US citizen" : $("wCit").value,
    };
  }

  function updateWaitlist() {
    const rec = readWaitlistForm();
    const spec = B.waitlist.model;
    const useAd = $("wUseAdapted").checked && adaptedHeads.waitlist;
    const head = useAd ? adaptedHeads.waitlist.adaptedHead : null;

    const r = E.predictRecord("waitlist", spec, rec, head);
    const rBase = useAd ? E.predictRecord("waitlist", spec, rec, null) : null;

    $("wMeldComputedNote").innerHTML =
      `Reconstructed Lab Scores: <b>MELD-Na = ${Math.round(r.meldNa)}</b> &middot; <b>MELD 3·0 = ${Math.round(r.meld3)}</b> ` +
      `(sex/albumin bonus: ${r.meld3 - r.meldNa >= 0 ? "+" : ""}${Math.round(r.meld3 - r.meldNa)} pts)`;

    // 12-month indices: edges [0,0.25,0.5,0.75,1.0,1.25,1.5] -> index 3 is 1.0y (12m), index 5 is 18m
    const pDDLT12 = r.cif[0][3], pDet12 = r.cif[1][3], pOth12 = r.cif[2][3];
    const pWait12 = Math.max(0, 1 - pDDLT12 - pDet12 - pOth12);
    // Expected waiting days remaining on list without DDLT over 365d (trapezoid across quarters 0..1.0y)
    let rmftDays = 0;
    const sAt = [1.0, ...[0, 1, 2, 3].map((k) => 1 - r.cif[0][k])];
    for (let k = 0; k < 4; k++) rmftDays += 0.25 * 0.5 * (sAt[k] + sAt[k + 1]) * 365.25;

    $("wKpiGrid").innerHTML = `
      <div class="kpi-card"><div class="kpi-lbl">12-Mo DDLT Probability</div><div class="kpi-val">${pct(pDDLT12)}</div><div class="kpi-sub">6m: ${pct(r.cif[0][1])} &middot; 18m: ${pct(r.cif[0][5])}</div></div>
      <div class="kpi-card red"><div class="kpi-lbl">12-Mo Death / Deterioration</div><div class="kpi-val">${pct(pDet12)}</div><div class="kpi-sub">6m: ${pct(r.cif[1][1])} &middot; 18m: ${pct(r.cif[1][5])}</div></div>
      <div class="kpi-card green"><div class="kpi-lbl">12-Mo LDLT / Other Exit</div><div class="kpi-val">${pct(pOth12)}</div><div class="kpi-sub">Still listed at 12m: ${pct(pWait12)}</div></div>
      <div class="kpi-card amber"><div class="kpi-lbl">365-Day RMFT (Days Waiting)</div><div class="kpi-val">${rmftDays.toFixed(0)} d</div><div class="kpi-sub">Expected days without DDLT / 1y</div></div>
    `;

    $("wBar12").innerHTML =
      `<div style="width:${(100 * pDDLT12).toFixed(1)}%;background:var(--blue)"></div>` +
      `<div style="width:${(100 * pDet12).toFixed(1)}%;background:var(--red)"></div>` +
      `<div style="width:${(100 * pOth12).toFixed(1)}%;background:var(--green)"></div>` +
      `<div style="flex:1;background:#CBD5E1"></div>`;

    const [q1, q2] = B.waitlist.validation.stratification_dropout.cutoffs;
    const pill = $("wTierPill");
    if (pDet12 <= q1) { pill.textContent = `Low Dropout Tier (<= ${pct(q1)})`; pill.className = "tier-pill tier-low"; }
    else if (pDet12 <= q2) { pill.textContent = `Intermediate Dropout Tier`; pill.className = "tier-pill tier-int"; }
    else { pill.textContent = `High Dropout Risk Tier (> ${pct(q2)})`; pill.className = "tier-pill tier-high"; }

    // Policy & Height Equity Insight counterfactual (Female vs 175.3cm Male median height + MELD 3.0 vs Baseline)
    const rBaseEra = E.predictRecord("waitlist", spec, { ...rec, era: "Baseline" }, head);
    let eqText = `<strong>Policy &amp; Structural Context:</strong> Predicted 12-mo DDLT under <b>${esc(rec.era)}</b> is <b>${pct(pDDLT12)}</b> vs <b>${pct(rBaseEra.cif[0][3])}</b> under pre-2019 Baseline DSA.`;
    if (rec.sex === "Female" && rec.hgt_cm < 168) {
      const rTall = E.predictRecord("waitlist", spec, { ...rec, hgt_cm: 175.3 }, head);
      eqText += ` Because HCC exception caps mask MELD 3·0 lab points when MELD-Na is &lt;15, candidate stature of <b>${rec.hgt_cm.toFixed(1)} cm</b> (cohort male median 175·3 cm) shifts 12-mo DDLT from <b>${pct(pDDLT12)}</b> to <b>${pct(rTall.cif[0][3])}</b> at matched male height.`;
    }
    if (useAd && rBase) {
      eqText += `<br><strong>Center EMR Adaptation Delta:</strong> Adapted model predicts 12-mo dropout <b>${pct(pDet12)}</b> vs National UNOS baseline <b>${pct(rBase.cif[1][3])}</b>.`;
    }
    $("wEquityInsight").innerHTML = eqText;

    const edges = B.waitlist.edges_years;
    const ptsDDLT = [[0, 0], ...edges.slice(1).map((x, k) => [x, r.cif[0][k]])];
    const ptsDet = [[0, 0], ...edges.slice(1).map((x, k) => [x, r.cif[1][k]])];
    const series = [
      { label: "DDLT", color: "#1F5FA8", pts: ptsDDLT },
      { label: "Waitlist Death/Det", color: "#C0392B", pts: ptsDet },
    ];
    if (useAd && rBase) {
      series.push({ label: "UNOS Death/Det", color: "#94A3B8", dash: "4 3", width: 1.8, noDots: true, pts: [[0, 0], ...edges.slice(1).map((x, k) => [x, rBase.cif[1][k]])] });
    }
    renderSvgCurve($("wSvgCurve"), { maxX: 1.5, xLabel: "Months from waitlist registration", series, yMaxFixed: 0.9 });

    const exp = E.explainRecord("waitlist", spec, rec, 1, 3, head);
    renderWaterfall($("wWaterfall"), exp.contribs);
  }

  $("wResetBtn").addEventListener("click", () => {
    $("wAge").value = 63; $("wSex").value = "Male"; $("wHgt").value = 172.7; $("wBmi").value = 28.9;
    $("wAbo").value = "O"; $("wDiab").value = 0; $("wFunc").value = "Normal/minimal limitation"; $("wPrior").value = "0_0";
    $("wBili").value = 1.4; $("wInr").value = 1.2; $("wCreat").value = 0.9; $("wNa").value = 137; $("wAlb").value = 3.3; $("wDial").value = 0;
    $("wAfp").value = 6; $("wTumCm").value = 2.0; $("wTumN").value = 1; $("wMilan").value = 1; $("wExc").value = 1;
    $("wEra").value = "MELD3.0"; $("wReg").value = 4; $("wEth").value = "White"; $("wPay").value = "Private";
    $("wEmp").value = "Employed"; $("wEdu").value = "College or higher"; $("wCit").value = "US citizen";
    $("wClinOnly").checked = false;
    updateWaitlist();
  });
  document.querySelectorAll("#tab-waitlist input, #tab-waitlist select").forEach((el) => el.addEventListener("input", updateWaitlist));

  // ------------------------------------------------------------------ TAB 2: POST-LT LOGIC
  function readPostForm() {
    const clinOnly = $("bClinOnly").checked;
    const donType = $("bDonType").value;
    const explOn = $("bExplOn").checked;
    return {
      age: +$("bAge").value,
      sex: $("bSex").value,
      hgt_cm: +$("bHgt").value,
      bmi: +$("bBmi").value,
      meld_tx: +$("bMeldTx").value,
      wait_days: +$("bWaitD").value,
      afp: $("bAfp").value,
      diabetes: +$("bDiab").value,
      func: $("bFunc").value,
      donor_type: donType,
      dcd: donType === "DCD" ? 1 : 0,
      living: donType === "Living" ? 1 : 0,
      donor_age: +$("bDonAge").value,
      cit_h: +$("bCit").value,
      distance_nm: +$("bDist").value,
      share: $("bShare").value,
      explant_avail: explOn ? 1 : 0,
      explant_max_cm: +$("bExCm").value,
      explant_tum_num: +$("bExN").value,
      explant_beyond_milan: +$("bExMilan").value,
      explant_vasc: $("bVasc").value,
      explant_diff: $("bDiff").value,
      era: $("bEra").value,
      region: +$("bReg").value,
      eth: clinOnly ? "White" : $("bEth").value,
      payer4: clinOnly ? "Private" : $("bPay").value,
      employed: clinOnly ? "Employed" : $("bEmp").value,
      educ: clinOnly ? "College or higher" : $("bEdu").value,
      citizen: clinOnly ? "US citizen" : $("bCitC").value,
    };
  }

  function updatePostLT() {
    $("bExplantBox").style.opacity = $("bExplOn").checked ? "1" : "0.45";
    const rec = readPostForm();
    const useAd = $("bUseAdapted").checked;
    const headOs = useAd && adaptedHeads.post_os ? adaptedHeads.post_os.adaptedHead : null;
    const headRec = useAd && adaptedHeads.post_recur ? adaptedHeads.post_recur.adaptedHead : null;

    const rOs = E.predictRecord("post_os", B.post_os.model, rec, headOs);
    const rRec = E.predictRecord("post_recur", B.post_recur.model, rec, headRec);

    // Horizon bins for 0.5y increments: 1y=1, 2y=3, 3y=5, 5y=9
    const os1 = 1 - (rOs.cif[0][1] + rOs.cif[1][1]);
    const os2 = 1 - (rOs.cif[0][3] + rOs.cif[1][3]);
    const os3 = 1 - (rOs.cif[0][5] + rOs.cif[1][5]);
    const os5 = 1 - (rOs.cif[0][9] + rOs.cif[1][9]);
    const mal5 = rOs.cif[0][9];
    const mal5Upper = Math.min(1 - os5, mal5 * B.post_os.unknown_cod_upper_factor);
    const rec5 = rRec.cif[0][9];
    const rec2 = rRec.cif[0][3];

    $("bKpiGrid").innerHTML = `
      <div class="kpi-card"><div class="kpi-lbl">5-Year Overall Survival</div><div class="kpi-val">${pct(os5)}</div><div class="kpi-sub">1y: ${pct(os1)} &middot; 2y: ${pct(os2)} &middot; 3y: ${pct(os3)}</div></div>
      <div class="kpi-card red"><div class="kpi-lbl">5-Year HCC Recurrence CIF</div><div class="kpi-val">${pct(rec5)}</div><div class="kpi-sub">2-y CIF: ${pct(rec2)} &middot; Mode: ${rec.explant_avail ? "Explant" : "Pre-LT"}</div></div>
      <div class="kpi-card amber"><div class="kpi-lbl">5-Year Malignancy Mortality</div><div class="kpi-val">${pct(mal5)}</div><div class="kpi-sub">Unknown-COD bound: up to ${pct(mal5Upper)}</div></div>
      <div class="kpi-card green"><div class="kpi-lbl">5-Year Non-Cancer Mortality</div><div class="kpi-val">${pct(rOs.cif[1][9])}</div><div class="kpi-sub">All-cause death 5y: ${pct(1 - os5)}</div></div>
    `;

    // Recurrence risk tier & surveillance cadence
    const pill = $("bRecTierPill");
    let schedTxt = "";
    if (rec5 < 0.05) {
      pill.textContent = "Low Recurrence Risk (<5% 5-y)"; pill.className = "tier-pill tier-low";
      schedTxt = "Low predicted 5-year HCC recurrence (&lt;5%): consistent with RETREAT 0–1 low-intensity protocol (annual cross-sectional chest/abdomen CT + AFP for years 1–3, then symptom/ultrasound follow-up).";
    } else if (rec5 < 0.15) {
      pill.textContent = "Intermediate Recurrence Risk (5–15% 5-y)"; pill.className = "tier-pill tier-int";
      schedTxt = "Intermediate predicted 5-year HCC recurrence (5–15%): multiphasic contrast CT/MRI abdomen + chest CT + AFP every 6 months for 2–3 years, then every 6–12 months through year 5.";
    } else {
      pill.textContent = "High Recurrence Risk (>=15% 5-y)"; pill.className = "tier-pill tier-high";
      schedTxt = "High predicted 5-year HCC recurrence (&ge;15%): intensive cross-sectional CT/MRI + chest CT + AFP every 3–4 months for years 1–2, every 6 months through year 5; evaluate mTOR-inhibitor immunosuppression & adjuvant trial eligibility.";
    }
    $("bSurvGuidance").innerHTML = `<strong>Precision Surveillance Guidance:</strong> ${schedTxt}`;

    // DCD vs DBD Counterfactual Table
    const recDBD = { ...rec, donor_type: "DBD", dcd: 0, living: 0 };
    const recDCD = { ...rec, donor_type: "DCD", dcd: 1, living: 0 };
    const oDBD = E.predictRecord("post_os", B.post_os.model, recDBD, headOs);
    const oDCD = E.predictRecord("post_os", B.post_os.model, recDCD, headOs);
    const cDBD = E.predictRecord("post_recur", B.post_recur.model, recDBD, headRec);
    const cDCD = E.predictRecord("post_recur", B.post_recur.model, recDCD, headRec);
    const dbd5OS = 1 - (oDBD.cif[0][9] + oDBD.cif[1][9]), dcd5OS = 1 - (oDCD.cif[0][9] + oDCD.cif[1][9]);
    const dbd2OS = 1 - (oDBD.cif[0][3] + oDBD.cif[1][3]), dcd2OS = 1 - (oDCD.cif[0][3] + oDCD.cif[1][3]);
    const dbd5Rec = cDBD.cif[0][9], dcd5Rec = cDCD.cif[0][9];

    $("bCounterTbl").innerHTML = `
      <tr><th>Counterfactual Organ Type</th><th class="num">2-Year OS</th><th class="num">5-Year OS</th><th class="num">5-Year Recurrence</th><th class="num">5-Year Malignancy Death</th></tr>
      <tr><td><b>DBD Donor</b> (Brain-dead reference)</td><td class="num">${pct(dbd2OS)}</td><td class="num">${pct(dbd5OS)}</td><td class="num">${pct(dbd5Rec)}</td><td class="num">${pct(oDBD.cif[0][9])}</td></tr>
      <tr><td><b>DCD Donor</b> (Donation after circulatory death)</td><td class="num">${pct(dcd2OS)}</td><td class="num">${pct(dcd5OS)}</td><td class="num">${pct(dcd5Rec)}</td><td class="num">${pct(oDCD.cif[0][9])}</td></tr>
      <tr><td><i>Net DCD vs DBD Delta</i></td><td class="num">${((dcd2OS - dbd2OS) * 100).toFixed(1)}%</td><td class="num">${((dcd5OS - dbd5OS) * 100).toFixed(1)}%</td><td class="num">${((dcd5Rec - dbd5Rec) * 100).toFixed(1)}%</td><td class="num">${((oDCD.cif[0][9] - oDBD.cif[0][9]) * 100).toFixed(1)}%</td></tr>
    `;

    const edges = B.post_os.edges_years;
    renderSvgCurve($("bSvgCurve"), {
      maxX: 5.0,
      xLabel: "Years after liver transplantation",
      yMaxFixed: 1.0,
      series: [
        { label: "Overall Survival", color: "#1F5FA8", pts: [[0, 1.0], ...edges.slice(1).map((x, k) => [x, 1 - (rOs.cif[0][k] + rOs.cif[1][k])])] },
        { label: "HCC Recurrence CIF", color: "#C0392B", pts: [[0, 0.0], ...edges.slice(1).map((x, k) => [x, rRec.cif[0][k]])] },
        { label: "Malignancy Death", color: "#6D28D9", pts: [[0, 0.0], ...edges.slice(1).map((x, k) => [x, rOs.cif[0][k]])] },
      ],
    });

    const exp = E.explainRecord("post_recur", B.post_recur.model, rec, 0, 9, headRec);
    renderWaterfall($("bWaterfall"), exp.contribs);
  }

  $("bResetBtn").addEventListener("click", () => {
    $("bAge").value = 63; $("bSex").value = "Male"; $("bHgt").value = 172.7; $("bBmi").value = 28.9;
    $("bMeldTx").value = 14; $("bWaitD").value = 218; $("bAfp").value = 6; $("bDiab").value = 0; $("bFunc").value = "Normal/minimal limitation";
    $("bDonType").value = "DBD"; $("bDonAge").value = 46; $("bCit").value = 6.0; $("bDist").value = 85; $("bShare").value = "Local";
    $("bExplOn").checked = true; $("bExCm").value = 2.0; $("bExN").value = 1; $("bExMilan").value = 0; $("bVasc").value = "None"; $("bDiff").value = "Moderate";
    $("bEra").value = "MELD3.0"; $("bReg").value = 4; $("bEth").value = "White"; $("bPay").value = "Private";
    $("bEmp").value = "Employed"; $("bEdu").value = "College or higher"; $("bCitC").value = "US citizen";
    $("bClinOnly").checked = false;
    updatePostLT();
  });
  document.querySelectorAll("#tab-postlt input, #tab-postlt select").forEach((el) => el.addEventListener("input", updatePostLT));

  // ------------------------------------------------------------------ TAB 3: EMR TRANSFER LEARNING
  let emrCohort = [];
  let latestTLResult = null;

  function updateCohortSummary() {
    const arm = $("tlArm").value;
    if (emrCohort.length === 0) {
      $("tlCohortSummary").textContent = "No EMR cohort loaded yet. Load your CSV, append EMR rows, or click \"Load Synthetic Hospital Cohort\".";
      return;
    }
    const ev1 = emrCohort.filter((r) => r.event_code === 1).length;
    const ev2 = emrCohort.filter((r) => r.event_code === 2).length;
    const cen = emrCohort.filter((r) => r.event_code === 0).length;
    const times = emrCohort.map((r) => r.time_years * 12).sort((a, b) => a - b);
    const medM = times[Math.floor(times.length / 2)];
    const lbl1 = arm === "waitlist" ? "DDLT" : arm === "post_os" ? "Malignancy deaths" : "HCC recurrences";
    const lbl2 = arm === "waitlist" ? "Waitlist deaths" : arm === "post_os" ? "Non-cancer deaths" : "Death w/o rec";
    $("tlCohortSummary").innerHTML =
      `Loaded EMR Cohort: <b>n = ${emrCohort.length}</b> patients &middot; Median f/u <b>${medM.toFixed(1)} mo</b> &middot; ` +
      `${lbl1}: <b>${ev1}</b> &middot; ${lbl2}: <b>${ev2}</b> &middot; Censored: <b>${cen}</b>`;
  }

  function generateSyntheticHospitalCohort(armKey, n = 240) {
    // Deterministic seeded PRNG so demo is reproducible
    let seed = 133742;
    const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
    const randn = () => Math.sqrt(-2 * Math.log(Math.max(rnd(), 1e-6))) * Math.cos(2 * Math.PI * rnd());

    const rows = [];
    const maxY = armKey === "waitlist" ? 1.5 : 5.0;
    const spec = B[armKey].model;
    const edges = B[armKey].edges_years;

    for (let i = 0; i < n; i++) {
      const rec = {
        age: Math.round(62 + randn() * 6.5),
        sex: rnd() < 0.28 ? "Female" : "Male",
        hgt_cm: +(171 + randn() * 9).toFixed(1),
        bmi: +(29.5 + randn() * 4.5).toFixed(1),
        meld_na: Math.round(12 + rnd() * 14),
        meld_tx: Math.round(12 + rnd() * 16),
        meld3: Math.round(13 + rnd() * 14),
        afp: Math.round(Math.exp(2.2 + randn() * 1.4)),
        max_tumor_cm: +(2.1 + Math.abs(randn() * 1.1)).toFixed(1),
        tumor_num: rnd() < 0.7 ? 1 : 2,
        within_milan: rnd() < 0.78 ? 1 : 0,
        dcd: rnd() < 0.42 ? 1 : 0, // High-DCD center shift!
        donor_age: Math.round(48 + randn() * 13),
        cit_h: +(8.2 + Math.abs(randn() * 2.5)).toFixed(1),
        explant_avail: 1,
        explant_max_cm: +(2.4 + Math.abs(randn() * 1.3)).toFixed(1),
        explant_tum_num: rnd() < 0.65 ? 1 : 2,
        explant_beyond_milan: rnd() < 0.38 ? 1 : 0,
        explant_vasc: rnd() < 0.22 ? "Microvascular" : rnd() < 0.05 ? "Macrovascular" : "None",
        explant_diff: rnd() < 0.14 ? "Poor" : rnd() < 0.22 ? "Complete Tumor Necrosis" : "Moderate",
        era: "MELD3.0",
        region: 5,
        eth: rnd() < 0.35 ? "Hispanic" : rnd() < 0.10 ? "Black" : "White",
        payer4: rnd() < 0.45 ? "Public" : "Private",
      };
      // Simulate institutional shift (+0.75 log-hazard baseline shift & stronger vascular invasion/MELD shift)
      const pred = E.predictRecord(armKey, spec, rec, null);
      const shiftBoost = armKey === "post_recur" ? (rec.dcd ? 1.15 : 0.25) + (rec.explant_vasc !== "None" ? 0.90 : 0.0) : (rec.dcd ? 0.55 : 0.40);
      const pEnd = clamp(1 - Math.exp(-Math.exp(Math.log(Math.max(1 - pred.surv[pred.surv.length - 1], 0.03)) + shiftBoost)), 0.02, 0.92);
      const u = rnd();
      const censT = 0.4 + rnd() * (maxY - 0.35);
      let tEv = maxY * Math.pow(rnd(), 0.9);
      let evCode = 0;
      if (u < pEnd && tEv <= censT) {
        evCode = armKey === "waitlist" ? (rnd() < 0.55 ? 2 : 1) : (rnd() < 0.72 ? 1 : 2);
        rec.time_years = +Math.max(0.08, tEv).toFixed(2);
      } else {
        evCode = 0;
        rec.time_years = +censT.toFixed(2);
      }
      rec.event_code = evCode;
      rows.push(rec);
    }
    return rows;
  }

  function parseEmrCsv(text) {
    const lines = text.trim().split(/\r?\n/).filter((l) => l.trim());
    if (lines.length < 2) return [];
    const sep = lines[0].includes("\t") ? "\t" : ",";
    const hdr = lines[0].split(sep).map((h) => h.trim().toLowerCase().replace(/[\s\-]+/g, "_"));
    const rows = [];
    for (let i = 1; i < lines.length; i++) {
      const cells = lines[i].split(sep).map((c) => c.trim());
      if (cells.length !== hdr.length) continue;
      const obj = {};
      hdr.forEach((h, idx) => (obj[h] = cells[idx]));
      // Smart alias resolution
      const tMon = +(obj.time_months ?? obj.followup_months ?? obj.months ?? (obj.time_years ? +obj.time_years * 12 : NaN));
      const tYr = Number.isFinite(tMon) ? tMon / 12.0 : +(obj.time_years ?? obj.os_y ?? obj.recur_y ?? 1.0);
      const ev = +(obj.event_code ?? obj.event ?? obj.outcome ?? obj.status ?? 0);
      rows.push({
        age: +(obj.age ?? obj.age_y ?? 63),
        sex: (obj.sex || "").toLowerCase().startsWith("f") || +obj.female === 1 ? "Female" : "Male",
        hgt_cm: +(obj.hgt_cm ?? obj.height_cm ?? 172.7),
        bmi: +(obj.bmi ?? 28.9),
        meld_na: +(obj.meld_na ?? obj.meld ?? obj.meld_tx ?? 12),
        meld_tx: +(obj.meld_tx ?? obj.meld ?? 14),
        meld3: +(obj.meld3 ?? obj.meld ?? 13),
        afp: obj.afp ?? 6,
        max_tumor_cm: +(obj.max_tumor_cm ?? obj.explant_max_cm ?? 2.0),
        within_milan: +(obj.within_milan ?? (obj.beyond_milan === "1" ? 0 : 1)),
        dcd: +(obj.dcd ?? 0),
        donor_age: +(obj.donor_age ?? 46),
        cit_h: +(obj.cit_h ?? 6.0),
        explant_avail: +(obj.explant_avail ?? (obj.explant_vasc || obj.explant_max_cm ? 1 : 0)),
        explant_max_cm: +(obj.explant_max_cm ?? 2.0),
        explant_beyond_milan: +(obj.explant_beyond_milan ?? obj.beyond_milan ?? 0),
        explant_vasc: obj.explant_vasc || obj.vasc_inv || "None",
        explant_diff: obj.explant_diff || "Moderate",
        era: obj.era || "MELD3.0",
        region: +(obj.region ?? 4),
        eth: obj.eth || obj.race || "White",
        payer4: obj.payer4 || obj.payer || "Private",
        time_years: Math.max(0.02, Number.isFinite(tYr) ? tYr : 1.0),
        event_code: Number.isFinite(ev) ? ev : 0,
      });
    }
    return rows;
  }

  $("tlDemoBtn").addEventListener("click", () => {
    emrCohort = generateSyntheticHospitalCohort($("tlArm").value, 240);
    updateCohortSummary();
  });

  $("tlClearBtn").addEventListener("click", () => {
    emrCohort = [];
    latestTLResult = null;
    $("tlResultsArea").innerHTML = "";
    $("tlDiagRow").style.display = "none";
    $("tlActivateBtn").disabled = true;
    $("tlExportWeightsBtn").disabled = true;
    updateCohortSummary();
  });

  $("tlDownloadTpl").addEventListener("click", () => {
    const csv = [
      "age,sex,hgt_cm,bmi,meld,afp,dcd,cit_h,explant_avail,explant_max_cm,explant_beyond_milan,explant_vasc,explant_diff,eth,payer4,region,time_months,event_code",
      "64,Male,175,28.4,14,18,0,6.2,1,2.5,0,None,Moderate,White,Private,4,36,0",
      "61,Female,159,31.0,16,240,1,9.5,1,4.2,1,Microvascular,Poor,Hispanic,Medicaid,5,18,1",
    ].join("\n");
    const blob = new Blob([csv], { type: "text/csv" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "emr_hcc_transfer_template.csv";
    a.click();
  });

  $("tlFile").addEventListener("change", (ev) => {
    const file = ev.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      emrCohort = emrCohort.concat(parseEmrCsv(String(reader.result)));
      updateCohortSummary();
    };
    reader.readAsText(file);
  });

  $("tlAddOneBtn").addEventListener("click", () => {
    emrCohort.push({
      age: +$("emAge").value,
      meld_tx: +$("emMeld").value,
      meld_na: +$("emMeld").value,
      meld3: +$("emMeld").value,
      afp: +$("emAfp").value,
      dcd: +$("emDcd").value,
      explant_avail: 1,
      explant_vasc: $("emVasc").value,
      explant_beyond_milan: +$("emBeyond").value,
      within_milan: +$("emBeyond").value === 1 ? 0 : 1,
      era: "MELD3.0",
      time_years: Math.max(0.05, +$("emMonths").value / 12.0),
      event_code: +$("emEvent").value,
    });
    updateCohortSummary();
  });

  $("tlLambda").addEventListener("input", () => {
    $("tlLamVal").textContent = $("tlLambda").value;
  });

  $("tlRunBtn").addEventListener("click", () => {
    const armKey = $("tlArm").value;
    if (emrCohort.length < 10) {
      $("tlResultsArea").innerHTML = `<div class="banner warn">Please load at least 10 EMR patients (click "Load Synthetic Hospital Cohort" or upload a CSV) before running adaptation.</div>`;
      return;
    }
    const mode = $("tlMethod").value;
    const lam = +$("tlLambda").value;
    const t0 = performance.now();
    latestTLResult = E.runTransferPipeline(armKey, B[armKey].model, B[armKey].edges_years, emrCohort, { mode, priorStrength: lam });
    const dt = (performance.now() - t0).toFixed(0);
    const m = latestTLResult.metrics;

    $("tlResultsArea").innerHTML = `
      <div class="banner privacy" style="margin-bottom:8px;">
        Completed <strong>${esc(latestTLResult.cvUsed)}</strong> client-side on <b>n = ${latestTLResult.nTotal}</b> EMR cases in <b>${dt} ms</b> (&lambda; = ${lam}).
      </div>
      <table class="data-tbl">
        <tr><th>Model Stage</th><th class="num">Cohort n (Events)</th><th class="num">Harrell C-index</th><th class="num">Brier Score</th><th class="num">Interval Log-Loss</th><th class="num">O:E Ratio (Ideal 1·00)</th></tr>
        <tr><td>Baseline UNOS National Prior</td><td class="num">${m.unos.nTotal} (${m.unos.events})</td><td class="num">${fmt(m.unos.cIndex, 3)}</td><td class="num">${fmt(m.unos.brier, 4)}</td><td class="num">${fmt(m.unos.logLoss, 4)}</td><td class="num">${fmt(m.unos.oe, 2)}</td></tr>
        <tr><td>Slope + Intercept Recalibrated</td><td class="num">${m.recal.nTotal} (${m.recal.events})</td><td class="num">${fmt(m.recal.cIndex, 3)}</td><td class="num">${fmt(m.recal.brier, 4)}</td><td class="num">${fmt(m.recal.logLoss, 4)}</td><td class="num">${fmt(m.recal.oe, 2)}</td></tr>
        <tr><td><b>Adapted Local Model (${esc(mode)})</b></td><td class="num">${m.adapted.nTotal} (${m.adapted.events})</td><td class="num"><b>${fmt(m.adapted.cIndex, 3)}</b></td><td class="num"><b>${fmt(m.adapted.brier, 4)}</b></td><td class="num"><b>${fmt(m.adapted.logLoss, 4)}</b></td><td class="num"><b>${fmt(m.adapted.oe, 2)}</b></td></tr>
      </table>
    `;

    $("tlDiagRow").style.display = "grid";
    renderCalPlot($("tlSvgCal"), [
      { label: "UNOS Base", color: "#94A3B8", pts: m.unos.calCurve },
      { label: "Adapted Center", color: "#15803D", pts: m.adapted.calCurve },
    ]);
    renderDcaPlot($("tlSvgDca"), [
      { label: "Adapted Center", color: "#15803D", width: 2.5, pts: m.adapted.dca.map((d) => ({ pt: d.pt, val: d.model })) },
      { label: "UNOS Base", color: "#1F5FA8", dash: "4 3", pts: m.unos.dca.map((d) => ({ pt: d.pt, val: d.model })) },
      { label: "Treat All", color: "#C0392B", dash: "2 2", width: 1.5, pts: m.adapted.dca.map((d) => ({ pt: d.pt, val: d.treatAll })) },
    ]);

    $("tlDriftTable").innerHTML = `<table class="data-tbl"><tr><th>Feature</th><th class="num">UNOS w</th><th class="num">Local w</th><th class="num">&Delta;w</th></tr>` +
      latestTLResult.topDrifts.slice(0, 8).map((d) => `<tr><td class="mono">${esc(d.feature)}</td><td class="num">${d.w_unos}</td><td class="num">${d.w_local}</td><td class="num" style="color:${d.delta >= 0 ? "var(--red)" : "var(--blue)"};font-weight:700;">${d.delta >= 0 ? "+" : ""}${d.delta}</td></tr>`).join("") +
      `</table>`;

    $("tlActivateBtn").disabled = false;
    $("tlExportWeightsBtn").disabled = false;
  });

  $("tlActivateBtn").addEventListener("click", () => {
    if (!latestTLResult) return;
    adaptedHeads[latestTLResult.armKey] = {
      armKey: latestTLResult.armKey,
      mode: latestTLResult.mode,
      nTotal: latestTLResult.nTotal,
      adaptedHead: latestTLResult.adaptedHead,
      timestamp: latestTLResult.timestamp,
    };
    saveAdaptedStorage();
    if (latestTLResult.armKey === "waitlist") $("wUseAdapted").checked = true;
    else $("bUseAdapted").checked = true;
    updateWaitlist();
    updatePostLT();
    $("tlResultsArea").insertAdjacentHTML("afterbegin", `<div class="banner info" style="margin-bottom:8px;"><strong>Activated:</strong> Adapted local weights for <b>${esc(latestTLResult.armKey)}</b> are now live in the Calculator and persisted in browser storage.</div>`);
  });

  $("tlExportWeightsBtn").addEventListener("click", () => {
    if (!latestTLResult) return;
    const payload = { zero_phi_weights_only: true, ...latestTLResult };
    delete payload.metrics; // strictly checkpoint & drift metadata
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `hcc_adapted_weights_${latestTLResult.armKey}.json`;
    a.click();
  });

  $("tlImportWeightsFile").addEventListener("change", (ev) => {
    const f = ev.target.files[0];
    if (!f) return;
    const rd = new FileReader();
    rd.onload = () => {
      try {
        const obj = JSON.parse(String(rd.result));
        if (!obj.armKey || !obj.adaptedHead) throw new Error("Invalid weights schema");
        adaptedHeads[obj.armKey] = obj;
        saveAdaptedStorage();
        updateWaitlist();
        updatePostLT();
      } catch (err) {
        alert("Failed to import weights JSON: " + err.message);
      }
    };
    rd.readAsText(f);
  });

  $("tlResetWeightsBtn").addEventListener("click", () => {
    adaptedHeads = {};
    saveAdaptedStorage();
    updateWaitlist();
    updatePostLT();
  });

  // ------------------------------------------------------------------ TAB 4: NATIONAL VALIDATION
  function initValidationTab() {
    const wv = B.waitlist.validation;
    const bv = B.post_os.validation;
    const rv = B.post_recur.validation;

    $("valBenchTbl").innerHTML = `
      <table class="data-tbl">
        <tr><th>Clinical Endpoint &amp; Cohort</th><th class="num">DeepLogHaz-CR C-index (5-CV)</th><th class="num">DeepLogHaz AUROC</th><th class="num">LightGBM AUC</th><th class="num">XGBoost AUC</th><th class="num">Cal Slope</th></tr>
        <tr><td>Waitlist DDLT 12m (Temporal MELD 3·0)</td><td class="num">${wv.cv5_cindex_ddlt[0].toFixed(3)} &plusmn; ${wv.cv5_cindex_ddlt[1].toFixed(3)}</td><td class="num">${wv.temporal_meld30_ddlt_12m.auroc.toFixed(3)}</td><td class="num">—</td><td class="num">—</td><td class="num">${wv.temporal_meld30_ddlt_12m.cal_slope.toFixed(2)}</td></tr>
        <tr><td>Waitlist Dropout 12m (Temporal MELD 3·0)</td><td class="num">${wv.cv5_cindex_death_det[0].toFixed(3)} &plusmn; ${wv.cv5_cindex_death_det[1].toFixed(3)}</td><td class="num">${wv.temporal_meld30_death_det_12m.auroc.toFixed(3)}</td><td class="num">${wv.gbdt_benchmark_det_12m.lgb_auc.toFixed(3)}</td><td class="num">${wv.gbdt_benchmark_det_12m.xgb_auc.toFixed(3)}</td><td class="num">${wv.temporal_meld30_death_det_12m.cal_slope.toFixed(2)}</td></tr>
        <tr><td>Post-LT Overall Survival 2y (Temporal 2020+)</td><td class="num">${bv.cv5_cindex_os[0].toFixed(3)} &plusmn; ${bv.cv5_cindex_os[1].toFixed(3)}</td><td class="num">${bv.temporal_2020plus_os_2y.auroc.toFixed(3)}</td><td class="num">—</td><td class="num">—</td><td class="num">${bv.temporal_2020plus_os_2y.cal_slope.toFixed(2)}</td></tr>
        <tr><td>Post-LT Overall Survival 5y (Mature >=5y)</td><td class="num">${bv.cv5_cindex_os[0].toFixed(3)}</td><td class="num">${bv.oof_os_5y.auroc.toFixed(3)}</td><td class="num">${bv.gbdt_benchmark_os_5y.lgb_auc.toFixed(3)}</td><td class="num">${bv.gbdt_benchmark_os_5y.xgb_auc.toFixed(3)}</td><td class="num">${bv.oof_os_5y.cal_slope.toFixed(2)}</td></tr>
        <tr><td>Post-LT Malignancy Death 5y (Mature)</td><td class="num">${bv.cv5_cindex_malig_death[0].toFixed(3)}</td><td class="num">${bv.oof_malig_death_5y.auroc.toFixed(3)}</td><td class="num">—</td><td class="num">—</td><td class="num">${bv.oof_malig_death_5y.cal_slope.toFixed(2)}</td></tr>
        <tr><td>Post-LT HCC Recurrence 5y (All / Explant)</td><td class="num">${rv.cv5_cindex_recur_all[0].toFixed(3)} / <b>${rv.cv5_cindex_recur_explant[0].toFixed(3)}</b></td><td class="num">${rv.oof_recur_5y.auroc.toFixed(3)}</td><td class="num">${rv.gbdt_benchmark_recur_5y.lgb_auc.toFixed(3)}</td><td class="num">${rv.gbdt_benchmark_recur_5y.xgb_auc.toFixed(3)}</td><td class="num">${rv.oof_recur_5y.cal_slope.toFixed(2)}</td></tr>
      </table>
      <p class="note" style="margin-top:8px;">Trained on Apple M4 Max PyTorch MPS GPU alongside 10-core LightGBM &amp; XGBoost benchmarks. Horizon classification metrics restricted strictly to cohorts with potential follow-up &ge;&tau; to prevent censoring bias.</p>
    `;

    function drawNationalArm(key) {
      document.querySelectorAll(".val-km-btn").forEach((b) => {
        b.classList.toggle("active", b.dataset.arm === key);
      });
      let strat, evalObj, shapList, xLbl, isSurv = false;
      if (key === "waitlist_det") {
        strat = wv.stratification_dropout;
        evalObj = wv.temporal_meld30_death_det_12m;
        shapList = wv.gbdt_benchmark_det_12m.shap_top;
        xLbl = "Years from listing (18-mo CIF)";
      } else if (key === "post_os") {
        strat = bv.stratification_os;
        evalObj = bv.oof_os_5y;
        shapList = bv.gbdt_benchmark_os_5y.shap_top;
        xLbl = "Years post-transplant (KM Overall Survival)";
        isSurv = true;
      } else {
        strat = rv.stratification_recur;
        evalObj = rv.oof_recur_5y;
        shapList = rv.gbdt_benchmark_recur_5y.shap_top;
        xLbl = "Years post-transplant (Recurrence CIF)";
      }

      const g = strat.grid_years;
      const tLow = strat.tiers["Low risk"], tInt = strat.tiers["Intermediate risk"], tHigh = strat.tiers["High risk"];
      renderSvgCurve($("valSvgKm"), {
        maxX: g[g.length - 1],
        xLabel: xLbl,
        yMaxFixed: isSurv ? 1.0 : Math.min(0.65, Math.max(0.25, Math.ceil(Math.max(...tHigh.curve) / 10) / 10)),
        series: [
          { label: `Low (${tLow.at_horizon_pct}%)`, color: "#15803D", noDots: true, pts: g.map((x, i) => [x, tLow.curve[i] / 100]) },
          { label: `Interm (${tInt.at_horizon_pct}%)`, color: "#D97706", noDots: true, pts: g.map((x, i) => [x, tInt.curve[i] / 100]) },
          { label: `High (${tHigh.at_horizon_pct}%)`, color: "#C0392B", noDots: true, pts: g.map((x, i) => [x, tHigh.curve[i] / 100]) },
        ],
      });
      $("valKmNote").textContent = `5-Fold OOF stratification log-rank p = ${strat.logrank_p.toExponential(2)} | Cohort counts: Low n=${tLow.n.toLocaleString()}, Intermediate n=${tInt.n.toLocaleString()}, High n=${tHigh.n.toLocaleString()}.`;

      const maxSh = Math.max(0.01, ...shapList.map((s) => s.mean_abs_shap));
      $("valShapBox").innerHTML = shapList.slice(0, 10).map((s) =>
        `<div class="wf-row"><div class="mono">${esc(s.feature)}</div><div class="wf-bar-wrap"><div class="wf-bar" style="width:${(100 * s.mean_abs_shap / maxSh).toFixed(1)}%;background:var(--navy);"></div></div><div class="mono" style="text-align:right;">${s.mean_abs_shap.toFixed(3)}</div></div>`
      ).join("");

      renderCalPlot($("valSvgCal"), [{ label: "OOF / Holdout Cal", color: "#1F5FA8", pts: evalObj.cal_curve }]);
      renderDcaPlot($("valSvgDca"), [
        { label: "DeepLogHaz-CR", color: "#1F5FA8", width: 2.4, pts: evalObj.dca.map((d) => ({ pt: d.pt, val: d.model })) },
        { label: "Treat All", color: "#C0392B", dash: "4 3", width: 1.5, pts: evalObj.dca.map((d) => ({ pt: d.pt, val: d.treat_all })) },
      ]);
    }

    document.querySelectorAll(".val-km-btn").forEach((b) => {
      b.addEventListener("click", () => drawNationalArm(b.dataset.arm));
    });
    drawNationalArm("post_recur");
  }

  refreshAdaptedStatus();
  updateWaitlist();
  updatePostLT();
  updateCohortSummary();
  initValidationTab();
})();
