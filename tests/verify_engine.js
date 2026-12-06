const fs = require("fs");
const path = require("path");
const assert = require("assert");

const ROOT = path.resolve(__dirname, "..");
const bundle = JSON.parse(fs.readFileSync(path.join(ROOT, "data", "hcc_model_bundle.json"), "utf8"));
const E = require(path.join(ROOT, "assets", "engine.js"));

// 1. Validate zero-PHI & schema invariants
assert(bundle.metadata.cohortA_n === 24749, "Cohort A N mismatch");
assert(bundle.metadata.cohortB_n === 22045, "Cohort B N mismatch");
assert(bundle.metadata.cohortB_malig_n === 20367, "Cohort B malig N mismatch");

// 2. Validate Waitlist predictions & MELD 3.0 sex/height/AFP sensitivity
const refMale = { age: 63, sex: "Male", hgt_cm: 175.3, bmi: 28.9, bili: 1.4, inr: 1.2, creat: 0.9, na: 137, alb: 3.3, dial_wk: 0, afp: 6, max_tumor_cm: 2.0, tumor_num: 1, within_milan: 1, has_exc_app: 1, era: "MELD3.0", region: 4, eth: "White", payer4: "Private", employed: "Employed", educ: "College or higher", citizen: "US citizen" };
const highRiskWoman = { ...refMale, sex: "Female", hgt_cm: 158.0, bili: 4.5, inr: 1.7, alb: 2.5, afp: 450, within_milan: 0, eth: "Black", payer4: "Medicaid" };

const p1 = E.predictRecord("waitlist", bundle.waitlist.model, refMale);
const p2 = E.predictRecord("waitlist", bundle.waitlist.model, highRiskWoman);
console.log("Waitlist Ref Male 12m DDLT/Death:", (100 * p1.cif[0][3]).toFixed(1) + "% /", (100 * p1.cif[1][3]).toFixed(1) + "%");
console.log("Waitlist HighRisk Female 12m DDLT/Death:", (100 * p2.cif[0][3]).toFixed(1) + "% /", (100 * p2.cif[1][3]).toFixed(1) + "%");
assert(p1.cif[0][3] > 0 && p1.cif[0][3] < 1, "Invalid DDLT CIF");
assert(p2.cif[1][3] > p1.cif[1][3], "High-risk patient should have higher waitlist dropout risk");

// 3. Validate Post-LT OS + Explant Recurrence discrimination (Low vs High RETREAT profile)
const postLow = { age: 62, sex: "Female", hgt_cm: 162, bmi: 27, meld_tx: 11, afp: 4, dcd: 0, living: 0, donor_age: 35, cit_h: 5.0, distance_nm: 40, share: "Local", explant_avail: 1, explant_max_cm: 0, explant_tum_num: 0, explant_beyond_milan: 0, explant_vasc: "None", explant_diff: "Complete Tumor Necrosis", era: "MELD3.0", region: 5, eth: "White", payer4: "Private", employed: "Employed", educ: "College or higher", citizen: "US citizen" };
const postHigh = { ...postLow, sex: "Male", afp: 650, dcd: 1, donor_age: 64, cit_h: 11.5, explant_max_cm: 5.5, explant_tum_num: 4, explant_beyond_milan: 1, explant_vasc: "Macrovascular", explant_diff: "Poor", payer4: "Medicaid" };

const rLow = E.predictRecord("post_recur", bundle.post_recur.model, postLow);
const rHigh = E.predictRecord("post_recur", bundle.post_recur.model, postHigh);
console.log("Post-LT 5y Recurrence Low vs High:", (100 * rLow.cif[0][9]).toFixed(2) + "% vs", (100 * rHigh.cif[0][9]).toFixed(2) + "%");
assert(rHigh.cif[0][9] > rLow.cif[0][9] * 2.5, "Expected strong discrimination between Complete Necrosis vs Macrovascular Beyond-Milan explant");

// 4A. Low-event regime: verify Event-Adaptive Prior Shrinkage protects C-index while fixing O:E
let seed = 9999;
const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
const synLow = [];
for (let i = 0; i < 220; i++) {
  const highVasc = rnd() < 0.30;
  const rec = { ...postLow, age: 55 + Math.floor(rnd() * 18), afp: highVasc ? 250 : 12, explant_vasc: highVasc ? "Microvascular" : "None", explant_beyond_milan: highVasc ? 1 : 0 };
  const baseP = E.predictRecord("post_recur", bundle.post_recur.model, rec).cif[0][9];
  const shiftedP = Math.min(0.85, baseP * (highVasc ? 3.2 : 2.2));
  const hit = rnd() < shiftedP;
  synLow.push({ ...rec, time_years: hit ? +(0.3 + rnd() * 4.2).toFixed(2) : +(1.2 + rnd() * 3.8).toFixed(2), event_code: hit ? 1 : 0 });
}

const t0 = Date.now();
const tlRes = E.runTransferPipeline("post_recur", bundle.post_recur.model, bundle.post_recur.edges_years, synLow, { mode: "prior_ridge_tl", priorStrength: 15 });
const dt = Date.now() - t0;
console.log(`Transfer Learning Low-Event 5-fold CV (n=${synLow.length}, events=${tlRes.metrics.unos.events}) finished in ${dt} ms`);
console.log("  O:E UNOS -> Recal -> Adapted:", tlRes.metrics.unos.oe.toFixed(2), "->", tlRes.metrics.recal.oe.toFixed(2), "->", tlRes.metrics.adapted.oe.toFixed(2));
console.log("  C-index UNOS -> Adapted:", tlRes.metrics.unos.cIndex.toFixed(4), "->", tlRes.metrics.adapted.cIndex.toFixed(4));
console.log("  Log-Loss UNOS -> Adapted:", tlRes.metrics.unos.logLoss.toFixed(4), "->", tlRes.metrics.adapted.logLoss.toFixed(4));
assert(Math.abs(tlRes.metrics.adapted.oe - 1.0) < Math.abs(tlRes.metrics.unos.oe - 1.0), "Adapted O:E must move closer to 1.00");
assert(tlRes.metrics.adapted.logLoss < tlRes.metrics.unos.logLoss, "Adapted Interval Log-Loss must improve");
assert(tlRes.metrics.adapted.cIndex >= tlRes.metrics.unos.cIndex - 0.03, "Low-event shrinkage must preserve discrimination without overfitting");

// 4B. Moderate shifted hospital cohort (n=320, strong center-specific risk shift on DCD & AFP)
const synShift = [];
for (let i = 0; i < 320; i++) {
  const highAfp = rnd() < 0.35;
  const dcd = rnd() < 0.45 ? 1 : 0;
  const rec = { ...postLow, age: 52 + Math.floor(rnd() * 20), afp: highAfp ? 380 : 10, dcd, cit_h: dcd ? 10.5 : 5.5, explant_vasc: highAfp ? "Microvascular" : "None", explant_beyond_milan: highAfp ? 1 : 0 };
  const trueP = Math.min(0.85, 0.04 + (highAfp ? 0.24 : 0.0) + (dcd ? 0.14 : 0.0));
  const hit = rnd() < trueP;
  synShift.push({ ...rec, time_years: hit ? +(0.3 + rnd() * 4.2).toFixed(2) : +(1.5 + rnd() * 3.5).toFixed(2), event_code: hit ? 1 : 0 });
}
const tlShift = E.runTransferPipeline("post_recur", bundle.post_recur.model, bundle.post_recur.edges_years, synShift, { mode: "prior_ridge_tl", priorStrength: 10 });
console.log(`Transfer Learning Shifted Prevalence Center 5-fold CV (n=${synShift.length}, events=${tlShift.metrics.unos.events}):`);
console.log("  O:E UNOS -> Recal -> Adapted:", tlShift.metrics.unos.oe.toFixed(2), "->", tlShift.metrics.recal.oe.toFixed(2), "->", tlShift.metrics.adapted.oe.toFixed(2));
console.log("  C-index UNOS -> Recal -> Adapted:", tlShift.metrics.unos.cIndex.toFixed(4), "->", tlShift.metrics.recal.cIndex.toFixed(4), "->", tlShift.metrics.adapted.cIndex.toFixed(4));
console.log("  Log-Loss UNOS -> Adapted:", tlShift.metrics.unos.logLoss.toFixed(4), "->", tlShift.metrics.adapted.logLoss.toFixed(4));
assert(Math.abs(tlShift.metrics.recal.oe - 1.0) < 0.15, "2-phase Newton Recalibration O:E must calibrate close to 1.00");
assert(Math.abs(tlShift.metrics.adapted.oe - 1.0) < 0.15, "Shifted prevalence O:E must calibrate close to 1.00");
assert(tlShift.metrics.adapted.logLoss < tlShift.metrics.unos.logLoss, "Shifted prevalence Log-Loss must improve");
assert(tlShift.metrics.adapted.cIndex >= tlShift.metrics.unos.cIndex - 0.02, "Adapted C-index must hold when risk drivers align");

// 4C. True Covariate-Shift Center (n=320 where local biological phenotype—young high-MELD diabetic host—drives
// recurrence inversely/orthogonally to UNOS national baseline priors; Recalibration-only cannot re-rank patients!)
const synCov = [];
for (let i = 0; i < 320; i++) {
  const localBio = rnd() < 0.45 ? 1 : 0;
  const rec = { ...postLow, age: localBio ? 44 : 68, diabetes: localBio ? 1 : 0, meld_tx: localBio ? 28 : 8, afp: 12 };
  const trueP = localBio ? 0.40 : 0.03;
  const hit = rnd() < trueP;
  synCov.push({ ...rec, time_years: hit ? +(0.3 + rnd() * 4.0).toFixed(2) : +(1.5 + rnd() * 3.5).toFixed(2), event_code: hit ? 1 : 0 });
}
const tlCov = E.runTransferPipeline("post_recur", bundle.post_recur.model, bundle.post_recur.edges_years, synCov, { mode: "prior_ridge_tl", priorStrength: 6 });
console.log(`Transfer Learning True Covariate-Shift Center (Age/Diabetes/MELD phenotype, n=${synCov.length}, events=${tlCov.metrics.unos.events}):`);
console.log("  O:E UNOS -> Recal -> Adapted:", tlCov.metrics.unos.oe.toFixed(2), "->", tlCov.metrics.recal.oe.toFixed(2), "->", tlCov.metrics.adapted.oe.toFixed(2));
console.log("  C-index UNOS -> Recal -> Adapted:", tlCov.metrics.unos.cIndex.toFixed(4), "->", tlCov.metrics.recal.cIndex.toFixed(4), "->", tlCov.metrics.adapted.cIndex.toFixed(4));
console.log("  Log-Loss UNOS -> Recal -> Adapted:", tlCov.metrics.unos.logLoss.toFixed(4), "->", tlCov.metrics.recal.logLoss.toFixed(4), "->", tlCov.metrics.adapted.logLoss.toFixed(4));
assert(Math.abs(tlCov.metrics.adapted.oe - 1.0) < 0.15, "True covariate-shift Adapted O:E must calibrate close to 1.00");
assert(tlCov.metrics.adapted.cIndex > tlCov.metrics.unos.cIndex + 0.15, "Prior-anchored TL must out-discriminate UNOS under true covariate shift");
assert(tlCov.metrics.adapted.cIndex > tlCov.metrics.recal.cIndex + 0.15, "Prior-anchored TL must beat Recalibration-only under true covariate shift");
assert(tlCov.metrics.adapted.logLoss < tlCov.metrics.recal.logLoss, "Adapted Log-Loss must beat Recalibration-only");

console.log("ALL ENGINE & TRANSFER LEARNING TESTS PASSED.");
