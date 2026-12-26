"use strict";

const PRESETS = {
  low: {
    Age: 38,
    Sex: "F",
    ChestPainType: "ATA",
    RestingBP: 118,
    Cholesterol: 192,
    FastingBS: 0,
    RestingECG: "Normal",
    MaxHR: 176,
    ExerciseAngina: "N",
    Oldpeak: 0.0,
    ST_Slope: "Up",
  },
  moderate: {
    Age: 54,
    Sex: "M",
    ChestPainType: "NAP",
    RestingBP: 138,
    Cholesterol: 245,
    FastingBS: 0,
    RestingECG: "ST",
    MaxHR: 138,
    ExerciseAngina: "N",
    Oldpeak: 1.0,
    ST_Slope: "Flat",
  },
  high: {
    Age: 62,
    Sex: "M",
    ChestPainType: "ASY",
    RestingBP: 158,
    Cholesterol: 286,
    FastingBS: 1,
    RestingECG: "LVH",
    MaxHR: 108,
    ExerciseAngina: "Y",
    Oldpeak: 2.6,
    ST_Slope: "Flat",
  },
};

const GAUGE_CIRCUMFERENCE = 314.16;
let MODEL_DATA = null;

function sigmoid(z) {
  const clamped = Math.max(-50, Math.min(50, z));
  return 1 / (1 + Math.exp(-clamped));
}

function predictLR(lr, x) {
  let z = lr.intercept;
  for (let i = 0; i < x.length; i++) {
    z += lr.coef[i] * x[i];
  }
  return sigmoid(z);
}

function predictNB(nb, x) {
  const logP = [0, 0];
  for (let c = 0; c < 2; c++) {
    let sum = 0;
    for (let j = 0; j < x.length; j++) {
      const diff = x[j] - nb.theta[c][j];
      sum += Math.log(2 * Math.PI * nb.var[c][j]) + (diff * diff) / nb.var[c][j];
    }
    logP[c] = Math.log(nb.priors[c]) - 0.5 * sum;
  }
  const diff = Math.max(-50, Math.min(50, logP[0] - logP[1]));
  return 1 / (1 + Math.exp(diff));
}

function predictMLP(mlp, x) {
  let h = x;
  const layers = mlp.layers;
  for (let l = 0; l < layers.length; l++) {
    const { w, b } = layers[l];
    const next = new Array(b.length);
    for (let j = 0; j < b.length; j++) {
      let sum = b[j];
      for (let i = 0; i < h.length; i++) {
        sum += h[i] * w[i][j];
      }
      next[j] = l < layers.length - 1 ? Math.max(0, sum) : sum;
    }
    h = next;
  }
  return sigmoid(h[0]);
}

function preprocessInput(patient, prep) {
  const cleaned = { ...patient };
  for (const [col, medianVal] of Object.entries(prep.medians)) {
    if (cleaned[col] === 0) {
      cleaned[col] = medianVal;
    }
  }

  const encoded = new Array(prep.train_columns.length).fill(0);
  const colIndex = new Map(prep.train_columns.map((c, idx) => [c, idx]));

  const numericCols = ["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak"];
  for (const col of numericCols) {
    if (colIndex.has(col)) encoded[colIndex.get(col)] = Number(cleaned[col]);
  }

  const catCols = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"];
  for (const col of catCols) {
    const oneHotKey = `${col}_${cleaned[col]}`;
    if (colIndex.has(oneHotKey)) encoded[colIndex.get(oneHotKey)] = 1;
  }

  const scaled = encoded.map((v, i) => (v - prep.scaler_mean[i]) / prep.scaler_scale[i]);
  return prep.selected_indices.map((idx) => scaled[idx]);
}

function predictEnsemble(x, ensemble) {
  const pLR = predictLR(ensemble.lr, x);
  const pNB = predictNB(ensemble.nb, x);
  const pMLP = predictMLP(ensemble.mlp, x);
  const w = ensemble.weights;
  const prob = w.lr * pLR + w.nb * pNB + w.mlp * pMLP;
  return { prob, pLR, pNB, pMLP };
}

function verifyParity(data) {
  const checks = data.sample_verification || [];
  if (!checks.length) return;
  let maxErr = 0;
  for (const item of checks) {
    const out = predictEnsemble(item.scaled_selected, data.ensemble);
    maxErr = Math.max(maxErr, Math.abs(out.prob - item.expected_prob));
  }
  const el = document.getElementById("parityStatus");
  if (el) {
    el.textContent = maxErr < 1e-3 ? `Model parity verified (Δ < ${maxErr.toExponential(1)})` : `Parity warning (Δ ${maxErr.toFixed(4)})`;
  }
}

function readFormPatient() {
  const age = Number(document.getElementById("age").value);
  const bp = Number(document.getElementById("bp").value);
  const chol = Number(document.getElementById("chol").value);
  const maxhr = Number(document.getElementById("maxhr").value);
  const oldpeak = Number(document.getElementById("oldpeak").value);

  const errEl = document.getElementById("formError");
  const errors = [];
  if (!Number.isFinite(age) || age < 18 || age > 100) errors.push("Age must be between 18 and 100.");
  if (!Number.isFinite(bp) || bp < 70 || bp > 220) errors.push("Resting BP must be between 70 and 220 mm Hg.");
  if (!Number.isFinite(chol) || chol < 0 || chol > 650) errors.push("Cholesterol must be between 0 and 650 mg/dL.");
  if (!Number.isFinite(maxhr) || maxhr < 60 || maxhr > 220) errors.push("Max Heart Rate must be between 60 and 220 bpm.");
  if (!Number.isFinite(oldpeak) || oldpeak < -3 || oldpeak > 7) errors.push("Oldpeak must be between -3.0 and 7.0.");

  if (errors.length) {
    errEl.textContent = errors.join(" ");
    errEl.classList.remove("hidden");
    return null;
  }
  errEl.classList.add("hidden");

  const noticeEl = document.getElementById("imputeNotice");
  noticeEl.classList.toggle("hidden", chol !== 0);

  return {
    Age: age,
    Sex: document.getElementById("sex").value,
    ChestPainType: document.getElementById("cp").value,
    RestingBP: bp,
    Cholesterol: chol,
    FastingBS: Number(document.getElementById("fasting").value),
    RestingECG: document.getElementById("ecg").value,
    MaxHR: maxhr,
    ExerciseAngina: document.getElementById("angina").value,
    Oldpeak: oldpeak,
    ST_Slope: document.getElementById("slope").value,
  };
}

function getClinicalFactors(patient) {
  const factors = [];
  if (patient.ST_Slope === "Flat" || patient.ST_Slope === "Down") {
    factors.push({ label: `ST Slope: ${patient.ST_Slope}`, dir: "up" });
  } else {
    factors.push({ label: "ST Slope: Up", dir: "down" });
  }

  if (patient.ChestPainType === "ASY") {
    factors.push({ label: "Asymptomatic chest pain (ASY)", dir: "up" });
  } else if (patient.ChestPainType === "ATA") {
    factors.push({ label: "Atypical angina (ATA)", dir: "down" });
  }

  if (patient.ExerciseAngina === "Y") {
    factors.push({ label: "Exercise angina present", dir: "up" });
  } else {
    factors.push({ label: "No exercise angina", dir: "down" });
  }

  if (patient.Oldpeak >= 1.5) {
    factors.push({ label: `Elevated ST depression (${patient.Oldpeak.toFixed(1)})`, dir: "up" });
  } else if (patient.Oldpeak <= 0.3) {
    factors.push({ label: `Low Oldpeak (${patient.Oldpeak.toFixed(1)})`, dir: "down" });
  }

  if (patient.MaxHR < 125) {
    factors.push({ label: `Lower Max HR (${patient.MaxHR} bpm)`, dir: "up" });
  } else if (patient.MaxHR >= 155) {
    factors.push({ label: `Strong Max HR (${patient.MaxHR} bpm)`, dir: "down" });
  }

  if (patient.FastingBS === 1) {
    factors.push({ label: "Fasting BS > 120 mg/dL", dir: "up" });
  }

  if (patient.Age >= 58) {
    factors.push({ label: `Age ${patient.Age} yrs`, dir: "up" });
  }

  return factors.slice(0, 6);
}

function updateResultUI(patient, result) {
  const pct = result.prob * 100;
  const arc = document.getElementById("gaugeArc");
  arc.style.strokeDashoffset = String(GAUGE_CIRCUMFERENCE * (1 - result.prob));

  document.getElementById("riskPercent").textContent = `${pct.toFixed(1)}%`;

  const badge = document.getElementById("riskBadge");
  const headline = document.getElementById("riskHeadline");
  const summary = document.getElementById("riskSummary");

  badge.className = "risk-badge";
  if (pct < 35) {
    badge.classList.add("risk-low");
    badge.textContent = "Low Risk";
    headline.textContent = "Lower predicted risk";
    summary.textContent = "All ensemble signals point toward a lower likelihood of heart disease based on this clinical profile.";
  } else if (pct < 65) {
    badge.classList.add("risk-moderate");
    badge.textContent = "Moderate";
    headline.textContent = "Borderline / moderate risk";
    summary.textContent = "The ensemble shows mixed or moderate risk indicators. Consider discussing cardiovascular screening with a clinician.";
  } else {
    badge.classList.add("risk-high");
    badge.textContent = "High Risk";
    headline.textContent = "Elevated predicted risk";
    summary.textContent = "Multiple clinical features align with elevated heart disease risk in the training dataset. Please consult a healthcare professional.";
  }

  const models = [
    ["lr", result.pLR],
    ["nb", result.pNB],
    ["mlp", result.pMLP],
  ];
  for (const [id, p] of models) {
    document.getElementById(`${id}Pct`).textContent = `${(p * 100).toFixed(1)}%`;
    document.getElementById(`${id}Bar`).style.width = `${Math.max(2, p * 100).toFixed(1)}%`;
  }

  const factorsList = document.getElementById("factorsList");
  factorsList.innerHTML = "";
  for (const f of getClinicalFactors(patient)) {
    const pill = document.createElement("span");
    pill.className = `factor-pill ${f.dir}`;
    pill.textContent = `${f.dir === "up" ? "↑" : "↓"} ${f.label}`;
    factorsList.appendChild(pill);
  }
}

function runPrediction() {
  if (!MODEL_DATA) return;
  const patient = readFormPatient();
  if (!patient) return;
  const x = preprocessInput(patient, MODEL_DATA.preprocessing);
  const result = predictEnsemble(x, MODEL_DATA.ensemble);
  updateResultUI(patient, result);
}

function applyPreset(name) {
  const p = PRESETS[name];
  if (!p) return;
  document.getElementById("age").value = p.Age;
  document.getElementById("sex").value = p.Sex;
  document.getElementById("cp").value = p.ChestPainType;
  document.getElementById("bp").value = p.RestingBP;
  document.getElementById("chol").value = p.Cholesterol;
  document.getElementById("fasting").value = String(p.FastingBS);
  document.getElementById("ecg").value = p.RestingECG;
  document.getElementById("maxhr").value = p.MaxHR;
  document.getElementById("angina").value = p.ExerciseAngina;
  document.getElementById("oldpeak").value = p.Oldpeak;
  document.getElementById("slope").value = p.ST_Slope;
  runPrediction();
}

function renderMetricsTable(scores) {
  const tbody = document.getElementById("metricsBody");
  tbody.innerHTML = "";
  const entries = Object.entries(scores).sort((a, b) => (b[1].roc_auc || b[1].accuracy) - (a[1].roc_auc || a[1].accuracy));

  const fmt = (v) => (v === null || v === undefined ? "—" : `${(v * 100).toFixed(1)}%`);

  for (const [name, m] of entries) {
    const tr = document.createElement("tr");
    if (name === "WebEnsemble" || name === "FullEnsemble") tr.classList.add("highlight-row");
    const displayName =
      name === "WebEnsemble"
        ? "Web Ensemble (Live)"
        : name === "FullEnsemble"
        ? "Full Ensemble (Python)"
        : name;

    tr.innerHTML = `
      <td>${displayName}</td>
      <td>${fmt(m.accuracy)}</td>
      <td>${fmt(m.precision)}</td>
      <td>${fmt(m.recall)}</td>
      <td>${fmt(m.f1)}</td>
      <td>${m.roc_auc === null ? "N/A" : m.roc_auc.toFixed(4)}</td>
    `;
    tbody.appendChild(tr);
  }
}

function renderROC(points, auc) {
  document.getElementById("rocAucPill").textContent = `AUC ${auc.toFixed(4)}`;
  const svg = document.getElementById("rocSvg");
  const W = 380;
  const H = 260;
  const padL = 44;
  const padR = 16;
  const padT = 16;
  const padB = 38;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const sx = (v) => padL + v * plotW;
  const sy = (v) => padT + (1 - v) * plotH;

  const linePts = points.map((p) => `${sx(p.fpr).toFixed(1)},${sy(p.tpr).toFixed(1)}`).join(" ");
  const areaPts = `${sx(0).toFixed(1)},${sy(0).toFixed(1)} ${linePts} ${sx(1).toFixed(1)},${sy(0).toFixed(1)}`;

  svg.innerHTML = `
    <defs>
      <linearGradient id="rocFill" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#22d3ee" stop-opacity="0.34" />
        <stop offset="100%" stop-color="#22d3ee" stop-opacity="0.02" />
      </linearGradient>
    </defs>
    ${[0, 0.25, 0.5, 0.75, 1]
      .map(
        (t) => `
      <line x1="${padL}" y1="${sy(t)}" x2="${W - padR}" y2="${sy(t)}" stroke="rgba(148,163,184,0.14)" stroke-width="1" />
      <line x1="${sx(t)}" y1="${padT}" x2="${sx(t)}" y2="${H - padB}" stroke="rgba(148,163,184,0.14)" stroke-width="1" />
      <text x="${padL - 8}" y="${sy(t) + 4}" text-anchor="end" fill="#64748b" font-size="10">${t.toFixed(2)}</text>
      <text x="${sx(t)}" y="${H - padB + 15}" text-anchor="middle" fill="#64748b" font-size="10">${t.toFixed(2)}</text>
    `
      )
      .join("")}
    <line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(1)}" y2="${sy(1)}" stroke="rgba(148,163,184,0.45)" stroke-width="1.2" stroke-dasharray="5 5" />
    <polygon points="${areaPts}" fill="url(#rocFill)" />
    <polyline points="${linePts}" fill="none" stroke="#22d3ee" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round" />
    <text x="${padL + plotW / 2}" y="${H - 6}" text-anchor="middle" fill="#94a3b8" font-size="11">False Positive Rate</text>
    <text x="12" y="${padT + plotH / 2}" text-anchor="middle" fill="#94a3b8" font-size="11" transform="rotate(-90 12 ${padT + plotH / 2})">True Positive Rate</text>
  `;
}

function renderConfusionMatrix(cm) {
  const [[tn, fp], [fn, tp]] = cm;
  const total = tn + fp + fn + tp;
  document.getElementById("cmCountPill").textContent = `${total} test samples`;
  document.getElementById("confusionMatrix").innerHTML = `
    <div class="cm-cell cm-tn"><strong>${tn}</strong><span>True Negative (Low → Low)</span></div>
    <div class="cm-cell cm-fp"><strong>${fp}</strong><span>False Positive (Low → High)</span></div>
    <div class="cm-cell cm-fn"><strong>${fn}</strong><span>False Negative (High → Low)</span></div>
    <div class="cm-cell cm-tp"><strong>${tp}</strong><span>True Positive (High → High)</span></div>
  `;
}

function renderFeatures(features) {
  const container = document.getElementById("featureBars");
  container.innerHTML = "";
  const maxScore = Math.max(...features.map((f) => f.f_score), 1);

  for (const f of features) {
    const pct = (f.f_score / maxScore) * 100;
    const row = document.createElement("div");
    row.className = "feat-row";
    row.innerHTML = `
      <span class="feat-name ${f.selected ? "selected" : ""}" title="${f.feature}">${f.selected ? "● " : ""}${f.feature}</span>
      <div class="bar-track"><div class="feat-fill ${f.selected ? "selected" : ""}" style="width:${pct.toFixed(1)}%"></div></div>
      <span class="feat-score">${f.f_score.toFixed(1)}</span>
    `;
    container.appendChild(row);
  }
}

function initTabs() {
  const buttons = document.querySelectorAll(".tab-btn");
  const panels = document.querySelectorAll(".tab-panel");
  for (const btn of buttons) {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      buttons.forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      panels.forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));
    });
  }
}

async function init() {
  initTabs();

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
  });

  document.getElementById("predictionForm").addEventListener("submit", (e) => {
    e.preventDefault();
    runPrediction();
  });

  document.getElementById("resetBtn").addEventListener("click", () => applyPreset("moderate"));

  // Re-score smoothly on input change
  document.getElementById("predictionForm").addEventListener("change", () => {
    if (MODEL_DATA) runPrediction();
  });

  try {
    const res = await fetch("./model_data.json");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    MODEL_DATA = await res.json();

    const ds = MODEL_DATA.dataset;
    const web = MODEL_DATA.models_comparison.WebEnsemble;
    document.getElementById("statRows").textContent = `${ds.rows} patients`;
    document.getElementById("statFeatures").textContent = `${MODEL_DATA.preprocessing.selected_features.length} / ${MODEL_DATA.preprocessing.train_columns.length}`;
    document.getElementById("statAuc").textContent = web.roc_auc.toFixed(4);
    document.getElementById("statSplit").textContent = `${ds.train_rows} / ${ds.test_rows}`;
    document.getElementById("headerAccuracyBadge").textContent = `Accuracy ${(web.accuracy * 100).toFixed(1)}%`;

    if (MODEL_DATA.preprocessing.medians.Cholesterol) {
      document.getElementById("cholMedianVal").textContent = Math.round(
        MODEL_DATA.preprocessing.medians.Cholesterol
      );
    }

    renderMetricsTable(MODEL_DATA.models_comparison);
    renderROC(MODEL_DATA.roc_curve, web.roc_auc);
    renderConfusionMatrix(web.confusion_matrix);
    renderFeatures(MODEL_DATA.feature_importance);
    verifyParity(MODEL_DATA);

    applyPreset("moderate");
  } catch (err) {
    document.getElementById("riskHeadline").textContent = "Failed to load model data";
    document.getElementById("riskSummary").textContent = `Could not load model_data.json (${err.message}).`;
    console.error(err);
  }
}

document.addEventListener("DOMContentLoaded", init);
