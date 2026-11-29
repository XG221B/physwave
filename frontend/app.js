/**
 * PhysWave Interactive Companion Viewer
 * Reads standardized PhysWave cohort output JSON exported from results/*.json.
 */

const state = {
  payload: null,
  selectedBand: null,
  selectedFeature: null,
  filterText: "",
};

const els = {
  fileInput: document.getElementById("jsonFileInput"),
  loadDemoBtn: document.getElementById("loadDemoBtn"),
  kpiCohort: document.getElementById("kpiCohort"),
  kpiPatients: document.getElementById("kpiPatients"),
  kpiScales: document.getElementById("kpiScales"),
  kpiSig: document.getElementById("kpiSig"),
  bandSelector: document.getElementById("bandSelector"),
  geneSearch: document.getElementById("geneSearch"),
  tableBody: document.querySelector("#resultsTable tbody"),
  geneDetailHeader: document.getElementById("geneDetailHeader"),
  volcanoCanvas: document.getElementById("volcanoCanvas"),
  decompCanvas: document.getElementById("decompCanvas"),
  patientCanvas: document.getElementById("patientCanvas"),
};

function fmt(num, digits = 3) {
  if (num === null || num === undefined || Number.isNaN(num)) return "—";
  if (Math.abs(num) > 0 && Math.abs(num) < 1e-3) return num.toExponential(2);
  return Number(num).toFixed(digits);
}

function loadPayload(payload) {
  state.payload = payload;
  const bands = payload.wavelengths_um || [];
  els.bandSelector.innerHTML = bands
    .map((b) => `<option value="${b}">${b} µm</option>`)
    .join("");
  state.selectedBand = bands[0] ?? null;

  els.kpiCohort.textContent = payload.cohort_name || "Unnamed Run";
  const nCase = payload.n_patients_case ?? "?";
  const nCtrl = payload.n_patients_ctrl ?? "?";
  els.kpiPatients.textContent = payload.n_paired_patients == null
    ? `${nCase} vs ${nCtrl}` : `${payload.n_paired_patients} paired`;
  els.kpiScales.textContent = bands.join(" / ") || "—";

  const features = payload.features || [];
  const nSig = features.filter((f) => (f.fdr ?? 1) < 0.05).length;
  els.kpiSig.textContent = `${nSig} / ${features.length}`;

  state.selectedFeature = features[0] || null;
  renderAll();
}

function renderAll() {
  if (!state.payload) return;
  renderTable();
  renderVolcano();
  renderDecomposition();
  renderPatientStrip();
}

function renderTable() {
  const features = (state.payload.features || []).filter((f) =>
    f.feature.toLowerCase().includes(state.filterText.toLowerCase())
  );
  els.tableBody.innerHTML = "";
  for (const f of features.slice(0, 200)) {
    const tr = document.createElement("tr");
    if (state.selectedFeature && state.selectedFeature.feature === f.feature) {
      tr.classList.add("active");
    }
    tr.innerHTML = `
      <td>${f.feature}</td>
      <td>${f.peak_wavelength_um ?? "—"}</td>
      <td>${fmt(f.delta_e_adj, 4)}</td>
      <td>${fmt(f.fine_vs_coarse, 3)}</td>
      <td>${fmt(f.comp_share, 2)}</td>
      <td>${fmt(f.boundary_d, 3)}</td>
      <td>${fmt(f.pvalue, 4)}</td>
      <td>${fmt(f.fdr, 4)}</td>
    `;
    tr.addEventListener("click", () => {
      state.selectedFeature = f;
      renderAll();
    });
    els.tableBody.appendChild(tr);
  }
}

function renderVolcano() {
  const canvas = els.volcanoCanvas;
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const pad = { l: 58, r: 24, t: 24, b: 44 };
  const features = state.payload.features || [];
  if (!features.length) return;

  const xs = features.map((f) => f.delta_e_adj ?? 0);
  const ys = features.map((f) => -Math.log10(Math.max(f.fdr ?? 1, 1e-12)));
  const maxAbsX = Math.max(0.05, ...xs.map(Math.abs)) * 1.15;
  const maxY = Math.max(2.0, ...ys) * 1.15;

  const toX = (x) => pad.l + ((x + maxAbsX) / (2 * maxAbsX)) * (W - pad.l - pad.r);
  const toY = (y) => H - pad.b - (y / maxY) * (H - pad.t - pad.b);

  // Axes & FDR 0.05 threshold
  ctx.strokeStyle = "#26344d";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, H - pad.b);
  ctx.lineTo(W - pad.r, H - pad.b);
  ctx.stroke();

  const fdrY = toY(-Math.log10(0.05));
  ctx.setLineDash([5, 4]);
  ctx.strokeStyle = "#f59e0b";
  ctx.beginPath();
  ctx.moveTo(pad.l, fdrY);
  ctx.lineTo(W - pad.r, fdrY);
  ctx.stroke();
  ctx.setLineDash([]);

  const zeroX = toX(0);
  ctx.strokeStyle = "#334155";
  ctx.beginPath();
  ctx.moveTo(zeroX, pad.t);
  ctx.lineTo(zeroX, H - pad.b);
  ctx.stroke();

  // Points
  features.forEach((f, idx) => {
    const px = toX(xs[idx]);
    const py = toY(ys[idx]);
    const isSig = (f.fdr ?? 1) < 0.05;
    const isSel = state.selectedFeature && state.selectedFeature.feature === f.feature;
    ctx.beginPath();
    ctx.arc(px, py, isSel ? 7 : isSig ? 4.5 : 3, 0, Math.PI * 2);
    ctx.fillStyle = isSel ? "#38bdf8" : isSig ? "#10b981" : "#64748b";
    ctx.fill();
    if (isSel || (isSig && idx < 8)) {
      ctx.fillStyle = "#e6edf7";
      ctx.font = "11px monospace";
      ctx.fillText(f.feature, px + 7, py - 5);
    }
  });

  ctx.fillStyle = "#8ea1bd";
  ctx.font = "12px sans-serif";
  ctx.fillText("Δ Adjusted Band Energy (Case − Control)", W / 2 - 115, H - 12);
  ctx.save();
  ctx.translate(16, H / 2 + 40);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("-log10(BH-FDR)", 0, 0);
  ctx.restore();
}

function renderDecomposition() {
  const canvas = els.decompCanvas;
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const f = state.selectedFeature;
  if (!f || !f.bands) return;
  els.geneDetailHeader.textContent = `${f.feature} · FDR=${fmt(f.fdr, 4)} · Fine-vs-Coarse=${fmt(f.fine_vs_coarse, 3)}`;

  const bands = f.bands;
  const pad = { l: 48, r: 16, t: 24, b: 44 };
  const maxVal = Math.max(1e-6, ...bands.map((b) => (b.e_comp || 0) + (b.e_adj || 0))) * 1.2;
  const barGroupW = (W - pad.l - pad.r) / Math.max(bands.length, 1);

  bands.forEach((b, i) => {
    const x0 = pad.l + i * barGroupW + barGroupW * 0.2;
    const bw = barGroupW * 0.6;
    const hComp = ((b.e_comp || 0) / maxVal) * (H - pad.t - pad.b);
    const hAdj = ((b.e_adj || 0) / maxVal) * (H - pad.t - pad.b);

    const yBase = H - pad.b;
    ctx.fillStyle = "#f59e0b";
    ctx.fillRect(x0, yBase - hComp, bw, hComp);
    ctx.fillStyle = "#10b981";
    ctx.fillRect(x0, yBase - hComp - hAdj, bw, hAdj);

    ctx.fillStyle = "#e6edf7";
    ctx.font = "11px monospace";
    ctx.fillText(`${b.wavelength_um}µm`, x0, yBase + 16);
  });

  // Legend
  ctx.fillStyle = "#10b981";
  ctx.fillRect(W - 180, 10, 10, 10);
  ctx.fillStyle = "#e6edf7";
  ctx.font = "11px sans-serif";
  ctx.fillText("E_adj (Intrinsic)", W - 165, 19);
  ctx.fillStyle = "#f59e0b";
  ctx.fillRect(W - 180, 26, 10, 10);
  ctx.fillStyle = "#e6edf7";
  ctx.fillText("E_comp (Composition)", W - 165, 35);
}

function renderPatientStrip() {
  const canvas = els.patientCanvas;
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const f = state.selectedFeature;
  if (!f || !f.patient_values) return;

  const ctrl = f.patient_values.control || [];
  const cas = f.patient_values.case || [];
  const all = [...ctrl, ...cas];
  if (!all.length) return;

  const pad = { l: 54, r: 24, t: 24, b: 42 };
  const minV = Math.min(...all);
  const maxV = Math.max(...all, minV + 1e-6);
  const toY = (v) => H - pad.b - ((v - minV) / (maxV - minV)) * (H - pad.t - pad.b);

  ctx.strokeStyle = "#26344d";
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, H - pad.b);
  ctx.lineTo(W - pad.r, H - pad.b);
  ctx.stroke();

  const drawGroup = (vals, cx, color, label) => {
    vals.forEach((v, idx) => {
      const jitter = ((idx % 5) - 2) * 8;
      ctx.beginPath();
      ctx.arc(cx + jitter, toY(v), 5, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
    });
    const mean = vals.reduce((a, b) => a + b, 0) / Math.max(vals.length, 1);
    ctx.strokeStyle = "#e6edf7";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(cx - 26, toY(mean));
    ctx.lineTo(cx + 26, toY(mean));
    ctx.stroke();
    ctx.lineWidth = 1;
    ctx.fillStyle = "#e6edf7";
    ctx.font = "12px sans-serif";
    ctx.fillText(`${label} (n=${vals.length})`, cx - 36, H - 14);
  };

  if (state.payload.n_paired_patients != null && cas.length === ctrl.length) {
    ctx.strokeStyle = "#64748b";
    ctrl.forEach((v, idx) => {
      const jitter = ((idx % 5) - 2) * 8;
      ctx.beginPath();
      ctx.moveTo(W * 0.35 + jitter, toY(v));
      ctx.lineTo(W * 0.72 + jitter, toY(cas[idx]));
      ctx.stroke();
    });
  }
  drawGroup(ctrl, W * 0.35, "#3b82f6", state.payload.ctrl_label || "Control");
  drawGroup(cas, W * 0.72, "#f43f5e", state.payload.case_label || "Case");
}

els.fileInput.addEventListener("change", (ev) => {
  const file = ev.target.files?.[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    try {
      loadPayload(JSON.parse(String(reader.result)));
    } catch (err) {
      alert("Invalid PhysWave JSON: " + err.message);
    }
  };
  reader.readAsText(file);
});

els.bandSelector.addEventListener("change", (ev) => {
  state.selectedBand = Number(ev.target.value);
  renderAll();
});

els.geneSearch.addEventListener("input", (ev) => {
  state.filterText = ev.target.value;
  renderTable();
});

els.loadDemoBtn.addEventListener("click", async () => {
  try {
    const resp = await fetch("../results/sim_explorer_demo.json");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    loadPayload(data);
  } catch (err) {
    alert(
      "Could not fetch ../results/sim_explorer_demo.json directly (browser file:// CORS). " +
      "Run a local static server from the repository root (python -m http.server) or use 'Load Results JSON' to pick results/sim_explorer_demo.json."
    );
  }
});
