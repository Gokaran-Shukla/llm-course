/* Topic widgets for LLM Mastery: one function per ":::widget name args" block. Everything is calculated in the page. */
(function () {
  "use strict";
  const W = (window.QWidgets = window.QWidgets || {});
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const PI = Math.PI;
  const COLORS = ["#3b6fd8", "#e2552e", "#2aa36b", "#9b59b6", "#d6a21a", "#16a2b8", "#c2185b"];
  function head(el, title, sub) {
    el.innerHTML = `<div class="w-head"><span class="w-tag">Interactive</span><b>${title}</b></div>${sub ? `<div class="muted small">${sub}</div>` : ""}<div class="w-body"></div>`;
    return el.querySelector(".w-body");
  }
  function canvas(parent, w, h) {
    const c = document.createElement("canvas"); c.className = "w-canvas"; c.style.maxWidth = w + "px"; c.style.aspectRatio = `${w} / ${h}`;
    parent.appendChild(c);
    const ctx = c.getContext("2d");
    const fit = () => { const dpr = window.devicePixelRatio || 1, cw = c.clientWidth || w; c.width = cw * dpr; c.height = (cw * h / w) * dpr; ctx.setTransform(dpr * cw / w, 0, 0, dpr * cw / w, 0, 0); };
    fit();
    return { c, ctx, fit, w, h };
  }
  function bars(values, labels, opts = {}) {
    const max = opts.max || Math.max(...values, 1e-9);
    return `<div class="cm-hist">${values.map((v, i) => `<div class="hb"><div class="hb-col"><div class="hb-bar" style="height:${(v / max) * 100}%;${opts.color ? "background:" + opts.color : ""}"></div></div><div class="hb-v">${opts.fmt ? opts.fmt(v) : (v * 100).toFixed(1) + "%"}</div><div class="hb-k">${labels[i]}</div></div>`).join("")}</div>`;
  }
  /* sliders: defs = [[key, label, min, max, step, value, fmt?], ...]; returns {get(), el} */
  function sliders(parent, defs, onchange) {
    const box = document.createElement("div"); box.className = "w-sliders";
    defs.forEach(([k, lab, mn, mx, st, val]) => {
      const r = document.createElement("div"); r.className = "w-row";
      r.innerHTML = `<span class="w-lab">${lab}</span><input type="range" data-k="${k}" min="${mn}" max="${mx}" step="${st}" value="${val}"><span class="w-val" data-v="${k}"></span>`;
      box.appendChild(r);
    });
    parent.appendChild(box);
    const get = () => { const o = {}; box.querySelectorAll("input").forEach((i) => (o[i.dataset.k] = +i.value)); return o; };
    const show = () => { const v = get(); defs.forEach(([k, , , , st, , fmt]) => { box.querySelector(`[data-v="${k}"]`).textContent = fmt ? fmt(v[k]) : (+v[k]).toFixed(Math.max(0, -Math.floor(Math.log10(+st || 1)))); }); };
    box.querySelectorAll("input").forEach((i) => i.addEventListener("input", () => { show(); onchange(); }));
    show();
    return { get, box, set: (k, v) => { box.querySelector(`[data-k="${k}"]`).value = v; show(); } };
  }
  /* line plot.  spec = {xlim:[a,b], ylim:[c,d], xlabel, ylabel, series:[{x:[],y:[],color,dash,width,label,fill,points}], vlines:[{x,color,label}], hlines, logy} */
  function plot(cv, spec) {
    const c = cv.ctx, Wd = cv.w, Ht = cv.h, L = 56, R = 12, T = 14, B = 34;
    const ink = css("--ink") || "#222", muted = css("--muted") || "#888", line = css("--line") || "#ddd";
    c.clearRect(0, 0, Wd, Ht);
    const [x0, x1] = spec.xlim, [y0, y1] = spec.ylim;
    const ly = spec.logy;
    const fy = (y) => (ly ? Math.log10(Math.max(y, 1e-300)) : y);
    const Y0 = fy(y0), Y1 = fy(y1);
    const px = (x) => L + ((x - x0) / (x1 - x0)) * (Wd - L - R);
    const py = (y) => T + (1 - (fy(y) - Y0) / (Y1 - Y0)) * (Ht - T - B);
    c.strokeStyle = line; c.lineWidth = 1; c.font = "11px system-ui"; c.fillStyle = muted;
    const nice = (a, b, n) => { const span = b - a, st = Math.pow(10, Math.floor(Math.log10(span / n))); const m = span / st / n; const step = st * (m > 5 ? 10 : m > 2 ? 5 : m > 1 ? 2 : 1); const out = []; for (let v = Math.ceil(a / step) * step; v <= b + 1e-9 * step; v += step) out.push(+v.toFixed(10)); return out; };
    const fmt = (v) => (Math.abs(v) >= 1e4 || (Math.abs(v) < 1e-3 && v !== 0) ? v.toExponential(0) : +v.toPrecision(4) + "");
    nice(x0, x1, 6).forEach((v) => { c.beginPath(); c.moveTo(px(v), T); c.lineTo(px(v), Ht - B); c.stroke(); c.fillText(fmt(v), px(v) - 10, Ht - B + 14); });
    c.textAlign = "right";
    if (ly) { for (let e = Math.ceil(Y0); e <= Y1; e++) { c.beginPath(); c.moveTo(L, py(10 ** e)); c.lineTo(Wd - R, py(10 ** e)); c.stroke(); c.fillText("1e" + e, L - 4, py(10 ** e) + 4); } }
    else nice(y0, y1, 5).forEach((v) => { c.beginPath(); c.moveTo(L, py(v)); c.lineTo(Wd - R, py(v)); c.stroke(); c.fillText(fmt(v), L - 4, py(v) + 4); });
    c.textAlign = "left";
    c.strokeStyle = ink; c.beginPath(); c.moveTo(L, T); c.lineTo(L, Ht - B); c.lineTo(Wd - R, Ht - B); c.stroke();
    c.fillStyle = ink; c.font = "12px system-ui";
    if (spec.xlabel) c.fillText(spec.xlabel, (L + Wd - R) / 2 - c.measureText(spec.xlabel).width / 2, Ht - 6);
    if (spec.ylabel) { c.save(); c.translate(11, (T + Ht - B) / 2 + c.measureText(spec.ylabel).width / 2); c.rotate(-PI / 2); c.fillText(spec.ylabel, 0, 0); c.restore(); }
    c.save(); c.beginPath(); c.rect(L, T - 2, Wd - L - R, Ht - T - B + 4); c.clip();
    (spec.vlines || []).forEach((v) => { c.strokeStyle = v.color || muted; c.setLineDash([4, 3]); c.beginPath(); c.moveTo(px(v.x), T); c.lineTo(px(v.x), Ht - B); c.stroke(); c.setLineDash([]); if (v.label) { c.fillStyle = v.color || muted; c.fillText(v.label, px(v.x) + 3, T + 12); } });
    (spec.hlines || []).forEach((v) => { c.strokeStyle = v.color || muted; c.setLineDash([4, 3]); c.beginPath(); c.moveTo(L, py(v.y)); c.lineTo(Wd - R, py(v.y)); c.stroke(); c.setLineDash([]); if (v.label) { c.fillStyle = v.color || muted; c.fillText(v.label, Wd - R - c.measureText(v.label).width - 2, py(v.y) - 3); } });
    (spec.series || []).forEach((s, k) => {
      const col = s.color || COLORS[k % COLORS.length];
      if (s.points) { c.fillStyle = col; s.x.forEach((x, i) => { if (isFinite(s.y[i])) { c.beginPath(); c.arc(px(x), py(s.y[i]), s.r || 2.5, 0, 2 * PI); c.fill(); } }); return; }
      c.strokeStyle = col; c.lineWidth = s.width || 2; c.setLineDash(s.dash || []);
      c.beginPath(); let started = false;
      s.x.forEach((x, i) => { const y = s.y[i]; if (!isFinite(y)) { started = false; return; } if (!started) { c.moveTo(px(x), py(y)); started = true; } else c.lineTo(px(x), py(y)); });
      c.stroke(); c.setLineDash([]);
      if (s.fill) { c.globalAlpha = 0.15; c.fillStyle = col; c.lineTo(px(s.x[s.x.length - 1]), py(ly ? y0 : Math.max(y0, 0))); c.lineTo(px(s.x[0]), py(ly ? y0 : Math.max(y0, 0))); c.fill(); c.globalAlpha = 1; }
    });
    c.restore();
    let ly0 = T + 4; c.font = "11px system-ui";
    (spec.series || []).forEach((s, k) => { if (!s.label) return; const col = s.color || COLORS[k % COLORS.length]; c.fillStyle = col; c.fillRect(Wd - R - 130, ly0, 12, 3); c.fillStyle = ink; c.fillText(s.label, Wd - R - 114, ly0 + 5); ly0 += 14; });
    return { px, py };
  }
  const linspace = (a, b, n) => Array.from({ length: n }, (_, i) => a + ((b - a) * i) / (n - 1));
  const fermi = (E, mu, kT) => (kT <= 0 ? (E < mu ? 1 : E > mu ? 0 : 0.5) : 1 / (Math.exp(Math.max(-700, Math.min(700, (E - mu) / kT))) + 1));
  const trapz = (y, x) => { let s = 0; for (let i = 1; i < x.length; i++) s += 0.5 * (y[i] + y[i - 1]) * (x[i] - x[i - 1]); return s; };
  /* ---- sampling: temperature, top-k, top-p ---- */
  W.sampling = function (el) {
    const b = head(el, "Choose the next word", "The model has given each word a score. Three knobs decide what may be drawn.");
    const words = ["mat", "sofa", "floor", "roof", "chair", "moon", "keyboard", "idea"], z = [4.0, 3.4, 3.1, 2.2, 2.0, 0.6, 0.2, -1.0];
    const p0 = document.createElement("p"); p0.innerHTML = "The cat sat on the <b>…</b>"; b.appendChild(p0);
    const out = document.createElement("div"), txt = document.createElement("p"); txt.className = "muted small";
    const sl = sliders(b, [["T", "temperature", 0.1, 2.5, 0.1, 1.0], ["k", "top-k", 1, 8, 1, 8, (v) => (v === 8 ? "off" : v)], ["p", "top-p", 0.1, 1, 0.05, 1, (v) => (v === 1 ? "off" : v.toFixed(2))]], draw);
    b.appendChild(out); b.appendChild(txt);
    const btn = document.createElement("button"); btn.className = "btn"; btn.textContent = "Draw ten words"; b.appendChild(btn);
    let q = [];
    function draw() {
      const { T, k, p } = sl.get(), m = Math.max(...z.map((x) => x / T));
      const e = z.map((x) => Math.exp(x / T - m)), s = e.reduce((a, c) => a + c, 0); q = e.map((x) => x / s);
      let cum = 0; q = q.map((x, i) => { const keep = i < k && cum < p - 1e-9; cum += x; return keep ? x : 0; });
      const t = q.reduce((a, c) => a + c, 0); q = q.map((x) => x / t);
      out.innerHTML = bars(q, words, { max: 1 });
      const H = -q.reduce((a, x) => a + (x > 0 ? x * Math.log2(x) : 0), 0);
      txt.textContent = `${q.filter((x) => x > 0).length} words remain. Uncertainty: ${H.toFixed(2)} bits, as many as ${(2 ** H).toFixed(1)} equally likely words.`;
    }
    btn.onclick = () => { const r = []; for (let n = 0; n < 10; n++) { let u = Math.random(), i = 0; while (i < q.length - 1 && u >= q[i]) u -= q[i++]; r.push(words[i]); } p0.innerHTML = "The cat sat on the <b>" + r.join(", ") + "</b>"; };
    draw();
  };

  /* ---- attention of one word, with movable keys ---- */
  W.attention = function (el) {
    const b = head(el, "Who does the word look at?", "Each word has a key (a dot). Turn the query (the arrow): words in its direction get more weight.");
    const words = ["Mia", "has", "the", "red", "ball"], ang = [20, 100, 170, 235, 310], len = [1, 0.6, 0.5, 0.8, 1];
    const cv = canvas(b, 340, 260), out = document.createElement("div");
    const sl = sliders(b, [["a", "direction of the query (°)", 0, 360, 5, 20], ["s", "length of the query", 0, 6, 0.25, 3]], draw); b.appendChild(out);
    function draw() {
      const { a, s } = sl.get(), t = (a * PI) / 180, c = cv.ctx, ink = css("--ink") || "#222"; c.clearRect(0, 0, 340, 260);
      const sc = words.map((_, i) => s * len[i] * Math.cos(t - (ang[i] * PI) / 180)), m = Math.max(...sc), e = sc.map((x) => Math.exp(x - m)), z = e.reduce((x, y) => x + y, 0);
      const w = e.map((x) => x / z);
      c.font = "14px system-ui"; c.textAlign = "center";
      words.forEach((x, i) => { const q = (ang[i] * PI) / 180, X = 170 + 95 * len[i] * Math.cos(q), Y = 130 - 95 * len[i] * Math.sin(q); c.fillStyle = COLORS[i]; c.beginPath(); c.arc(X, Y, 4 + 16 * Math.sqrt(w[i]), 0, 7); c.fill(); c.fillStyle = ink; c.fillText(x, X, Y - 10 - 16 * Math.sqrt(w[i])); });
      c.strokeStyle = ink; c.lineWidth = 3; c.beginPath(); c.moveTo(170, 130); c.lineTo(170 + 16 * s * Math.cos(t), 130 - 16 * s * Math.sin(t)); c.stroke();
      out.innerHTML = bars(w, words, { max: 1 });
    }
    draw();
  };

  /* ---- memory and speed of a model ---- */
  W.memory = function (el) {
    const b = head(el, "Will it fit, and how fast will it be?", "Weights, cache and the largest possible speed for one user, from four numbers.");
    const out = document.createElement("div");
    const sl = sliders(b, [["n", "parameters (billion)", 1, 400, 1, 8], ["bits", "bits per weight", 2, 16, 1, 16], ["ctx", "context (thousand tokens)", 1, 128, 1, 8], ["kv", "cache per token (kB)", 20, 1000, 10, 130], ["bw", "memory bandwidth (GB/s)", 50, 4000, 50, 1000]], draw); b.appendChild(out);
    function draw() {
      const v = sl.get(), w = (v.n * v.bits) / 8, kv = (v.ctx * 1e3 * v.kv * 1e3) / 1e9;
      out.innerHTML = `<table><tr><td>Weights</td><td><b>${w.toFixed(1)} GB</b></td></tr><tr><td>Key-value cache of one conversation</td><td><b>${kv.toFixed(2)} GB</b></td></tr><tr><td>Largest speed for one user</td><td><b>${(v.bw / (w + kv)).toFixed(0)} tokens/s</b></td></tr></table><p class="muted small">For each new token all the weights and the whole cache are read once: speed ≤ bandwidth ÷ (weights + cache). Mixture-of-experts models read only a part of their weights.</p>`;
    }
    draw();
  };

  /* ---- learning-rate and scaling: loss against compute ---- */
  W.scaling = function (el) {
    const b = head(el, "Spend a training budget", "Compute C = 6·N·D. The loss follows the fit L = 1.69 + 406.4/N^0.34 + 410.7/D^0.28 of Hoffmann and others (2022).");
    const cv = canvas(b, 460, 260), out = document.createElement("p");
    const sl = sliders(b, [["c", "compute, log10 of FLOP", 20, 26, 0.1, 23.5], ["n", "parameters, log10", 8, 12.5, 0.05, 10.5]], draw); b.appendChild(out);
    const L = (n, d) => 1.69 + 406.4 / n ** 0.34 + 410.7 / d ** 0.28;
    function draw() {
      const v = sl.get(), C = 10 ** v.c, xs = [], ys = []; let best = [0, 9];
      for (let q = 8; q <= 12.5; q += 0.02) { const n = 10 ** q, l = L(n, C / 6 / n); xs.push(q); ys.push(l); if (l < best[1]) best = [q, l]; }
      plot(cv, { xlim: [8, 12.5], ylim: [1.6, 4], xlabel: "log10 parameters", ylabel: "loss", series: [{ x: xs, y: ys, color: COLORS[0], width: 2.5 }], vlines: [{ x: v.n, color: COLORS[1], label: "you" }, { x: best[0], color: COLORS[2], label: "best" }] });
      const n = 10 ** v.n, d = C / 6 / n;
      out.innerHTML = `Your model: ${(n / 1e9).toPrecision(3)} billion parameters, ${(d / 1e9).toPrecision(3)} billion tokens, loss <b>${L(n, d).toFixed(3)}</b>. Best: ${(10 ** best[0] / 1e9).toPrecision(3)} billion parameters, loss ${best[1].toFixed(3)}, about ${(C / 6 / 10 ** (2 * best[0])).toFixed(0)} tokens per parameter.`;
    }
    draw();
  };
})();
