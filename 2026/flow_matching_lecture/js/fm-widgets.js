/* Interactive widgets for the flow matching lecture (reveal.js / Quarto).
 *
 * Everything is computed exactly in the browser for an *empirical* dataset {z_i}
 * and the Gaussian CondOT path  p_t(x|z) = N(t z, (1-t)^2 I):
 *   posterior weights  w_i(x,t) = softmax_i( -|x - t z_i|^2 / (2 (1-t)^2) )
 *   marginal velocity  u_t(x)   = (sum_i w_i z_i - x) / (1 - t)
 *   marginal score     s_t(x)   = (t sum_i w_i z_i - x) / (1 - t)^2
 *   CFG field          (1-w) u_t(x | empty) + w u_t(x | y)
 * Same formulas as `marginal_velocity` / `marginal_score` in flow_matching_artefacts.ipynb.
 *
 * Markup:  <div class="fm-widget" data-widget="NAME"></div>
 * NAME in: euler-steps, prob-path, marginal-field, cond-vs-marg-ode, sde-sigma, cfg
 */
(function () {
  'use strict';

  // ------------------------------------------------------------------ maths
  const FM = {};
  FM.posteriorMean = function (x, t, Z) {
    const s2 = 2 * (1 - t) * (1 - t);
    let m = -Infinity;
    const lw = new Float64Array(Z.length);
    for (let i = 0; i < Z.length; i++) {
      const dx = x[0] - t * Z[i][0], dy = x[1] - t * Z[i][1];
      lw[i] = -(dx * dx + dy * dy) / s2;
      if (lw[i] > m) m = lw[i];
    }
    let sum = 0, mx = 0, my = 0;
    for (let i = 0; i < Z.length; i++) {
      const e = Math.exp(lw[i] - m);
      lw[i] = e; sum += e; mx += e * Z[i][0]; my += e * Z[i][1];
    }
    for (let i = 0; i < Z.length; i++) lw[i] /= sum;
    return { mean: [mx / sum, my / sum], w: lw };
  };
  FM.weights = (x, t, Z) => FM.posteriorMean(x, t, Z).w;
  FM.velocity = function (x, t, Z) {
    const m = FM.posteriorMean(x, t, Z).mean;
    return [(m[0] - x[0]) / (1 - t), (m[1] - x[1]) / (1 - t)];
  };
  FM.score = function (x, t, Z) {
    const m = FM.posteriorMean(x, t, Z).mean, s = (1 - t) * (1 - t);
    return [(t * m[0] - x[0]) / s, (t * m[1] - x[1]) / s];
  };
  FM.condVelocity = (x, t, z) => [(z[0] - x[0]) / (1 - t), (z[1] - x[1]) / (1 - t)];
  FM.cfg = function (x, t, Zall, Zy, w) {
    const u0 = FM.velocity(x, t, Zall), uy = FM.velocity(x, t, Zy);
    return [(1 - w) * u0[0] + w * uy[0], (1 - w) * u0[1] + w * uy[1]];
  };

  if (typeof module !== 'undefined' && module.exports) { module.exports = FM; return; }
  window.FM = FM;

  // ------------------------------------------------------------------ helpers
  const DATA = window.FM_DATA;
  const COL = Object.assign({
    data: '#E8711A', noise: '#5B6770', cond: '#1877F2', marg: '#C2338F',
    net: '#1B7F4B', bg: '#FDF4EC', ink: '#1C2833', classes: ['#E8711A', '#1877F2', '#1B7F4B'],
  }, DATA ? DATA.colors : {});

  function rng(seed) {                      // mulberry32 + Box-Muller
    let a = seed >>> 0;
    const u = () => {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    const n = () => Math.sqrt(-2 * Math.log(u() + 1e-12)) * Math.cos(2 * Math.PI * u());
    return { u, n };
  }
  const gaussCloud = (M, seed) => { const r = rng(seed); return Array.from({ length: M }, () => [r.n(), r.n()]); };

  function el(tag, cls, parent, html) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (html !== undefined) e.innerHTML = html;
    if (parent) parent.appendChild(e);
    return e;
  }

  function makePlot(parent, sizeCss, lim) {
    const dpr = 2, size = sizeCss * dpr;
    const c = el('canvas', null, parent);
    c.width = c.height = size; c.style.width = c.style.height = sizeCss + 'px';
    const ctx = c.getContext('2d');
    const P = { c, ctx, lim, size };
    P.X = v => (v + lim) / (2 * lim) * size;
    P.Y = v => (lim - v) / (2 * lim) * size;
    P.clear = (bg) => { ctx.globalAlpha = 1; ctx.fillStyle = bg || COL.bg; ctx.fillRect(0, 0, size, size); };
    P.dots = (pts, r, col, alpha) => {
      ctx.globalAlpha = alpha === undefined ? 1 : alpha; ctx.fillStyle = col;
      for (const p of pts) { ctx.beginPath(); ctx.arc(P.X(p[0]), P.Y(p[1]), r * dpr, 0, 2 * Math.PI); ctx.fill(); }
      ctx.globalAlpha = 1;
    };
    P.dot = (p, r, col, alpha, stroke) => {
      ctx.globalAlpha = alpha === undefined ? 1 : alpha; ctx.fillStyle = col;
      ctx.beginPath(); ctx.arc(P.X(p[0]), P.Y(p[1]), r * dpr, 0, 2 * Math.PI); ctx.fill();
      if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = dpr; ctx.stroke(); }
      ctx.globalAlpha = 1;
    };
    P.arrow = (p, v, col, alpha, width, head) => {   // v in world units
      const x0 = P.X(p[0]), y0 = P.Y(p[1]), x1 = P.X(p[0] + v[0]), y1 = P.Y(p[1] + v[1]);
      const L = Math.hypot(x1 - x0, y1 - y0); if (L < 1e-6) return;
      const hl = Math.min((head || 9) * dpr, 0.45 * L), ux = (x1 - x0) / L, uy = (y1 - y0) / L;
      ctx.globalAlpha = alpha === undefined ? 1 : alpha; ctx.strokeStyle = ctx.fillStyle = col;
      ctx.lineWidth = (width || 1.5) * dpr; ctx.lineCap = 'round';
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1 - ux * hl * 0.8, y1 - uy * hl * 0.8); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(x1, y1);
      ctx.lineTo(x1 - ux * hl - uy * hl * 0.5, y1 - uy * hl + ux * hl * 0.5);
      ctx.lineTo(x1 - ux * hl + uy * hl * 0.5, y1 - uy * hl - ux * hl * 0.5);
      ctx.closePath(); ctx.fill(); ctx.globalAlpha = 1;
    };
    P.line = (pts, col, alpha, width) => {
      if (pts.length < 2) return;
      ctx.globalAlpha = alpha === undefined ? 1 : alpha; ctx.strokeStyle = col; ctx.lineWidth = (width || 1) * dpr;
      ctx.beginPath(); ctx.moveTo(P.X(pts[0][0]), P.Y(pts[0][1]));
      for (let i = 1; i < pts.length; i++) ctx.lineTo(P.X(pts[i][0]), P.Y(pts[i][1]));
      ctx.stroke(); ctx.globalAlpha = 1;
    };
    P.quiver = (field, n, col, alpha, len) => {      // normalised arrows on an n x n grid
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
        const p = [-lim + (i + 0.5) * 2 * lim / n, -lim + (j + 0.5) * 2 * lim / n];
        const v = field(p), L = Math.hypot(v[0], v[1]) + 1e-9;
        const s = (len || 0.6) * lim / n;
        P.arrow(p, [v[0] / L * s, v[1] / L * s], col, alpha, 1, 4);
      }
    };
    P.text = (s, x, y, col, px) => {
      ctx.fillStyle = col || COL.ink; ctx.font = `${(px || 13) * dpr}px sans-serif`; ctx.fillText(s, x * dpr, y * dpr);
    };
    P.toWorld = (evt) => {
      const r = c.getBoundingClientRect();
      return [(evt.clientX - r.left) / r.width * 2 * lim - lim, lim - (evt.clientY - r.top) / r.height * 2 * lim];
    };
    return P;
  }

  function slider(parent, label, min, max, step, value, fmt, onInput) {
    const row = el('div', 'fm-row', parent);
    const lab = el('label', null, row);
    const inp = el('input', null, row);
    Object.assign(inp, { type: 'range', min, max, step, value });
    const upd = () => { lab.innerHTML = `${label} = <b>${fmt(+inp.value)}</b>`; };
    inp.addEventListener('input', () => { upd(); onInput(+inp.value); });
    upd();
    return { get value() { return +inp.value; }, set value(v) { inp.value = v; upd(); } };
  }

  function buttons(parent, options, initial, onSelect, colors) {
    const row = el('div', 'fm-btns', parent);
    const bs = options.map((o, i) => {
      const b = el('button', 'fm-btn', row, o);
      if (colors) b.style.borderColor = colors[i];
      b.addEventListener('click', () => { bs.forEach(x => x.classList.remove('active')); b.classList.add('active'); onSelect(i); });
      return b;
    });
    bs[initial].classList.add('active');
    return bs;
  }

  function layout(root) {
    root.innerHTML = '';
    const plots = el('div', 'fm-plots', root);
    const ctrl = el('div', 'fm-controls', root);
    return { plots, ctrl };
  }

  // animation loop helper: step() returns false when finished
  function looper(step, draw, holdMs) {
    let raf = null, holdUntil = 0, running = false, done = false;
    const tick = (ts) => {
      if (!running) return;
      if (!done) { done = step() === false; if (done) holdUntil = ts + (holdMs || 1500); }
      draw();
      raf = requestAnimationFrame(tick);
    };
    return {
      start() { if (running) return; running = true; raf = requestAnimationFrame(tick); },
      stop() { running = false; if (raf) cancelAnimationFrame(raf); },
      restart() { done = false; },
      get finished() { return done; },
    };
  }

  // ------------------------------------------------------------------ widgets
  const W = {};

  // 1. Euler's method on u(x) = A x (spiral sink) -------------------------------------
  W['euler-steps'] = function (root) {
    const { plots, ctrl } = layout(root);
    const lim = 3, P = makePlot(plots, 470, lim);
    const A = [[-0.5, -3], [3, -0.5]];
    const u = x => [A[0][0] * x[0] + A[0][1] * x[1], A[1][0] * x[0] + A[1][1] * x[1]];
    const exact = (x0, t) => {                      // expm(tA) x0 = e^{-t/2} R(3t) x0
      const e = Math.exp(-0.5 * t), c = Math.cos(3 * t), s = Math.sin(3 * t);
      return [e * (c * x0[0] - s * x0[1]), e * (s * x0[0] + c * x0[1])];
    };
    let n = 4, x0 = [2, 0];
    const out = el('div', 'fm-readout', null);
    const draw = () => {
      P.clear(); P.quiver(u, 15, COL.cond, 0.35, 0.7);
      const ex = []; for (let k = 0; k <= 200; k++) ex.push(exact(x0, k / 200));
      P.line(ex, COL.ink, 1, 2.5);
      const eu = [x0]; let x = x0;
      for (let k = 0; k < n; k++) { const v = u(x); x = [x[0] + v[0] / n, x[1] + v[1] / n]; eu.push(x); }
      P.line(eu, COL.marg, 1, 2); P.dots(eu, 3.5, COL.marg);
      P.dot(x0, 6, COL.ink); P.dot(ex[200], 5, COL.ink, 1, '#fff');
      const err = Math.hypot(x[0] - ex[200][0], x[1] - ex[200][1]);
      out.innerHTML = `X<sub>t+h</sub> = X<sub>t</sub> + h·u<sub>t</sub>(X<sub>t</sub>),  h = 1/${n}<br>` +
        `error at t = 1:  <b>${err.toFixed(3)}</b>`;
    };
    el('div', 'fm-title', ctrl, 'Euler&rsquo;s method');
    slider(ctrl, 'steps n', 1, 60, 1, n, v => v, v => { n = v; draw(); });
    ctrl.appendChild(out);
    el('div', 'fm-legend', ctrl, `<span style="color:${COL.ink}">━ exact flow ψ<sub>t</sub>(x<sub>0</sub>)</span><br>` +
      `<span style="color:${COL.marg}">●━ Euler</span><br><span style="color:${COL.cond}">→ u<sub>t</sub>(x) = Ax</span>` +
      `<br><i>click / drag to move x<sub>0</sub></i>`);
    let dragging = false;
    P.c.addEventListener('pointerdown', e => { dragging = true; x0 = P.toWorld(e); draw(); });
    P.c.addEventListener('pointermove', e => { if (dragging) { x0 = P.toWorld(e); draw(); } });
    window.addEventListener('pointerup', () => { dragging = false; });
    draw();
    return { start() { }, stop() { } };
  };

  // 2. Conditional vs marginal probability path -----------------------------------------
  W['prob-path'] = function (root) {
    const { plots, ctrl } = layout(root);
    const lim = 3.2, P = makePlot(plots, 470, lim);
    const r = rng(3), M = 1500, zStar = [1.5, 1.2];
    const eps = gaussCloud(M, 7), idx = Array.from({ length: M }, () => Math.floor(r.u() * DATA.checker.length));
    let t = 0, mode = 1, playing = false;
    const draw = () => {
      P.clear();
      if (mode === 1) P.dots(DATA.checker, 2, COL.data, 0.25); else P.dot(zStar, 6, COL.cond, 1, '#fff');
      const pts = eps.map((e, i) => { const z = mode === 1 ? DATA.checker[idx[i]] : zStar; return [t * z[0] + (1 - t) * e[0], t * z[1] + (1 - t) * e[1]]; });
      P.dots(pts, 1.6, mode === 1 ? COL.marg : COL.cond, 0.75);
      P.text(`t = ${t.toFixed(2)}`, 10, 22);
    };
    el('div', 'fm-title', ctrl, 'Probability paths');
    buttons(ctrl, ['conditional p<sub>t</sub>(x|z)', 'marginal p<sub>t</sub>(x)'], mode, i => { mode = i; draw(); });
    const sl = slider(ctrl, 't', 0, 1, 0.01, t, v => v.toFixed(2), v => { t = v; playing = false; draw(); });
    const play = el('button', 'fm-btn', ctrl, '▶ play');
    play.addEventListener('click', () => { t = 0; playing = true; });
    el('div', 'fm-readout', ctrl, 'x = t·z + (1−t)·ε,  ε ~ N(0, I)<br>' +
      (`<span class="fm-small">each dot is one fixed (z, ε) pair, so it moves on a straight line. ` +
       `These are samples of the path, <b>not</b> the trajectories of the marginal ODE.</span>`));
    const loop = looper(() => { if (playing) { t = Math.min(1, t + 0.008); sl.value = t; if (t >= 1) playing = false; } return true; }, draw);
    draw();
    return loop;
  };

  // 3. Marginal vector field = posterior-weighted average ---------------------------------
  W['marginal-field'] = function (root) {
    const { plots, ctrl } = layout(root);
    const lim = 3, P = makePlot(plots, 480, lim);
    const Z = DATA.small;
    let x = [0.4, -0.3], t = 0.5, showField = false;
    const out = el('div', 'fm-readout', null);
    const draw = () => {
      P.clear();
      if (showField) P.quiver(p => FM.velocity(p, t, Z), 17, COL.marg, 0.3, 0.75);
      const { mean, w } = FM.posteriorMean(x, t, Z);
      const wmax = Math.max(...w);
      Z.forEach((z, i) => P.arrow(x, [0.85 * (z[0] - x[0]), 0.85 * (z[1] - x[1])], COL.cond, 0.08 + 0.92 * w[i] / wmax, 2, 8));
      Z.forEach((z, i) => P.dot(z, 3 + 16 * Math.sqrt(w[i]), COL.data, 1, COL.ink));
      P.arrow(x, [0.85 * (mean[0] - x[0]), 0.85 * (mean[1] - x[1])], COL.marg, 1, 5, 16);
      P.dot(x, 6, COL.ink, 1, '#fff');
      P.text(`t = ${t.toFixed(2)}`, 10, 22);
      const order = Array.from(w.keys()).sort((a, b) => w[b] - w[a]).slice(0, 3);
      out.innerHTML = 'largest posterior weights w<sub>i</sub>(x,t):<br>' +
        order.map(i => `z<sub>${i}</sub>: <b>${w[i].toFixed(2)}</b>`).join('&nbsp;&nbsp; ');
    };
    el('div', 'fm-title', ctrl, 'u<sub>t</sub>(x) = Σ<sub>i</sub> w<sub>i</sub>(x,t) · u<sub>t</sub>(x | z<sub>i</sub>)');
    slider(ctrl, 't', 0, 0.97, 0.01, t, v => v.toFixed(2), v => { t = v; draw(); });
    buttons(ctrl, ['hide field', 'show field u<sub>t</sub>'], 0, i => { showField = i === 1; draw(); });
    ctrl.appendChild(out);
    el('div', 'fm-legend', ctrl,
      `<span style="color:${COL.data}">●</span> data z<sub>i</sub> (size = posterior weight)<br>` +
      `<span style="color:${COL.cond}">→</span> conditional u<sub>t</sub>(x|z<sub>i</sub>) (opacity = weight)<br>` +
      `<span style="color:${COL.marg}">➜</span> marginal u<sub>t</sub>(x)<br><i>drag the black point x</i>`);
    let dragging = false;
    P.c.addEventListener('pointerdown', e => { dragging = true; x = P.toWorld(e); draw(); });
    P.c.addEventListener('pointermove', e => { if (dragging) { x = P.toWorld(e); draw(); } });
    window.addEventListener('pointerup', () => { dragging = false; });
    draw();
    return { start() { }, stop() { } };
  };

  // shared particle simulator for the ODE / SDE / CFG widgets ------------------------------
  function particleSim(opts) {
    // opts: M, seed, nSteps, drift(x,t) -> v, sigma(t) (optional), nTrails
    const M = opts.M, n = opts.nSteps, nTr = opts.nTrails || 0;
    let X, k, trails, noise;
    const reset = () => {
      X = gaussCloud(M, opts.seed); k = 0; noise = rng(opts.seed + 99);
      trails = Array.from({ length: nTr }, (_, j) => [X[Math.floor(j * M / nTr)].slice()]);
    };
    reset();
    const step = () => {
      if (k >= n) return false;
      const t = k / n, h = 1 / n, sg = opts.sigma ? opts.sigma(t) : 0;
      for (let i = 0; i < M; i++) {
        const v = opts.drift(X[i], t);
        X[i][0] += h * v[0]; X[i][1] += h * v[1];
        if (sg > 0) { const s = sg * Math.sqrt(h); X[i][0] += s * noise.n(); X[i][1] += s * noise.n(); }
      }
      trails.forEach((tr, j) => tr.push(X[Math.floor(j * M / nTr)].slice()));
      k++;
      return true;
    };
    return { reset, step, get X() { return X; }, get t() { return k / n; }, get trails() { return trails; } };
  }

  // 4. ODE with the conditional vs the marginal vector field ------------------------------
  W['cond-vs-marg-ode'] = function (root) {
    const { plots, ctrl } = layout(root);
    const lim = 3.2, P = makePlot(plots, 480, lim);
    const zStar = [1.5, 1.2];
    const modes = [
      { name: 'conditional (one z)', field: (x, t) => FM.condVelocity(x, t, zStar), col: COL.cond },
      { name: 'marginal (400 points)', Z: DATA.checker, col: COL.marg },
      { name: 'marginal (10 points)', Z: DATA.small, col: COL.marg },
    ];
    modes.forEach(m => { if (!m.field) m.field = (x, t) => FM.velocity(x, t, m.Z); });
    let mode = 1;
    const sim = particleSim({ M: 700, seed: 1, nSteps: 120, nTrails: 30, drift: (x, t) => modes[mode].field(x, t) });
    const draw = () => {
      const m = modes[mode];
      P.clear();
      if (m.Z) P.dots(m.Z, m.Z.length < 50 ? 6 : 2, COL.data, m.Z.length < 50 ? 0.9 : 0.25);
      else P.dot(zStar, 6, COL.cond, 1, '#fff');
      sim.trails.forEach(tr => P.line(tr, m.col, 0.45, 1));
      P.dots(sim.X, 1.6, COL.ink, 0.8);
      P.text(`t = ${sim.t.toFixed(2)}`, 10, 22);
    };
    el('div', 'fm-title', ctrl, 'dX<sub>t</sub>/dt = u<sub>t</sub>(X<sub>t</sub>),  X<sub>0</sub> ~ N(0, I)');
    buttons(ctrl, modes.map(m => m.name), mode, i => { mode = i; sim.reset(); loop.restart(); });
    const rb = el('button', 'fm-btn', ctrl, '↻ replay');
    rb.addEventListener('click', () => { sim.reset(); loop.restart(); });
    el('div', 'fm-legend', ctrl,
      'conditional: everything collapses onto one point z.<br>' +
      'marginal: noise becomes the data distribution.<br>' +
      '10 points: the <b>exact</b> marginal field memorises the training set.');
    const loop = looper(sim.step, draw, 2000);
    let wasDone = false;
    const auto = looper(() => true, () => { if (loop.finished && !wasDone) { wasDone = true; setTimeout(() => { sim.reset(); loop.restart(); wasDone = false; }, 2500); } });
    draw();
    return { start() { loop.start(); auto.start(); }, stop() { loop.stop(); auto.stop(); } };
  };

  // 5. SDE extension trick: same marginals for every sigma ---------------------------------
  W['sde-sigma'] = function (root) {
    const { plots, ctrl } = layout(root);
    const lim = 3.2;
    const box1 = el('div', 'fm-plotbox', plots), box2 = el('div', 'fm-plotbox', plots);
    const P1 = makePlot(box1, 360, lim), P2 = makePlot(box2, 360, lim);
    const cap1 = el('div', 'fm-cap', box1, 'ODE (σ = 0)'), cap2 = el('div', 'fm-cap', box2, '');
    const Z = DATA.checker;
    let sigma = 2.0;
    const drift = sg => (x, t) => {                  // u_t + sigma_t^2 / 2 * score
      const { mean } = FM.posteriorMean(x, t, Z), s = sg * (1 - t);
      const u = [(mean[0] - x[0]) / (1 - t), (mean[1] - x[1]) / (1 - t)];
      const sc = [(t * mean[0] - x[0]) / ((1 - t) * (1 - t)), (t * mean[1] - x[1]) / ((1 - t) * (1 - t))];
      return [u[0] + 0.5 * s * s * sc[0], u[1] + 0.5 * s * s * sc[1]];
    };
    const ode = particleSim({ M: 500, seed: 5, nSteps: 150, nTrails: 15, drift: drift(0) });
    let sde = null;
    const mkSde = () => { sde = particleSim({ M: 500, seed: 5, nSteps: 150, nTrails: 15, drift: drift(sigma), sigma: t => sigma * (1 - t) }); };
    mkSde();
    const drawOne = (P, sim, col) => {
      P.clear(); P.dots(Z, 2, COL.data, 0.2);
      sim.trails.forEach(tr => P.line(tr, col, 0.55, 1));
      P.dots(sim.X, 1.6, COL.ink, 0.8);
      P.text(`t = ${sim.t.toFixed(2)}`, 10, 22);
    };
    const draw = () => { drawOne(P1, ode, COL.net); drawOne(P2, sde, COL.marg); cap2.innerHTML = `SDE (σ = ${sigma.toFixed(1)})`; };
    const step = () => { const a = ode.step(), b = sde.step(); return a || b; };
    const loop = looper(step, draw, 2500);
    const restart = () => { ode.reset(); mkSde(); loop.restart(); };
    el('div', 'fm-title', ctrl, 'dX<sub>t</sub> = [u<sub>t</sub> + ½σ<sub>t</sub>²∇log p<sub>t</sub>] dt + σ<sub>t</sub> dW<sub>t</sub>');
    slider(ctrl, 'σ', 0, 4, 0.1, sigma, v => v.toFixed(1), v => { sigma = v; restart(); });
    const rb = el('button', 'fm-btn', ctrl, '↻ replay');
    rb.addEventListener('click', restart);
    el('div', 'fm-legend', ctrl, 'σ<sub>t</sub> = σ·(1−t). Individual paths get noisier, but at every t ' +
      'the <b>cloud</b> has the same distribution p<sub>t</sub> on both sides.');
    let pending = false;
    const auto = looper(() => true, () => { if (loop.finished && !pending) { pending = true; setTimeout(() => { restart(); pending = false; }, 2500); } });
    draw();
    return { start() { loop.start(); auto.start(); }, stop() { loop.stop(); auto.stop(); } };
  };

  // 6. Classifier-free guidance ---------------------------------------------------------
  W['cfg'] = function (root) {
    const { plots, ctrl } = layout(root);
    const lim = 4, P = makePlot(plots, 480, lim);
    const pts = DATA.blobs, lab = DATA.blobLabels;
    const byClass = [0, 1, 2].map(c => pts.filter((_, i) => lab[i] === c));
    let y = 0, w = 1.0;
    const sim = particleSim({ M: 450, seed: 2, nSteps: 100, nTrails: 12, drift: (x, t) => FM.cfg(x, t, pts, byClass[y], w) });
    const draw = () => {
      P.clear();
      pts.forEach((p, i) => P.dot(p, 2.2, COL.classes[lab[i]], 0.22));
      const col = w === 0 ? COL.ink : COL.classes[y];
      sim.trails.forEach(tr => P.line(tr, col, 0.4, 1));
      P.dots(sim.X, 2, col, 0.9);
      P.text(`t = ${sim.t.toFixed(2)}`, 10, 22);
    };
    const loop = looper(sim.step, draw, 2500);
    const restart = () => { sim.reset(); loop.restart(); };
    const titleEl = el('div', 'fm-title', ctrl, '\\(\\tilde{u}_t(x \\mid y) = (1 - \\marg{w})\\,u_t(x \\mid \\varnothing) + \\marg{w}\\,u_t(x \\mid y)\\)');
    buttons(ctrl, ['class 0', 'class 1', 'class 2'], y, i => { y = i; restart(); }, COL.classes);
    let updateActiveLegend = () => {};
    slider(ctrl, 'guidance w', 0, 8, 0.25, w, v => v.toFixed(2) + (v === 0 ? ' (unconditional)' : v === 1 ? ' (no guidance)' : ''),
      v => { w = v; updateActiveLegend(); restart(); });
    const rb = el('button', 'fm-btn', ctrl, '↻ replay');
    rb.addEventListener('click', restart);
    const legendEl = el('div', 'fm-legend', ctrl);
    const legendItems = [
      el('div', 'fm-legend-item', legendEl, '<strong>\\(w = 0\\):</strong> unconditional (ignores label, covers all classes)'),
      el('div', 'fm-legend-item', legendEl, '<strong>\\(w = 1\\):</strong> conditional model (follows class \\(y\\), with overlap)'),
      el('div', 'fm-legend-item', legendEl, '<strong>\\(w &gt; 1\\):</strong> pushed away from other classes (higher fidelity, less diversity)'),
    ];
    updateActiveLegend = () => {
      const idx = w === 0 ? 0 : (w === 1 ? 1 : 2);
      legendItems.forEach((item, i) => item.classList.toggle('is-active', i === idx));
    };
    updateActiveLegend();
    const typesetCfgMath = () => {
      if (window.MathJax && window.MathJax.typesetPromise) {
        const targets = [titleEl, legendEl].filter(node => !node.querySelector('mjx-container'));
        if (targets.length) window.MathJax.typesetPromise(targets).catch(() => {});
      }
    };
    typesetCfgMath();
    if (window.Reveal) {
      window.Reveal.on('ready', typesetCfgMath);
      window.Reveal.on('slidechanged', typesetCfgMath);
    }
    draw();
    return loop;
  };

  // --------------------------------------------------- fragment video control
  function getFragmentVideos(root) {
    if (!root) return [];
    if (root.matches && root.matches('video[data-fragment-play]')) return [root];
    return root.querySelectorAll ? Array.from(root.querySelectorAll('video[data-fragment-play]')) : [];
  }
  function resetVideo(v) {
    v.pause();
    try { v.currentTime = 0; } catch (_) {}
  }
  function syncFragmentVideos() {
    const cur = window.Reveal && Reveal.getCurrentSlide ? Reveal.getCurrentSlide() : null;
    document.querySelectorAll('video[data-fragment-play]').forEach(v => {
      const frag = v.closest('.fragment');
      const sec = v.closest('section');
      const onSlide = cur && sec && cur === sec;
      const shown = !frag || frag.classList.contains('visible');
      if (onSlide && shown) {
        try { v.currentTime = 0; } catch (_) {}
        v.play().catch(() => {});
      } else {
        resetVideo(v);
      }
    });
  }
  function hookFragmentVideos() {
    if (!window.Reveal) return;
    Reveal.on('fragmentshown', e => {
      const frags = e.fragments || (e.fragment ? [e.fragment] : []);
      frags.forEach(f => getFragmentVideos(f).forEach(v => {
        try { v.currentTime = 0; } catch (_) {}
        v.play().catch(() => {});
      }));
    });
    Reveal.on('fragmenthidden', e => {
      const frags = e.fragments || (e.fragment ? [e.fragment] : []);
      frags.forEach(f => getFragmentVideos(f).forEach(resetVideo));
    });
    Reveal.on('slidechanged', syncFragmentVideos);
    if (Reveal.isReady && Reveal.isReady()) syncFragmentVideos(); else Reveal.on('ready', syncFragmentVideos);
  }

  // ------------------------------------------------------------------ lifecycle
  const instances = [];
  function mountAll() {
    document.querySelectorAll('.fm-widget').forEach(div => {
      const name = div.dataset.widget;
      if (!W[name]) { div.textContent = `unknown widget: ${name}`; return; }
      try { instances.push({ div, w: W[name](div) }); }
      catch (e) { div.textContent = `widget ${name} failed: ${e}`; console.error(e); }
    });
  }
  function activate() {
    const cur = window.Reveal && Reveal.getCurrentSlide ? Reveal.getCurrentSlide() : null;
    instances.forEach(({ div, w }) => {
      if (cur && cur.contains(div)) w.start(); else w.stop();
    });
  }
  function init() {
    hookFragmentVideos();
    if (!DATA) { console.error('FM_DATA missing: run section 13 of the notebook'); return; }
    mountAll();
    if (window.Reveal) {
      Reveal.on('slidechanged', activate);
      if (Reveal.isReady && Reveal.isReady()) activate(); else Reveal.on('ready', activate);
    }
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
})();
