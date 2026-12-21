// Small SVG chart helpers: horizontal bars, multi-line with crosshair, forest plot (mean + interval).
// Marks: 2px lines, 8px markers, bars with a 4px rounded data end, hairline grid, one tooltip element.
const C = (() => {
  const NS = 'http://www.w3.org/2000/svg';
  const tip = () => document.getElementById('tip');

  function el(tag, attrs = {}, parent) {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) e.setAttribute(k, v);
    if (parent) parent.appendChild(e);
    return e;
  }
  function esc(s) { return String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])); }

  function ticks(lo, hi, n = 5) {
    if (!isFinite(lo) || !isFinite(hi)) return [];
    if (lo === hi) { lo -= 1; hi += 1; }
    const span = hi - lo, raw = span / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= n) || 10 * mag;
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }
  function extent(vals, pad = 0.06, incl) {
    let lo = Math.min(...vals), hi = Math.max(...vals);
    if (incl !== undefined) { lo = Math.min(lo, incl); hi = Math.max(hi, incl); }
    const p = (hi - lo || Math.abs(hi) || 1) * pad;
    return [lo - p, hi + p];
  }

  function showTip(html, ev) {
    const t = tip();
    t.innerHTML = html;
    t.style.display = 'block';
    const r = t.getBoundingClientRect();
    let x = ev.clientX + 14, y = ev.clientY + 14;
    if (x + r.width > innerWidth - 8) x = ev.clientX - r.width - 14;
    if (y + r.height > innerHeight - 8) y = ev.clientY - r.height - 14;
    t.style.left = x + 'px'; t.style.top = y + 'px';
  }
  function hideTip() { tip().style.display = 'none'; }
  // left margin that fits the longest row label (CJK ~12px, others ~6.8px at 11.5px)
  function labelPad(names) {
    const w = Math.max(...names.map(s => [...String(s)].reduce((a, ch) => a + (ch.charCodeAt(0) > 0x2e80 ? 12 : 6.8), 0)));
    return Math.min(340, Math.max(110, Math.ceil(w) + 18));
  }
  function key(color, name) { return `<span class="k"><i style="background:${color}"></i>${esc(name)}</span>`; }

  // ------------------------------------------------------------ horizontal bars (one bar per model)
  function bars(host, o) {
    const items = o.items.filter(d => d.value !== null && d.value !== undefined && isFinite(d.value));
    host.innerHTML = '';
    if (!items.length) { host.innerHTML = '<div class="empty">沒有資料</div>'; return; }
    const W = host.clientWidth || 420, rowH = 22, padL = o.padL || labelPad(items.map(d => d.name)), padR = 56, padT = 6, padB = 24;
    const H = padT + padB + rowH * items.length;
    const svg = el('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}` }, host);
    const vals = items.map(d => d.value).concat(o.ref ? [o.ref.value] : []);
    let lo = o.zero === false ? Math.min(...vals) : Math.min(0, ...vals);
    let hi = Math.max(...vals);
    if (o.zero === false) { const p = (hi - lo) * 0.15 || 1; lo -= p; }
    hi += (hi - lo) * 0.04;
    const x = v => padL + (v - lo) / (hi - lo) * (W - padL - padR);
    const g = el('g', { class: 'grid' }, svg);
    for (const t of ticks(lo, hi, 4)) {
      el('line', { x1: x(t), x2: x(t), y1: padT, y2: H - padB }, g);
      el('text', { x: x(t), y: H - 8, 'text-anchor': 'middle' }, svg).textContent = o.fmt ? o.fmt(t, true) : t;
    }
    items.forEach((d, i) => {
      const y0 = padT + i * rowH + 4, h = rowH - 8, x0 = x(Math.max(lo, 0 < lo ? lo : 0)), x1 = x(d.value);
      const r = Math.min(4, Math.abs(x1 - x0), h / 2);
      const path = x1 >= x0
        ? `M${x0},${y0}H${x1 - r}Q${x1},${y0} ${x1},${y0 + r}V${y0 + h - r}Q${x1},${y0 + h} ${x1 - r},${y0 + h}H${x0}Z`
        : `M${x0},${y0}H${x1 + r}Q${x1},${y0} ${x1},${y0 + r}V${y0 + h - r}Q${x1},${y0 + h} ${x1 + r},${y0 + h}H${x0}Z`;
      const p = el('path', { d: path, fill: d.color, opacity: d.faded ? 0.45 : 1 }, svg);
      el('text', { x: padL - 8, y: y0 + h / 2 + 4, 'text-anchor': 'end', class: 'lbl' }, svg).textContent = d.name;
      el('text', { x: x1 + 5, y: y0 + h / 2 + 4, class: d.bold ? 'lbl' : '', 'font-weight': d.bold ? 700 : 400 }, svg)
        .textContent = o.fmt ? o.fmt(d.value) : d.value.toFixed(2);
      const hit = el('rect', { x: 0, y: y0 - 4, width: W, height: rowH, fill: 'transparent' }, svg);
      hit.addEventListener('mousemove', ev => showTip(`<div class="row">${key(d.color, d.name)}<b>${o.fmt ? o.fmt(d.value) : d.value}</b></div>${d.tip || ''}`, ev));
      hit.addEventListener('mouseleave', hideTip);
      p.style.pointerEvents = 'none';
    });
    if (o.ref) {
      const rx = x(o.ref.value);
      el('line', { x1: rx, x2: rx, y1: padT - 2, y2: H - padB, class: 'zero', 'stroke-dasharray': '4 3' }, svg);
      el('text', { x: rx + 4, y: H - padB - 4, 'font-size': 11 }, svg).textContent = o.ref.label;
    }
  }

  // ------------------------------------------------------------ multi-line chart with crosshair tooltip
  function lines(host, o) {
    host.innerHTML = '';
    const series = o.series.filter(s => s.points.some(p => p[1] !== null && isFinite(p[1])));
    if (!series.length) { host.innerHTML = '<div class="empty">沒有資料</div>'; return; }
    const W = host.clientWidth || 600, H = o.height || 300, padL = 52, padR = 16, padT = 10, padB = 40;
    const svg = el('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}` }, host);
    const xs = series.flatMap(s => s.points.map(p => p[0]));
    const ys = series.flatMap(s => s.points.map(p => p[1])).filter(v => v !== null && isFinite(v));
    const [x0, x1] = o.xDomain || [Math.min(...xs), Math.max(...xs)];
    const [y0, y1] = o.yDomain || extent(ys, 0.06, o.yIncl);
    const X = v => padL + (v - x0) / ((x1 - x0) || 1) * (W - padL - padR);
    const Y = v => padT + (1 - (v - y0) / ((y1 - y0) || 1)) * (H - padT - padB);
    for (const b of (o.bands || [])) el('rect', { x: X(b[0]), width: Math.max(1, X(b[1]) - X(b[0])), y: padT, height: H - padT - padB, fill: 'var(--warn-bg)' }, svg);
    const g = el('g', { class: 'grid' }, svg);
    for (const t of ticks(y0, y1, 5)) {
      el('line', { x1: padL, x2: W - padR, y1: Y(t), y2: Y(t) }, g);
      el('text', { x: padL - 6, y: Y(t) + 4, 'text-anchor': 'end' }, svg).textContent = o.yFmt ? o.yFmt(t) : t;
    }
    for (const t of (o.xTicks || ticks(x0, x1, 6))) {
      el('text', { x: X(t), y: H - padB + 16, 'text-anchor': 'middle' }, svg).textContent = o.xFmt ? o.xFmt(t) : t;
    }
    el('line', { x1: padL, x2: W - padR, y1: H - padB, y2: H - padB, class: 'axis', stroke: 'var(--axis)' }, svg);
    if (o.yRef !== undefined) el('line', { x1: padL, x2: W - padR, y1: Y(o.yRef), y2: Y(o.yRef), class: 'zero' }, svg);
    if (o.xLabel) el('text', { x: (padL + W - padR) / 2, y: H - 6, 'text-anchor': 'middle' }, svg).textContent = o.xLabel;
    if (o.yLabel) el('text', { x: 12, y: padT + (H - padT - padB) / 2, transform: `rotate(-90 12 ${padT + (H - padT - padB) / 2})`, 'text-anchor': 'middle' }, svg).textContent = o.yLabel;
    for (const m of (o.markers || [])) {
      if (m.x < x0 || m.x > x1) continue;
      el('line', { x1: X(m.x), x2: X(m.x), y1: padT, y2: H - padB, stroke: m.color || 'var(--axis)', 'stroke-dasharray': m.solid ? null : '2 3', 'stroke-width': m.solid ? 1.5 : 1, opacity: m.solid ? 0.6 : 1 }, svg);
      if (m.label) el('text', { x: X(m.x) + 4, y: padT + 12, fill: 'var(--text-secondary)', 'font-size': 11 }, svg).textContent = m.label;
    }
    for (const s of series) {
      const pts = s.points.filter(p => p[1] !== null && isFinite(p[1]));
      const d = pts.map((p, i) => `${i ? 'L' : 'M'}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join('');
      el('path', { d, fill: 'none', stroke: s.color, 'stroke-width': s.width || 2, 'stroke-dasharray': s.dash ? '6 4' : null, 'stroke-linejoin': 'round', 'stroke-linecap': 'round', opacity: s.faded ? 0.5 : 1 }, svg);
      if (o.dots !== false && pts.length <= 40) for (const p of pts) el('circle', { cx: X(p[0]), cy: Y(p[1]), r: 4, fill: s.color, stroke: 'var(--surface-1)', 'stroke-width': 2 }, svg);
    }
    // crosshair
    const cross = el('line', { y1: padT, y2: H - padB, stroke: 'var(--text-secondary)', 'stroke-width': 1, visibility: 'hidden' }, svg);
    const hit = el('rect', { x: padL, y: padT, width: W - padL - padR, height: H - padT - padB, fill: 'transparent' }, svg);
    const allX = [...new Set(xs)].sort((a, b) => a - b);
    hit.addEventListener('mousemove', ev => {
      const r = svg.getBoundingClientRect();
      const mx = x0 + (ev.clientX - r.left - padL) / (W - padL - padR) * (x1 - x0);
      let best = allX[0];
      for (const v of allX) if (Math.abs(v - mx) < Math.abs(best - mx)) best = v;
      cross.setAttribute('x1', X(best)); cross.setAttribute('x2', X(best)); cross.setAttribute('visibility', 'visible');
      const rows = series.map(s => {
        const p = s.points.find(q => q[0] === best);
        return p && p[1] !== null && isFinite(p[1]) ? [s, p[1]] : null;
      }).filter(Boolean).sort((a, b) => a[1] - b[1]);
      showTip(`<div class="t">${o.xFmt ? o.xFmt(best, true) : best}${o.xTipExtra ? o.xTipExtra(best) : ''}</div>` +
        rows.map(([s, v]) => `<div class="row">${key(s.color, s.name)}<b>${o.yFmt ? o.yFmt(v, true) : v.toFixed(2)}</b></div>`).join(''), ev);
    });
    hit.addEventListener('mouseleave', () => { cross.setAttribute('visibility', 'hidden'); hideTip(); });
  }

  // ------------------------------------------------------------ forest plot: mean and 95 % interval per row
  function forest(host, o) {
    host.innerHTML = '';
    const rows = o.rows.filter(r => r.mean !== null && isFinite(r.mean));
    if (!rows.length) { host.innerHTML = '<div class="empty">沒有資料</div>'; return; }
    const W = host.clientWidth || 420, rowH = 28, padL = o.padL || labelPad(rows.map(d => d.name)), padR = 70, padT = 6, padB = 26;
    const H = padT + padB + rowH * rows.length;
    const svg = el('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}` }, host);
    const vals = rows.flatMap(r => [r.lo, r.hi, r.mean]).filter(isFinite);
    const [lo, hi] = extent(vals, 0.12, 0);
    const X = v => padL + (v - lo) / (hi - lo) * (W - padL - padR);
    const g = el('g', { class: 'grid' }, svg);
    for (const t of ticks(lo, hi, 5)) {
      el('line', { x1: X(t), x2: X(t), y1: padT, y2: H - padB }, g);
      el('text', { x: X(t), y: H - 8, 'text-anchor': 'middle' }, svg).textContent = o.fmt(t, true);
    }
    el('line', { x1: X(0), x2: X(0), y1: padT - 2, y2: H - padB, class: 'zero' }, svg);
    if (o.leftLabel) el('text', { x: X(lo) + 2, y: padT + 10 }, svg).textContent = o.leftLabel;
    if (o.rightLabel) el('text', { x: X(hi) - 2, y: padT + 10, 'text-anchor': 'end' }, svg).textContent = o.rightLabel;
    rows.forEach((r, i) => {
      const cy = padT + i * rowH + rowH / 2 + 4;
      el('text', { x: padL - 8, y: cy + 4, 'text-anchor': 'end', class: 'lbl' }, svg).textContent = r.name;
      if (isFinite(r.lo) && isFinite(r.hi)) {
        el('line', { x1: X(r.lo), x2: X(r.hi), y1: cy, y2: cy, stroke: r.color, 'stroke-width': 2, 'stroke-linecap': 'round' }, svg);
        for (const v of [r.lo, r.hi]) el('line', { x1: X(v), x2: X(v), y1: cy - 5, y2: cy + 5, stroke: r.color, 'stroke-width': 2 }, svg);
      }
      el('circle', { cx: X(r.mean), cy, r: 5, fill: r.color, stroke: 'var(--surface-1)', 'stroke-width': 2 }, svg);
      el('text', { x: W - padR + 8, y: cy + 4, class: 'lbl', 'font-weight': r.sig ? 700 : 400 }, svg).textContent = o.fmt(r.mean);
      const hit = el('rect', { x: 0, y: cy - rowH / 2, width: W, height: rowH, fill: 'transparent' }, svg);
      hit.addEventListener('mousemove', ev => showTip(`<div class="row">${key(r.color, r.name)}<b>${o.fmt(r.mean)}</b></div><div class="t">95% 區間 ${o.fmt(r.lo)} ～ ${o.fmt(r.hi)}</div>${r.tip || ''}`, ev));
      hit.addEventListener('mouseleave', hideTip);
    });
  }

  // ------------------------------------------------------------ dot plot on a value axis that need not start at 0
  function dots(host, o) {
    host.innerHTML = '';
    const items = o.items.filter(d => d.value !== null && isFinite(d.value));
    if (!items.length) { host.innerHTML = '<div class="empty">沒有資料</div>'; return; }
    const W = host.clientWidth || 420, rowH = 24, padL = o.padL || labelPad(items.map(d => d.name)), padR = 64, padT = 6, padB = 24;
    const H = padT + padB + rowH * items.length;
    const svg = el('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}` }, host);
    const [lo, hi] = extent(items.map(d => d.value), 0.15);
    const X = v => padL + (v - lo) / (hi - lo) * (W - padL - padR);
    const g = el('g', { class: 'grid' }, svg);
    for (const t of ticks(lo, hi, 4)) {
      el('line', { x1: X(t), x2: X(t), y1: padT, y2: H - padB }, g);
      el('text', { x: X(t), y: H - 8, 'text-anchor': 'middle' }, svg).textContent = o.fmt(t, true);
    }
    items.forEach((d, i) => {
      const cy = padT + i * rowH + rowH / 2;
      el('line', { x1: padL, x2: W - padR, y1: cy, y2: cy, stroke: 'var(--grid)' }, svg);
      el('text', { x: padL - 8, y: cy + 4, 'text-anchor': 'end', class: 'lbl' }, svg).textContent = d.name;
      el('circle', { cx: X(d.value), cy, r: 5, fill: d.color, stroke: 'var(--surface-1)', 'stroke-width': 2 }, svg);
      el('text', { x: W - padR + 8, y: cy + 4, class: 'lbl', 'font-weight': d.bold ? 700 : 400 }, svg).textContent = o.fmt(d.value);
      const hit = el('rect', { x: 0, y: cy - rowH / 2, width: W, height: rowH, fill: 'transparent' }, svg);
      hit.addEventListener('mousemove', ev => showTip(`<div class="row">${key(d.color, d.name)}<b>${o.fmt(d.value)}</b></div>`, ev));
      hit.addEventListener('mouseleave', hideTip);
    });
  }

  // ------------------------------------------------------------ vertical grouped bars (report figure)
  // o.groups: x categories; o.series: [{name, color, values: [..per group], err: [[lo, hi] | null, ..]}]
  // Bars start at 0 (negative values hang below it). Legend and value labels are drawn inside the SVG so
  // the exported file is self-contained.
  function textW(s, fs) { return [...String(s)].reduce((a, ch) => a + (ch.charCodeAt(0) > 0x2e80 ? fs : fs * 0.58), 0); }
  function vbars(host, o) {
    host.innerHTML = '';
    const series = o.series.filter(s => s.values.some(v => v !== null && isFinite(v)));
    if (!series.length) { host.innerHTML = '<div class="empty">沒有資料</div>'; return; }
    const W = o.width || host.clientWidth || 640, fs = 12, nG = o.groups.length, nS = series.length;
    const fmt = o.fmt || (v => v.toFixed(2)), fmtT = o.tickFmt || (v => +v.toFixed(2));
    // legend rows (wrapped)
    const padL = 58, padR = 14, legItems = [];
    let lx = padL, ly = 0;
    for (const s of series) {
      const w = 18 + textW(s.name, fs) + 18;
      if (lx + w > W - padR && lx > padL) { lx = padL; ly += 20; }
      legItems.push({ s, x: lx, y: ly }); lx += w;
    }
    const legH = o.legend === false ? 0 : ly + 20;
    const padT = legH + 26, padB = o.xTitle ? 52 : 32, H = o.height || Math.max(300, padT + padB + 240);
    const svg = el('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, xmlns: NS }, host);
    const plotW = W - padL - padR, gw = plotW / nG;
    const bw = Math.max(6, Math.min(46, (gw * 0.82 - 2 * (nS - 1)) / nS)), gap = 2;
    const groupW = nS * bw + (nS - 1) * gap;
    // value labels: horizontal when they fit the bar width, otherwise rotated; reserve room for them
    const labW = Math.max(...series.flatMap(s => s.values.filter(v => v !== null && isFinite(v)).map(v => textW(fmt(v), 10.5))));
    const rotated = labW + 2 > bw + gap, labRoom = o.values === false ? 6 : (rotated ? labW + 10 : 18);
    const all = series.flatMap(s => s.values.map((v, i) => [v, ...(s.err?.[i] || [])])).flat().filter(v => v !== null && isFinite(v));
    const top = Math.max(0, ...all), bot = Math.min(0, ...all), plotH = H - padT - padB;
    const fTop = top > 0 ? labRoom / plotH : 0, fBot = bot < 0 ? labRoom / plotH : 0;
    const R = ((top - bot) || 1) / Math.max(0.2, 1 - fTop - fBot);
    const hi = top + fTop * R, lo = bot - fBot * R;
    const tk = ticks(lo, hi, 6);
    const Y = v => padT + (1 - (v - lo) / (hi - lo)) * plotH;
    const g = el('g', { class: 'grid' }, svg);
    for (const t of tk) {
      el('line', { x1: padL, x2: W - padR, y1: Y(t), y2: Y(t) }, g);
      el('text', { x: padL - 6, y: Y(t) + 4, 'text-anchor': 'end' }, svg).textContent = fmtT(t);
    }
    el('line', { x1: padL, x2: W - padR, y1: Y(0), y2: Y(0), stroke: 'var(--text-secondary)', 'stroke-width': 1 }, svg);
    if (o.yLabel) { const cy = padT + (H - padT - padB) / 2; el('text', { x: 14, y: cy, transform: `rotate(-90 14 ${cy})`, 'text-anchor': 'middle', class: 'lbl' }, svg).textContent = o.yLabel; }
    o.groups.forEach((gname, gi) => {
      const gx = padL + gi * gw + (gw - groupW) / 2;
      el('text', { x: padL + gi * gw + gw / 2, y: H - padB + 18, 'text-anchor': 'middle', class: 'lbl' }, svg).textContent = gname;
      const vals = series.map(s => s.values[gi]).filter(v => v !== null && isFinite(v));
      const best = o.best === 'min' ? Math.min(...vals) : o.best === 'max' ? Math.max(...vals) : null;
      series.forEach((s, si) => {
        const v = s.values[gi];
        if (v === null || v === undefined || !isFinite(v)) return;
        const x0 = gx + si * (bw + gap), y0 = Y(0), y1 = Y(v), h = Math.abs(y1 - y0), r = Math.min(4, h, bw / 2);
        const d = v >= 0
          ? `M${x0},${y0}V${y1 + r}Q${x0},${y1} ${x0 + r},${y1}H${x0 + bw - r}Q${x0 + bw},${y1} ${x0 + bw},${y1 + r}V${y0}Z`
          : `M${x0},${y0}V${y1 - r}Q${x0},${y1} ${x0 + r},${y1}H${x0 + bw - r}Q${x0 + bw},${y1} ${x0 + bw},${y1 - r}V${y0}Z`;
        el('path', { d, fill: s.color, opacity: s.faded ? 0.5 : 1 }, svg);
        const e = s.err?.[gi];
        let tipY = y1;
        if (e && isFinite(e[0]) && isFinite(e[1])) {
          const cx = x0 + bw / 2, ya = Y(e[0]), yb = Y(e[1]), cap = Math.min(5, bw / 2 - 1);
          el('line', { x1: cx, x2: cx, y1: ya, y2: yb, stroke: 'var(--text-primary)', 'stroke-width': 1.5 }, svg);
          for (const yy of [ya, yb]) el('line', { x1: cx - cap, x2: cx + cap, y1: yy, y2: yy, stroke: 'var(--text-primary)', 'stroke-width': 1.5 }, svg);
          tipY = v >= 0 ? Math.min(ya, yb) : Math.max(ya, yb);
        }
        if (o.values !== false) {
          const txt = fmt(v), bold = best !== null && Math.abs(v - best) < 1e-9;
          const cx = x0 + bw / 2;
          const above = v >= 0, ty = above ? tipY - 5 : tipY + 5;
          const attrs = { 'font-size': 10.5, class: 'lbl', 'font-weight': bold ? 700 : 400 };
          if (!rotated) el('text', { ...attrs, x: cx, y: above ? ty : ty + 9, 'text-anchor': 'middle' }, svg).textContent = txt;
          else el('text', { ...attrs, x: cx + 3.5, y: ty, transform: `rotate(-90 ${cx + 3.5} ${ty})`, 'text-anchor': above ? 'start' : 'end' }, svg).textContent = txt;
        }
        const hit = el('rect', { x: x0 - gap / 2, y: padT, width: bw + gap, height: H - padT - padB, fill: 'transparent' }, svg);
        hit.addEventListener('mousemove', ev => showTip(`<div class="t">${esc(gname)}</div><div class="row">${key(s.color, s.name)}<b>${fmt(v)}</b></div>` +
          (e ? `<div class="t">95% 區間 ${fmt(e[0])} ～ ${fmt(e[1])}</div>` : '') + (s.tip?.[gi] || ''), ev));
        hit.addEventListener('mouseleave', hideTip);
      });
    });
    if (o.xTitle) el('text', { x: padL + plotW / 2, y: H - 10, 'text-anchor': 'middle' }, svg).textContent = o.xTitle;
    if (o.legend !== false) for (const it of legItems) {
      el('rect', { x: it.x, y: it.y + 4, width: 12, height: 12, rx: 2, fill: it.s.color }, svg);
      el('text', { x: it.x + 18, y: it.y + 14.5, class: 'lbl', 'font-size': fs }, svg).textContent = it.s.name;
    }
    if (o.note) el('text', { x: W - padR, y: padT - 8, 'text-anchor': 'end', 'font-size': 10.5 }, svg).textContent = o.note;
  }


  // ------------------------------------------------------------ shared SVG legend (wrapped rows), returns its height
  function svgLegendLayout(series, W, padL, padR, fs = 12) {
    const items = []; let lx = padL, ly = 0;
    for (const s of series) {
      const w = 18 + textW(s.name, fs) + 18;
      if (lx + w > W - padR && lx > padL) { lx = padL; ly += 20; }
      items.push({ s, x: lx, y: ly }); lx += w;
    }
    return { items, h: ly + 20 };
  }
  function drawLegend(svg, items, kind = 'box') {
    for (const it of items) {
      if (kind === 'line') {
        el('line', { x1: it.x, x2: it.x + 14, y1: it.y + 10, y2: it.y + 10, stroke: it.s.color, 'stroke-width': 2.5, 'stroke-dasharray': it.s.dash ? '5 3' : null }, svg);
        el('circle', { cx: it.x + 7, cy: it.y + 10, r: 4, fill: it.s.color }, svg);
      } else el('rect', { x: it.x, y: it.y + 4, width: 12, height: 12, rx: 2, fill: it.s.color }, svg);
      el('text', { x: it.x + 20, y: it.y + 14.5, class: 'lbl', 'font-size': 12 }, svg).textContent = it.s.name;
    }
  }

  // ------------------------------------------------------------ small multiples: one dot per model, each panel its own y range
  // o.series: [{name, color}]; o.panels: [{title, values: [per series], fmt, tickFmt}]; o.refIndex: series drawn as a dashed line
  function panels(host, o) {
    host.innerHTML = '';
    const W = o.width || host.clientWidth || 640, nP = o.panels.length, nS = o.series.length;
    const leg = svgLegendLayout(o.series, W, 50, 10);
    const padT = leg.h + 34, padB = 22, H = o.height || 300, gapP = 18, axisW = 46;
    const svg = el('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, xmlns: NS }, host);
    const pw = (W - 14 - gapP * (nP - 1)) / nP, plotH = H - padT - padB;
    o.panels.forEach((P, pi) => {
      const x0 = 4 + pi * (pw + gapP) + axisW, x1 = 4 + pi * (pw + gapP) + pw, fmt = P.fmt || (v => v.toFixed(2)), fmtT = P.tickFmt || (v => +v.toFixed(2));
      const vals = P.values.filter(v => v !== null && isFinite(v));
      if (!vals.length) return;
      const step = (x1 - x0) / nS;
      const labW = Math.max(...vals.map(v => textW(fmt(v), 10.5)));
      const rotated = labW + 4 > step, room = (rotated ? labW + 12 : 18) / plotH;
      let lo = Math.min(...vals), hi = Math.max(...vals);
      const span = (hi - lo) || Math.abs(hi) * 0.02 || 1;
      lo -= span * 0.25; hi += span * 0.1;
      hi += (hi - lo) * room / (1 - room);
      const Y = v => padT + (1 - (v - lo) / (hi - lo)) * plotH;
      const g = el('g', { class: 'grid' }, svg);
      for (const t of ticks(lo, hi, 5)) {
        el('line', { x1: x0, x2: x1, y1: Y(t), y2: Y(t) }, g);
        el('text', { x: x0 - 5, y: Y(t) + 4, 'text-anchor': 'end' }, svg).textContent = fmtT(t);
      }
      el('line', { x1: x0, x2: x0, y1: padT, y2: padT + plotH, stroke: 'var(--axis)' }, svg);
      el('line', { x1: x0, x2: x1, y1: padT + plotH, y2: padT + plotH, stroke: 'var(--axis)' }, svg);
      const tfs = Math.max(9, Math.min(12.5, 12.5 * (x1 - x0 + axisW * 0.8) / (textW(P.title, 12.5) + 4)));
      el('text', { x: (x0 - axisW * 0.4 + x1) / 2, y: padT - 12, 'text-anchor': 'middle', class: 'lbl', 'font-weight': 600, 'font-size': tfs.toFixed(1) }, svg).textContent = P.title;
      const best = Math.min(...vals);
      if (o.refIndex !== undefined && o.refIndex >= 0 && isFinite(P.values[o.refIndex])) {
        const ry = Y(P.values[o.refIndex]);
        el('line', { x1: x0, x2: x1, y1: ry, y2: ry, stroke: o.series[o.refIndex].color, 'stroke-width': 1.2, 'stroke-dasharray': '4 3', opacity: 0.9 }, svg);
      }
      o.series.forEach((s, si) => {
        const v = P.values[si];
        if (v === null || v === undefined || !isFinite(v)) return;
        const cx = x0 + step * (si + 0.5), cy = Y(v);
        el('circle', { cx, cy, r: 5.5, fill: s.color, stroke: 'var(--surface-1)', 'stroke-width': 2 }, svg);
        const attrs = { 'font-size': 10.5, class: 'lbl', 'font-weight': Math.abs(v - best) < 1e-9 ? 700 : 400 };
        if (rotated) el('text', { ...attrs, x: cx + 3.5, y: cy - 9, transform: `rotate(-90 ${cx + 3.5} ${cy - 9})` }, svg).textContent = fmt(v);
        else el('text', { ...attrs, x: cx, y: cy - 10, 'text-anchor': 'middle' }, svg).textContent = fmt(v);
        const hit = el('rect', { x: cx - step / 2, y: padT, width: step, height: plotH, fill: 'transparent' }, svg);
        hit.addEventListener('mousemove', ev => showTip(`<div class="t">${esc(P.title)}</div><div class="row">${key(s.color, s.name)}<b>${fmt(v)}</b></div>`, ev));
        hit.addEventListener('mouseleave', hideTip);
      });
    });
    drawLegend(svg, leg.items);
    el('text', { x: W - 10, y: H - 4, 'text-anchor': 'end', 'font-size': 10.5 }, svg).textContent = o.note || '縱軸未從 0 開始';
  }

  // ------------------------------------------------------------ factor (interaction) plot: categorical x, one line per level
  // o.xCats: labels; o.series: [{name, color, points: [[xIndex, y, tipHtml]]}]
  function factor(host, o) {
    host.innerHTML = '';
    const pts = o.series.flatMap(s => s.points.filter(p => isFinite(p[1])));
    if (!pts.length) { host.innerHTML = '<div class="empty">沒有資料</div>'; return; }
    const W = o.width || host.clientWidth || 560, H = o.height || 320, padL = 62, padR = 24;
    const leg = svgLegendLayout(o.series, W, padL, padR);
    const padT = leg.h + 24, padB = o.xLabel ? 50 : 30, plotH = H - padT - padB;
    const svg = el('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, xmlns: NS }, host);
    const fmt = o.fmt || (v => v.toFixed(2)), fmtT = o.tickFmt || (v => +v.toFixed(2));
    let lo = Math.min(...pts.map(p => p[1])), hi = Math.max(...pts.map(p => p[1]));
    const span = (hi - lo) || Math.abs(hi) * 0.02 || 1;
    lo -= span * 0.3; hi += span * 0.3;
    const nX = o.xCats.length, inset = Math.min(70, (W - padL - padR) / (nX * 2));
    const X = i => nX === 1 ? (padL + W - padR) / 2 : padL + inset + i * (W - padL - padR - 2 * inset) / (nX - 1);
    const Y = v => padT + (1 - (v - lo) / (hi - lo)) * plotH;
    const g = el('g', { class: 'grid' }, svg);
    for (const t of ticks(lo, hi, 6)) {
      el('line', { x1: padL, x2: W - padR, y1: Y(t), y2: Y(t) }, g);
      el('text', { x: padL - 6, y: Y(t) + 4, 'text-anchor': 'end' }, svg).textContent = fmtT(t);
    }
    el('line', { x1: padL, x2: W - padR, y1: padT + plotH, y2: padT + plotH, stroke: 'var(--axis)' }, svg);
    o.xCats.forEach((c, i) => el('text', { x: X(i), y: padT + plotH + 18, 'text-anchor': 'middle', class: 'lbl' }, svg).textContent = c);
    if (o.xLabel) el('text', { x: (padL + W - padR) / 2, y: H - 8, 'text-anchor': 'middle' }, svg).textContent = o.xLabel;
    if (o.yLabel) { const cy = padT + plotH / 2; el('text', { x: 14, y: cy, transform: `rotate(-90 14 ${cy})`, 'text-anchor': 'middle', class: 'lbl' }, svg).textContent = o.yLabel; }
    // label placement: at each x the highest point labels above, the others below
    const byX = {};
    for (const s of o.series) for (const p of s.points) if (isFinite(p[1])) (byX[p[0]] = byX[p[0]] || []).push(p[1]);
    for (const s of o.series) {
      const ps = s.points.filter(p => isFinite(p[1])).sort((a, b) => a[0] - b[0]);
      if (ps.length > 1) el('path', { d: ps.map((p, i) => `${i ? 'L' : 'M'}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join(''), fill: 'none', stroke: s.color, 'stroke-width': 2.5, 'stroke-dasharray': s.dash ? '6 4' : null, 'stroke-linejoin': 'round' }, svg);
      for (const p of ps) {
        el('circle', { cx: X(p[0]), cy: Y(p[1]), r: 5.5, fill: s.color, stroke: 'var(--surface-1)', 'stroke-width': 2 }, svg);
        const top = p[1] >= Math.max(...byX[p[0]]) - 1e-12;
        el('text', { x: X(p[0]) + 8, y: Y(p[1]) + (top ? -9 : 17), class: 'lbl', 'font-size': 11 }, svg).textContent = fmt(p[1]);
        const hit = el('circle', { cx: X(p[0]), cy: Y(p[1]), r: 14, fill: 'transparent' }, svg);
        hit.addEventListener('mousemove', ev => showTip(`<div class="t">${esc(o.xCats[p[0]])}</div><div class="row">${key(s.color, s.name)}<b>${fmt(p[1])}</b></div>${p[2] || ''}`, ev));
        hit.addEventListener('mouseleave', hideTip);
      }
    }
    drawLegend(svg, leg.items, 'line');
    el('text', { x: W - padR, y: H - 8, 'text-anchor': 'end', 'font-size': 10.5 }, svg).textContent = o.note || '縱軸未從 0 開始';
  }

  // ------------------------------------------------------------ export: inline computed styles, light theme
  const STYLE_PROPS = ['fill', 'stroke', 'stroke-width', 'stroke-dasharray', 'stroke-linecap', 'stroke-linejoin', 'opacity', 'font-size', 'font-weight', 'font-family'];
  function standalone(svg) {
    const clone = svg.cloneNode(true);
    const src = [svg, ...svg.querySelectorAll('*')], dst = [clone, ...clone.querySelectorAll('*')];
    src.forEach((n, i) => {
      const cs = getComputedStyle(n), d = dst[i];
      for (const p of STYLE_PROPS) { const v = cs.getPropertyValue(p); if (v) d.setAttribute(p, v); }
      if ((n.tagName === 'rect' || n.tagName === 'circle') && /rgba\(0, 0, 0, 0\)|transparent/.test(cs.getPropertyValue('fill'))) d.dataset.drop = '1';
    });
    [...clone.querySelectorAll('[data-drop]')].forEach(r => r.remove());
    clone.setAttribute('xmlns', NS);
    const bg = document.createElementNS(NS, 'rect');
    bg.setAttribute('width', '100%'); bg.setAttribute('height', '100%'); bg.setAttribute('fill', '#ffffff');
    clone.insertBefore(bg, clone.firstChild);
    return clone;
  }
  function download(name, blob) {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob); a.download = name;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  }
  // draw(host) re-renders the chart into an off-screen light-theme host of a fixed width
  function exportChart(draw, name, kind, width = 760) {
    const off = document.createElement('div');
    off.className = 'export-light';
    off.style.cssText = `position:absolute;left:-10000px;top:0;width:${width}px`;
    document.body.appendChild(off);
    try {
      draw(off);
      const svg = off.querySelector('svg');
      if (!svg) return;
      const out = standalone(svg);
      const xml = '<?xml version="1.0" encoding="UTF-8"?>\n' + new XMLSerializer().serializeToString(out);
      if (kind === 'svg') { download(name + '.svg', new Blob([xml], { type: 'image/svg+xml' })); return; }
      const w = +svg.getAttribute('width'), h = +svg.getAttribute('height'), k = 3;
      const img = new Image();
      img.onload = () => {
        const c = document.createElement('canvas'); c.width = w * k; c.height = h * k;
        const ctx = c.getContext('2d'); ctx.scale(k, k); ctx.drawImage(img, 0, 0, w, h);
        c.toBlob(b => download(name + '.png', b), 'image/png');
      };
      img.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(xml);
    } finally { off.remove(); }
  }

  return { bars, dots, lines, forest, vbars, panels, factor, exportChart, esc, ticks };
})();
