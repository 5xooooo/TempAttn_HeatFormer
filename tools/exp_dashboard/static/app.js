// TempAttn_HeatFormer experiment dashboard: state, data fetching and the six tabs.
const S = {
  data: null, sel: [], slot: {}, ref: null, test: '0', tab: 'overview',
  opt: { facFix: false, facX: null, facLine: null, facMetric: 'all/mpjpe', focus: null, minFrames: 50, onlyDiff: true, curveMetric: 'mpjpe', curveX: 'step', hideStep0: true, tlMetric: 'mpjpe', tlSort: 'gain', file: null, decMetric: 'mpjpe' },
  cache: {},
};
const MAXSEL = 8;
const PRESETS = [
  { name: 'A 組：attention × 平滑項', sel: ['control_v3', 'temporal_v3', 'control_smooth_v3', 'smooth_v3'], ref: 'control_v3' },
  { name: '視窗：T 與幀間隔', sel: ['smooth_v3', 'smooth_T4_v3', 'smooth_gap2_v3', 'smooth_T4_gap2_v3', 'smooth_T16_v3', 'smooth_v3_s1'], ref: 'smooth_v3' },
  { name: '視窗：attention 開／關', sel: ['smooth_T4_v3', 'control_smooth_T4_v3', 'smooth_gap2_v3', 'control_smooth_gap2_v3', 'smooth_T4_gap2_v3', 'control_smooth_T4_gap2_v3'], ref: 'control_smooth_T4_v3' },
  { name: '交換測試：權重 × 推論間隔', sel: ['smooth_v3', 'smooth_v3@gap0.2', 'smooth_gap2_v3@gap0.1', 'smooth_gap2_v3'], ref: 'smooth_v3' },
  { name: '第三輪：更新次數／平滑權重／T2／0.4 s', sel: ['smooth_v3', 'smooth_T4_v3', 'smooth_T4_10k_v3', 'smooth_gap2_v3', 'smooth_gap2_sm5_v3', 'smooth_T4_gap2_v3', 'smooth_T4_gap4_v3', 'temporal_T2_gap2_40k_v3'], ref: 'smooth_v3' },
  { name: '換 seed（雜訊）', sel: ['smooth_v3', 'smooth_v3_s1'], ref: 'smooth_v3' },
  { name: '後處理 vs 訓練', sel: ['baseline_v3', 'baseline_v3+gauss0.5', 'baseline_v3+gauss1', 'smooth_v3'], ref: 'baseline_v3' },
  { name: 'B 組（附錄）', sel: ['baseline_v3', 'initb_smooth_v3', 'initb_temporal_smooth_v3', 'initb_temporal_lr10_v3', 'initb_smooth20_v3'], ref: 'initb_smooth_v3' },
];
const MLAB = { mpjpe: 'MPJPE', pa_mpjpe: 'PA-MPJPE', accel: 'Accel', accel_err: 'Accel Error' };
const $ = id => document.getElementById(id);
const esc = C.esc;

// ------------------------------------------------------------------ formatting
const mm = (v, d = 2) => v === null || v === undefined || !isFinite(v) ? '—' : v.toFixed(d);
const sgn = (v, d = 2) => v === null || v === undefined || !isFinite(v) ? '—' : (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v).toFixed(d);
const int = v => v === null || v === undefined || !isFinite(v) ? '—' : Math.round(v).toLocaleString('en-US');
const sgnInt = v => v === null || v === undefined || !isFinite(v) ? '—' : (v > 0 ? '+' : v < 0 ? '−' : '') + Math.round(Math.abs(v)).toLocaleString('en-US');
const fmtMetric = (m, v, signed) => (m === 'accel' || m === 'accel_err') ? (signed ? sgnInt(v) : int(v)) : (signed ? sgn(v) : mm(v));
const color = n => `var(--s${(S.slot[n] ?? 0) + 1})`;
const swatch = n => `<span class="swatch" style="background:${color(n)};border-color:${color(n)}"></span>`;
const lab = n => n;   // charts and tables show the run name; the summary (簡述) is a row of the settings table
const brief = n => (S.data && S.data.experiments.find(e => e.name === n)?.label) || '';
const mname = n => `<span class="mname">${swatch(n)}${esc(n)}</span>`;
const exp = n => S.data.experiments.find(e => e.name === n);
const hasTest = n => (exp(n)?.tests || []).includes(S.test);


// ------------------------------------------------------------------ report figures (card + PNG/SVG download)
const FIGS = {};
const figCard = (id, title, hint = '') => `<div class="card"><div class="fig-head"><h3>${title}</h3><span class="dl"><button data-fig="${id}" data-kind="png">下載 PNG</button><button data-fig="${id}" data-kind="svg">下載 SVG</button></span></div>${hint ? `<p class="hint">${hint}</p>` : ''}<div id="${id}"></div></div>`;
function drawFig(id, fname, draw) { FIGS[id] = { fname, draw }; draw($(id)); }
document.addEventListener('click', ev => {
  if (ev.target.id === 'toStudies') { S.tab = 'studies'; saveHash(); render(); return; }
  const b = ev.target.closest('button[data-fig]');
  if (!b || !FIGS[b.dataset.fig]) return;
  const f = FIGS[b.dataset.fig];
  C.exportChart(f.draw, f.fname, b.dataset.kind);
});


// ------------------------------------------------------------------ factor plot: pick two settings that vary among the tested models
const FAC_KEYS = ['smooth loss', 'attention', '每步幀數', '幀間隔 (s)', '訓練幀間隔 (s)', 'view dropout', '鏡頭數', 'attention lr 倍數', 'seed', '起點'];
const FAC_FILE = { 'smooth loss': 'smooth', attention: 'attn', '每步幀數': 'T', '幀間隔 (s)': 'gap', '訓練幀間隔 (s)': 'traingap', 'view dropout': 'vdrop', '鏡頭數': 'cams', 'attention lr 倍數': 'attnlr', seed: 'seed', '起點': 'init' };
const FAC_METRICS = [['all/mpjpe', 'MPJPE 全部幀'], ['hard/mpjpe', 'MPJPE 困難幀'], ['all/pa_mpjpe', 'PA-MPJPE'], ['all/accel_err', 'Accel Error']];
// 訓練幀間隔: set only on swap-test entries (weights inferred at another gap); for ordinary runs it equals 幀間隔
const setting = (n, k) => exp(n)?.settings?.[k] ?? (k === '訓練幀間隔 (s)' ? setting(n, '幀間隔 (s)') : null);
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const dispVal = v => v === true ? '開' : v === false ? '關' : v === null ? '—' : String(v);
const sortVals = vals => vals.sort((a, b) => (typeof a === 'number' && typeof b === 'number') ? a - b : (a === false ? -1 : b === false ? 1 : String(a).localeCompare(String(b))));
function factorSetup(T) {
  if (T.length < 2) return null;
  const distinct = k => sortVals([...new Map(T.map(n => [JSON.stringify(setting(n, k)), setting(n, k)])).values()]);
  const keys = FAC_KEYS.filter(k => distinct(k).length > 1);
  if (!keys.length) return null;
  const sig = keys.join('|');          // the set of differing settings changed (new selection): pick the axes afresh
  if (S.opt.facSig !== sig) { S.opt.facSig = sig; S.opt.facX = null; }
  if (!keys.includes(S.opt.facX)) {
    // default: x = the key with the most levels, line = the next one (preference order breaks ties); a key that
    // splits the models exactly like an already chosen one (e.g. smooth loss tied to the frame gap) is skipped
    const part = k => JSON.stringify(T.map(n => T.findIndex(m => same(setting(m, k), setting(n, k)))));
    const pref = ['每步幀數', '幀間隔 (s)', '訓練幀間隔 (s)', 'smooth loss', 'attention', 'view dropout', '鏡頭數', 'seed', 'attention lr 倍數', '起點'];
    const order = [...keys].sort((a, b) => (distinct(b).length - distinct(a).length) || (pref.indexOf(a) - pref.indexOf(b)));
    S.opt.facX = order[0];
    S.opt.facLine = order.find(k => k !== S.opt.facX && part(k) !== part(S.opt.facX)) || '';
  }
  if (S.opt.facLine && (!keys.includes(S.opt.facLine) || S.opt.facLine === S.opt.facX)) S.opt.facLine = keys.find(k => k !== S.opt.facX) || '';
  const x = S.opt.facX, line = S.opt.facLine || '';
  const others = keys.filter(k => k !== x && k !== line);
  // optionally keep only the models whose other settings equal the reference model's (an empty setting, e.g. attention lr
  // without attention, matches anything)
  const base = T.includes(S.ref) ? S.ref : T[0];
  const models = S.opt.facFix ? T.filter(n => others.every(k => setting(n, k) === null || setting(base, k) === null || same(setting(n, k), setting(base, k)))) : T;
  const dist2 = k => sortVals([...new Map(models.map(n => [JSON.stringify(setting(n, k)), setting(n, k)])).values()]);
  return { keys, x, line, base, models, dropped: T.filter(n => !models.includes(n)), xVals: dist2(x), lineVals: line ? dist2(line) : [null], others };
}

// ------------------------------------------------------------------ data
async function api(path) {
  if (S.cache[path]) return S.cache[path];
  const r = await fetch(path);
  const j = await r.json();
  if (j && j.error) throw new Error(j.error);
  S.cache[path] = j;
  return j;
}
const tested = () => S.sel.filter(hasTest);
const summaryOf = () => tested().length ? api(`/api/summary?test=${S.test}&models=${encodeURIComponent(tested().join(','))}`) : Promise.resolve(null);
const compareOf = () => (S.ref && hasTest(S.ref) && tested().length > 1)
  ? api(`/api/compare?test=${S.test}&ref=${encodeURIComponent(S.ref)}&models=${encodeURIComponent(tested().join(','))}`) : Promise.resolve(null);

async function load() {
  S.cache = {};
  S.data = await api('/api/experiments');
  S.cache = {};
  const t = $('test');
  t.innerHTML = S.data.tests.map(x => `<option value="${x.id}">${esc(x.name)}（${x.frames.toLocaleString()} 幀，${x.models.length} 個模型）</option>`).join('');
  if (!S.data.tests.find(x => x.id === S.test) && S.data.tests.length) S.test = S.data.tests[0].id;
  t.value = S.test;
  S.sel = S.sel.filter(n => exp(n));
  renderSide();
  render();
}

// ------------------------------------------------------------------ selection
function assignSlots() {
  const used = new Set(S.sel.map(n => S.slot[n]).filter(v => v !== undefined));
  for (const n of Object.keys(S.slot)) if (!S.sel.includes(n)) delete S.slot[n];
  for (const n of S.sel) {
    if (S.slot[n] === undefined) {
      let k = 0; while (used.has(k)) k++;
      S.slot[n] = k; used.add(k);
    }
  }
}
function toggle(n) {
  if (S.sel.includes(n)) S.sel = S.sel.filter(x => x !== n);
  else if (S.sel.length < MAXSEL) S.sel.push(n);
  else { flash(`最多選 ${MAXSEL} 個（顏色只有 8 個能分得清楚）`); return; }
  changed();
}
function setSel(list, ref) {
  S.sel = list.filter(n => exp(n)).slice(0, MAXSEL);
  if (!S.sel.every(hasTest)) {   // preset needs a test set holding all its models: switch to the first such set
    const t = S.data.tests.find(x => S.sel.every(n => x.models.includes(n)));
    if (t) { S.test = t.id; $('test').value = t.id; }
  }
  S.slot = {};
  if (ref) S.ref = ref;
  changed();
}
function changed() {
  assignSlots();
  if (!S.sel.includes(S.ref)) S.ref = S.sel.find(hasTest) || S.sel[0] || null;
  saveHash();
  renderSide();
  render();
}
function flash(t) { $('msg').innerHTML = `<div class="note">${esc(t)}</div>`; setTimeout(() => { $('msg').innerHTML = ''; }, 3500); }

function stateBadge(e) {
  if (e.tests.includes(S.test)) return '';
  if (e.tests.length) return '<span class="badge">其他測試集</span>';
  if (e.state === 'running') return `<span class="badge run">訓練中 ${Math.round(100 * e.step / (e.max_steps || 1))}%</span>`;
  if (e.state === 'error') return '<span class="badge err">錯誤</span>';
  if (e.state === 'done') return '<span class="badge wait">待測試</span>';
  if (e.state === 'missing') return '<span class="badge">排隊</span>';
  return '';
}
function renderSide() {
  const cur = currentStudy();
  $('presets').innerHTML = studies().map((p, i) => `<button data-p="${i}" class="${p === cur ? 'on' : ''}" title="${esc((p.question ? p.question + '\n\n' : '') + p.sel.map(lab).join('\n'))}">${esc(p.name)}</button>`).join('');
  $('presets').querySelectorAll('button').forEach(b => b.onclick = () => openStudy(studies()[+b.dataset.p]));
  const groups = S.data.groups.filter(g => S.data.experiments.some(e => e.group === g));
  $('list').innerHTML = groups.map(g => `<div class="grp"><div class="grp-name">${esc(g)}</div>` +
    S.data.experiments.filter(e => e.group === g).map(e => {
      const on = S.sel.includes(e.name);
      return `<div class="exp${on ? ' sel' : ''}" data-n="${esc(e.name)}" title="${esc((e.label || '') + (e.note ? '\n' + e.note : ''))}">
        <span class="swatch" style="${on ? `background:${color(e.name)};border-color:${color(e.name)}` : ''}"></span>
        <span class="nm">${esc(e.name)}</span>${stateBadge(e)}</div>`;
    }).join('') + '</div>').join('');
  $('list').querySelectorAll('.exp').forEach(d => d.onclick = () => toggle(d.dataset.n));
  const r = $('ref');
  r.innerHTML = S.sel.length ? S.sel.map(n => `<option value="${esc(n)}"${hasTest(n) ? '' : ' disabled'}>${esc(lab(n))}${hasTest(n) ? '' : '（沒有測試結果）'}</option>`).join('') : '<option>（先選實驗）</option>';
  if (S.ref) r.value = S.ref;
}

// ------------------------------------------------------------------ url state
function saveHash() {
  const p = new URLSearchParams({ sel: S.sel.join(','), ref: S.ref || '', tab: S.tab, test: S.test });
  history.replaceState(null, '', '#' + p.toString());
}
function readHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  if (p.get('sel')) S.sel = p.get('sel').split(',').filter(Boolean);
  if (p.get('ref')) S.ref = p.get('ref');
  if (p.get('tab')) S.tab = p.get('tab');
  if (p.get('test')) S.test = p.get('test');
  assignSlots();
}

// ------------------------------------------------------------------ helpers
function seg(id, options, value) {
  return `<span class="seg" data-seg="${id}">${options.map(([v, l]) => `<button data-v="${v}" class="${v === value ? 'on' : ''}">${l}</button>`).join('')}</span>`;
}
function bindSeg(root, fn) {
  root.querySelectorAll('.seg').forEach(s => s.querySelectorAll('button').forEach(b => b.onclick = () => fn(s.dataset.seg, b.dataset.v)));
}
function legend(names, extra = {}) {
  return `<div class="legend">${names.map(n => `<span><i class="${extra[n]?.dash ? 'dash' : ''}" style="background:${color(n)};border-color:${color(n)}"></i>${esc(lab(n))}${extra[n]?.label ? ` <em>${esc(extra[n].label)}</em>` : ''}</span>`).join('')}</div>`;
}
function noTestNote() {
  const miss = S.sel.filter(n => !hasTest(n));
  if (!miss.length) return '';
  return `<div class="note">這些實驗在目前的測試集還沒有結果：${miss.map(n => `<b>${esc(lab(n))}</b>（${stateText(exp(n))}）`).join('、')}。訓練曲線與設定仍可比較。</div>`;
}
function stateText(e) {
  if (e.tests.includes(S.test)) return '完成（有測試結果）';
  if (e.tests.length) return '在另一個測試集';
  return { running: `訓練中 ${int(e.step)}/${int(e.max_steps)} 步`, done: '訓練完，待推論／評估', error: '錯誤', missing: '排隊', post: '沒有結果' }[e.state] || e.state;
}
function verdict(r) {
  if (!r) return '<span class="verdict na">—</span>';
  if (r.hi < 0) return '<span class="verdict good">較好</span>';
  if (r.lo > 0) return '<span class="verdict bad">較差</span>';
  return '<span class="verdict na">分不出</span>';
}

// ------------------------------------------------------------------ render
async function render() {
  document.querySelectorAll('#tabs button').forEach(b => b.classList.toggle('on', b.dataset.tab === S.tab));
  const v = $('view');
  if (!S.sel.length && !['frames', 'studies'].includes(S.tab)) {
    v.innerHTML = `<div class="card"><h2>從左邊選實驗開始</h2><p class="hint">勾選 2–8 個實驗互相比較，或按上面的快速組合。「對照」是成對比較的基準（差值 = 本列 − 對照，負值代表比對照好）。</p>
      <p class="hint">資料直接讀 run 目錄的 config.yaml／log.csv 和 eval 的 per_frame.npz；訓練中的實驗按「重新讀取」就會更新。</p></div>`;
    return;
  }
  v.innerHTML = '<div class="empty">計算中…</div>';
  try {
    const TABS = { overview, studies: studiesTab, pairs, curves, breakdown, timeline, valtest, frames };
    if (!TABS[S.tab]) S.tab = 'overview';      // unknown tab in an old link
    await TABS[S.tab](v);
  } catch (e) {
    v.innerHTML = `<div class="note">錯誤：${esc(e.message)}</div>`;
  }
}

// ---------------------------------------------------------------- study groups (experiments.json "studies")
// Each group: name, question, sel (models), ref, pairs [[a, b], ...] (a − b), conclusion (lines; "- " = bullet, **bold**),
// status (結論 / 部分 / 待結果) and optionally test (part of a test-set name to prefer).
const studies = () => (S.data?.studies?.length ? S.data.studies : PRESETS);
const currentStudy = () => studies().find(s => s.sel.length === S.sel.length && s.sel.every(n => S.sel.includes(n)));
const STATUS_CLS = { '結論': 'good', '部分': 'wait', '待結果': 'run' };
const statusBadge = st => st.status ? `<span class="badge ${STATUS_CLS[st.status] || ''}">${esc(st.status)}</span>` : '';
function md(t) {
  const inl = x => esc(x).replace(/\*\*(.+?)\*\*/g, '<b>$1</b>');
  const out = []; let ul = false;
  for (const line of (t || '').split('\n')) {
    if (line.startsWith('- ')) { if (!ul) { out.push('<ul>'); ul = true; } out.push(`<li>${inl(line.slice(2))}</li>`); continue; }
    if (ul) { out.push('</ul>'); ul = false; }
    if (line.trim()) out.push(`<p>${inl(line)}</p>`);
  }
  if (ul) out.push('</ul>');
  return out.join('');
}
// test set for a group of models: the preferred one (name contains hint) if it holds them all, else the first that does
function testFor(models, hint) {
  const ok = S.data.tests.filter(x => models.every(n => x.models.includes(n)));
  return (hint && ok.find(x => x.name.includes(hint))) || ok[0] || null;
}
function openStudy(st) {
  const t = testFor(st.sel, st.test);
  if (t) { S.test = t.id; $('test').value = t.id; }
  if (S.tab === 'studies') S.tab = 'overview';
  setSel(st.sel, st.ref);
}
async function studyPairs(st) {
  // one compare call per (test set, reference); returns rows in the order of st.pairs
  const pairs = st.pairs || st.sel.filter(n => n !== st.ref).map(n => [n, st.ref]);
  const jobs = {};
  const rows = pairs.map(([a, b]) => {
    const t = testFor([a, b], st.test);
    const row = { a, b, t };
    if (t) { const k = `${t.id}|${b}`; (jobs[k] = jobs[k] || { t, b, ms: [] }).ms.push(a); }
    return row;
  });
  const res = {};
  await Promise.all(Object.entries(jobs).map(async ([k, j]) => {
    res[k] = await api(`/api/compare?test=${j.t.id}&ref=${encodeURIComponent(j.b)}&models=${encodeURIComponent([j.b, ...j.ms].join(','))}`);
  }));
  rows.forEach(r => { r.c = r.t ? res[`${r.t.id}|${r.b}`]?.[r.a] : null; });
  return rows;
}
const ci = r => r ? `${sgn(r.files)} <span class="ci">[${sgn(r.lo)}, ${sgn(r.hi)}]</span>` : '—';
const why = n => { const e = exp(n); return !e ? '不存在' : e.tests.length ? '不在同一個測試集' : stateText(e); };
async function studiesTab(v) {
  const list = studies();
  const all = await Promise.all(list.map(studyPairs));
  const tests = new Set(all.flat().filter(r => r.t).map(r => r.t.name));
  let html = `<div class="card"><h2>實驗分組</h2><p class="hint">每組回答一個問題：選好的實驗、成對比較（本列 − 對照；負值 = 比較好；區間是對測試檔案 bootstrap 的 95% 區間），以及目前的結論。按「在總覽打開」會選好這組實驗。
    數字即時從 eval 結果計算；結論文字寫在 tools/exp_dashboard/experiments.json 的 <code>studies</code>，有新結果時要手動更新。換 seed 的雜訊約 0.2 mm。</p>
    <p class="hint">用到的測試集：${[...tests].map(esc).join('、') || '—'}</p></div>`;
  list.forEach((st, i) => {
    const rows = all[i];
    html += `<div class="card study"><div class="fig-head"><h3>${esc(st.name)} ${statusBadge(st)}</h3><button class="lnk" data-open="${i}">在總覽打開 →</button></div>
      ${st.question ? `<p class="q">${esc(st.question)}</p>` : ''}
      <div class="study-body"><div class="concl">${md(st.conclusion) || '<p class="hint">（還沒寫結論）</p>'}</div>
      <div class="tbl-wrap"><table class="tbl"><tr><th class="txt">比較（A − B）</th><th>MPJPE 全部幀</th><th>MPJPE 困難幀</th><th>Accel Error</th><th>A 較好的檔案</th><th>判定</th></tr>
      ${rows.map(r => {
        const name = `<td class="txt" title="${esc(brief(r.a) + '\n− ' + brief(r.b))}"><b>${esc(r.a)}</b> − ${esc(r.b)}</td>`;
        if (!r.c) return `<tr>${name}<td colspan="5" class="txt hint">待結果：${[r.a, r.b].filter(n => !testFor([n])).map(n => `${esc(n)}（${esc(why(n))}）`).join('、') || '兩者不在同一個測試集'}</td></tr>`;
        const m = r.c['all/mpjpe'];
        return `<tr>${name}<td>${ci(m)}</td><td>${ci(r.c['hard/mpjpe'])}</td><td>${r.c['all/accel_err'] ? sgnInt(r.c['all/accel_err'].files) : '—'}</td><td>${Math.round(m.better * 100)}%</td><td>${verdict(m)}</td></tr>`;
      }).join('')}</table></div></div>
      <p class="hint">實驗：${st.sel.map(n => `<span title="${esc(brief(n))}">${esc(n)}${n === st.ref ? '（對照）' : ''}</span>`).join('、')}${rows.find(r => r.t) ? `　｜　測試集：${esc(rows.find(r => r.t).t.name)}` : ''}</p></div>`;
  });
  v.innerHTML = html;
  v.querySelectorAll('button[data-open]').forEach(b => b.onclick = () => openStudy(list[+b.dataset.open]));
}

// ---------------------------------------------------------------- tab: overview
async function overview(v) {
  const sm = await summaryOf();
  const exps = S.sel.map(exp);
  const keys = [...new Set(exps.flatMap(e => Object.keys(e.settings || {})))];
  const show = val => val === null || val === undefined ? '—' : val === true ? '✓' : val === false ? '✗' : typeof val === 'number' && val >= 1000 ? val.toLocaleString() : String(val);
  const rows = [{ k: '簡述', vals: exps.map(e => e.label || '—'), diff: false }].concat(keys.map(k => {
    const vals = exps.map(e => show(e.settings?.[k]));
    return { k, vals, diff: new Set(vals).size > 1 };
  })).concat([{ k: '狀態', vals: exps.map(stateText), diff: false }, { k: '驗證組', vals: exps.map(e => e.val_group || '—'), diff: new Set(exps.map(e => e.val_group)).size > 1 }]);
  const cfgKeys = [...new Set(exps.flatMap(e => Object.keys(e.config || {})))].filter(k => !/LOGDIR|OUTPUT|ROOT|DIR$|PATH|^GPUS|WORKERS|PRINT_FREQ/.test(k)).sort();
  const cfgDiff = cfgKeys.filter(k => new Set(exps.filter(e => Object.keys(e.config || {}).length).map(e => JSON.stringify(e.config[k] ?? null))).size > 1);

  let html = noTestNote();
  const st = currentStudy();
  if (st && st.conclusion) html += `<div class="card study-banner"><div class="fig-head"><h3>分組：${esc(st.name)} ${statusBadge(st)}</h3><button class="lnk" id="toStudies">看全部分組 →</button></div>
    ${st.question ? `<p class="q">${esc(st.question)}</p>` : ''}<div class="concl">${md(st.conclusion)}</div></div>`;
  html += `<div class="card"><h2>設定差異</h2><div class="toolbar"><label><input type="checkbox" id="onlyDiff" ${S.opt.onlyDiff ? 'checked' : ''}> 只顯示不同的設定</label><span>藍底 = 這幾個實驗之間不一樣的設定</span></div>
    <div class="tbl-wrap"><table class="kv"><tr><th>設定</th>${S.sel.map(n => `<th>${mname(n)}</th>`).join('')}</tr>
    ${rows.filter(r => !S.opt.onlyDiff || r.diff || ['簡述', '狀態', '起點', '看過的幀數'].includes(r.k)).map(r => `<tr class="${r.diff ? 'diff' : ''}"><td>${esc(r.k)}</td>${r.vals.map(x => `<td class="txt">${esc(x)}</td>`).join('')}</tr>`).join('')}
    </table></div>
    <details style="margin-top:8px"><summary class="hint">完整 config 裡不同的鍵（${cfgDiff.length} 個）</summary><div class="tbl-wrap"><table class="kv"><tr><th>鍵</th>${S.sel.map(n => `<th>${esc(lab(n))}</th>`).join('')}</tr>
    ${cfgDiff.map(k => `<tr><td>${esc(k)}</td>${exps.map(e => `<td class="txt">${esc(Object.keys(e.config || {}).length ? JSON.stringify(e.config[k] ?? null) : '—')}</td>`).join('')}</tr>`).join('')}</table></div></details>
    ${exps.some(e => e.note) ? `<p class="hint">${exps.filter(e => e.note).map(e => `<b>${esc(e.name)}</b>：${esc(e.note)}`).join('　')}</p>` : ''}</div>`;

  if (sm) {
    const T = tested();
    const refA = sm.ref_accel.all;
    const cols = [['all', 'mpjpe'], ['all', 'pa_mpjpe'], ['all', 'accel'], ['all', 'accel_dist'], ['all', 'accel_err'], ['hard', 'mpjpe'], ['hard', 'pa_mpjpe'], ['hard', 'accel_err']];
    const val = (n, [s, m]) => m === 'accel_dist' ? Math.abs(sm.models[n][s].accel - refA) : sm.models[n][s][m];
    const best = cols.map(c => c[1] === 'accel' ? null : Math.min(...T.map(n => val(n, c))));
    const refOK = S.ref && sm.models[S.ref];
    html += `<div class="card"><h2>測試結果</h2><p class="hint">下面的圖可以按右上角下載 PNG（3 倍解析度）或 SVG，匯出的圖一律是白底淺色配色，可以直接放報告；絕對數值建議在報告裡用這張表呈現。測試集 ${sm.frames.all.toLocaleString()} 幀（困難幀 = 參考答案動作最快的 10%，${sm.frames.hard.toLocaleString()} 幀）。MPJPE 單位 mm，Accel 單位 mm/s²；粗體 = 這幾個裡最好；參考答案自己的 Accel 是 ${int(refA)}（越接近越好）。</p>
      <div class="tbl-wrap"><table><tr><th rowspan="2">模型</th><th colspan="5" style="text-align:center">全部幀</th><th colspan="3" style="text-align:center">困難幀</th>${refOK ? '<th rowspan="2">Δ MPJPE<br>vs 對照</th>' : ''}</tr>
      <tr><th>MPJPE</th><th>PA-MPJPE</th><th>Accel</th><th>|Accel − 參考|</th><th>Accel Error</th><th>MPJPE</th><th>PA-MPJPE</th><th>Accel Error</th></tr>
      ${T.map(n => `<tr><td>${mname(n)}${n === S.ref ? ' <span class="badge">對照</span>' : ''}</td>${cols.map((c, i) => { const x = val(n, c); return `<td class="${best[i] !== null && Math.abs(x - best[i]) < 1e-9 ? 'best' : ''}">${fmtMetric(c[1] === 'accel_dist' ? 'accel' : c[1], x)}</td>`; }).join('')}
        ${refOK ? (() => { const d = sm.models[n].all.mpjpe - sm.models[S.ref].all.mpjpe; return `<td class="${n === S.ref ? '' : d < 0 ? 'good' : d > 0 ? 'bad' : ''}">${n === S.ref ? '—' : sgn(d)}</td>`; })() : ''}</tr>`).join('')}
      </table></div></div>
`;
    const cmp = await compareOf();
    const others = T.filter(n => n !== S.ref);
    const fac = factorSetup(T);
    html += (cmp && others.length ? figCard('fig_delta', `和對照 ${esc(S.ref)} 的差（本列 − 對照；誤差線 = 95% 區間）`, `報告主圖建議用這張。低於 0 = 比對照好；區間是對 ${cmp[others[0]]['all/mpjpe'].n_files} 個測試檔案 bootstrap 的 95% 區間（同「成對比較」分頁），誤差線沒碰到 0 才算明確的差異。對照建議選最陽春的 control_v3。`)
        : `<div class="card"><h3>和對照的差</h3><p class="hint">在上面選一個有測試結果的「對照」，這裡會畫出每個實驗相對它的差和 95% 區間（報告主圖建議用這張）。</p></div>`)
      + (fac ? figCard('fig_factor', '因子圖：設定改變時誤差怎麼變',
        `<span class="toolbar" style="display:inline-flex;margin:0">橫軸 <select id="facX">${fac.keys.map(k => `<option ${k === fac.x ? 'selected' : ''}>${esc(k)}</option>`).join('')}</select>
          分線 <select id="facLine"><option value="">（不分線）</option>${fac.keys.filter(k => k !== fac.x).map(k => `<option ${k === fac.line ? 'selected' : ''}>${esc(k)}</option>`).join('')}</select>
          ${seg('fm', FAC_METRICS.map(([k, l]) => [k, l]), S.opt.facMetric)}
          ${fac.others.length ? ` <label><input type="checkbox" id="facFix" ${S.opt.facFix ? 'checked' : ''}> 其他設定固定成和 ${esc(fac.base)} 一樣</label>` : ''}</span>
          <br>每個點是一個實驗（同一格有多個實驗時取平均，滑鼠移上去看是哪些）。線大致平行 = 兩個設定的效果各自疊加。${fac.others.length ? (S.opt.facFix
            ? `已排除其他設定（${fac.others.map(esc).join('、')}）和 ${esc(fac.base)} 不同的實驗：${fac.dropped.map(esc).join('、') || '無'}。`
            : `<b>注意：這些實驗還有其他設定也不同（${fac.others.map(esc).join('、')}），差異不全是橫軸／分線造成的；可勾「其他設定固定」排除。</b>`) : ''}`) : '')
      + figCard('fig_err', 'MPJPE／PA-MPJPE（mm，越低越好）', '點圖，每格有自己的縱軸範圍（不從 0 開始，所以差距看得清楚；數字以標示為準）。虛線 = 對照。粗體 = 該格最好。')
      + figCard('fig_acc', 'Accel Error（mm/s²，越低越好）', '同上，縱軸不從 0 開始；虛線 = 對照。');
    v.innerHTML = html;
    const SER = T.map(n => ({ name: lab(n), color: color(n) }));
    const refIndex = T.indexOf(S.ref);
    const G1 = [['all', 'mpjpe', 'MPJPE 全部幀'], ['hard', 'mpjpe', 'MPJPE 困難幀'], ['all', 'pa_mpjpe', 'PA-MPJPE 全部幀'], ['hard', 'pa_mpjpe', 'PA-MPJPE 困難幀']];
    drawFig('fig_err', 'test_mpjpe', h => C.panels(h, {
      series: SER, refIndex, height: 340, note: '單位 mm；縱軸未從 0 開始', panels: G1.map(([sub, m, t]) => ({ title: t, values: T.map(n => sm.models[n][sub][m]) })),
    }));
    const G2 = [['all', 'Accel Error 全部幀'], ['hard', 'Accel Error 困難幀']];
    drawFig('fig_acc', 'test_accel_err', h => C.panels(h, {
      series: SER, refIndex, height: 320, note: '單位 mm/s²；縱軸未從 0 開始', panels: G2.map(([sub, t]) => ({ title: t, values: T.map(n => sm.models[n][sub].accel_err), fmt: x => int(x), tickFmt: x => int(x) })),
    }));
    if (cmp && others.length) {
      const G3 = [['all/mpjpe', 'MPJPE 全部幀'], ['hard/mpjpe', 'MPJPE 困難幀'], ['all/pa_mpjpe', 'PA-MPJPE 全部幀']];
      drawFig('fig_delta', `test_delta_vs_${S.ref}`, h => C.vbars(h, {
        groups: G3.map(g => g[1]),
        series: others.map(n => ({ name: lab(n), color: color(n), values: G3.map(([k]) => cmp[n][k].files), err: G3.map(([k]) => [cmp[n][k].lo, cmp[n][k].hi]),
          tip: G3.map(([k]) => `<div class="t">較好的檔案 ${Math.round(cmp[n][k].better * 100)}%；相對 ${(100 * cmp[n][k].files / sm.models[S.ref][k.split('/')[0]][k.split('/')[1]]).toFixed(1)}%</div>`) })),
        yLabel: `Δ 誤差 vs ${S.ref} (mm)`, fmt: x => sgn(x), tickFmt: x => (x > 0 ? '+' : x < 0 ? '−' : '') + Math.abs(+x.toFixed(2)), height: 340,
      }));
    }
    if (fac) {
      const [sub, m] = S.opt.facMetric.split('/');
      const ml = FAC_METRICS.find(x => x[0] === S.opt.facMetric)[1];
      const unit = m === 'accel_err' ? 'mm/s²' : 'mm';
      const f = m === 'accel_err' ? (x => int(x)) : (x => x.toFixed(2));
      drawFig('fig_factor', `factor_${FAC_FILE[fac.x]}_by_${FAC_FILE[fac.line] || 'none'}_${sub}_${m}`, h => C.factor(h, {
        xCats: fac.xVals.map(dispVal), xLabel: fac.x, yLabel: `${ml} (${unit})`, fmt: f, tickFmt: m === 'accel_err' ? (x => int(x)) : (x => +x.toFixed(2)), height: 340,
        series: fac.lineVals.map((lv, li) => ({
          name: fac.line ? `${fac.line} = ${dispVal(lv)}` : ml, color: `var(--s${(li % 8) + 1})`,
          points: fac.xVals.map((xv, xi) => {
            const ms = fac.models.filter(n => same(setting(n, fac.x), xv) && (!fac.line || same(setting(n, fac.line), lv)));
            if (!ms.length) return null;
            const y = ms.reduce((a, n) => a + sm.models[n][sub][m], 0) / ms.length;
            return [xi, y, `<div class="t">${ms.map(esc).join('、')}${ms.length > 1 ? '（平均）' : ''}</div>`];
          }).filter(Boolean),
        })),
      }));
      $('facX').onchange = e => { S.opt.facX = e.target.value; if (S.opt.facLine === S.opt.facX) S.opt.facLine = null; render(); };
      $('facLine').onchange = e => { S.opt.facLine = e.target.value || ''; render(); };
      if ($('facFix')) $('facFix').onchange = e => { S.opt.facFix = e.target.checked; render(); };
      bindSeg(v, (id, val) => { if (id === 'fm') { S.opt.facMetric = val; render(); } });
    }
  } else {
    v.innerHTML = html;
  }
  const od = $('onlyDiff');
  if (od) od.onchange = () => { S.opt.onlyDiff = od.checked; render(); };
}

// ---------------------------------------------------------------- tab: paired comparison
async function pairs(v) {
  const cmp = await compareOf();
  if (!cmp) {
    v.innerHTML = noTestNote() + '<div class="card empty">成對比較需要：對照有測試結果，而且至少再選 1 個有測試結果的實驗。</div>';
    return;
  }
  const others = tested().filter(n => n !== S.ref);
  const metrics = [['all/mpjpe', 'MPJPE，全部幀（mm）'], ['hard/mpjpe', 'MPJPE，困難幀（mm）'], ['all/pa_mpjpe', 'PA-MPJPE，全部幀（mm）'], ['all/accel_err', 'Accel Error，全部幀（mm/s²）']];
  let html = noTestNote() + `<div class="card"><h2>和對照 ${mname(S.ref)} 的差（本列 − 對照）</h2>
    <p class="hint">先把每個 rally／球員檔案內的逐幀差平均，再對 ${cmp[others[0]]['all/mpjpe'].n_files} 個檔案取平均；區間是對檔案 bootstrap 5,000 次的 95% 區間（同 tools/compare_models.py）。點在 0 左邊 = 比對照好。<b>區間只反映測試檔案的抽樣，不含訓練的隨機性</b>（換 seed 的差異要看 smooth_v3_s1）。</p>
    <div class="tbl-wrap"><table><tr><th>模型</th>${metrics.map(([, l]) => `<th colspan="3" style="text-align:center">${l}</th>`).join('')}</tr>
    <tr><th></th>${metrics.map(() => '<th>Δ [95%]</th><th>較好的檔案</th><th>結論</th>').join('')}</tr>
    ${others.map(n => `<tr><td>${mname(n)}</td>${metrics.map(([k]) => {
      const r = cmp[n][k]; const m = k.split('/')[1];
      return `<td class="${r.hi < 0 ? 'good' : r.lo > 0 ? 'bad' : ''}">${fmtMetric(m, r.files, true)} [${fmtMetric(m, r.lo, true)}, ${fmtMetric(m, r.hi, true)}]</td><td>${Math.round(r.better * 100)}%</td><td>${verdict(r)}</td>`;
    }).join('')}</tr>`).join('')}</table></div></div>
    <div class="grid2">${metrics.map(([k, l], i) => `<div class="card"><h3>${l}</h3><div id="f${i}"></div></div>`).join('')}</div>
    <div class="card" style="margin-top:14px"><h3>每個檔案的 MPJPE 差（由小到大排序）</h3><p class="hint">橫軸是檔案的百分位，縱軸是該檔案的平均差；整條線在 0 以下 = 幾乎每個檔案都比對照好，只有一部分在 0 以下 = 好壞參半。</p>${legend(others)}<div id="pf"></div></div>`;
  v.innerHTML = html;
  metrics.forEach(([k], i) => {
    const m = k.split('/')[1];
    C.forest($(`f${i}`), {
      rows: others.map(n => { const r = cmp[n][k]; return { name: lab(n), color: color(n), mean: r.files, lo: r.lo, hi: r.hi, sig: r.hi < 0 || r.lo > 0, tip: `<div class="t">較好的檔案 ${Math.round(r.better * 100)}%（${r.n_files} 個）</div>` }; }),
      fmt: (x, tick) => tick ? (m === 'accel_err' ? int(x) : +x.toFixed(2)) : fmtMetric(m, x, true), leftLabel: '← 比對照好', rightLabel: '比對照差 →',
    });
  });
  C.lines($('pf'), {
    series: others.map(n => { const a = cmp[n].per_file.filter(isFinite).sort((x, y) => x - y); return { name: lab(n), color: color(n), points: a.map((y, i) => [100 * (i + 0.5) / a.length, y]) }; }),
    xDomain: [0, 100], yRef: 0, dots: false, xLabel: '檔案百分位（%）', yLabel: 'Δ MPJPE (mm)', yFmt: (x, t) => t ? sgn(x) : +x.toFixed(1), xFmt: (x, t) => t ? `第 ${x.toFixed(0)} 百分位` : x, height: 260,
  });
}


// ---------------------------------------------------------------- tab: how T, frame gap and window stride pick frames
const FRAME_DEFAULT = [[8, 0.1, 4], [4, 0.1, 2], [8, 0.2, 4], [4, 0.2, 2], [16, 0.1, 8]];
function frameRows() {
  const rows = new Map();
  for (const n of S.sel) {
    const st = exp(n)?.settings || {};
    const T = st['每步幀數'], gap = st['幀間隔 (s)'], ws = st['視窗步距'];
    if (typeof T !== 'number' || typeof gap !== 'number' || typeof ws !== 'number') continue;
    const k = `${T}|${gap}|${ws}`;
    if (!rows.has(k)) rows.set(k, { T, gap, ws, names: [] });
    rows.get(k).names.push(n);
  }
  return rows.size ? [...rows.values()] : FRAME_DEFAULT.map(([T, gap, ws]) => ({ T, gap, ws, names: [] }));
}
function framesSvg(host, rows) {
  const W = Math.max(720, host.clientWidth || 960), padL = 150, padR = 16;
  const k = r => Math.round(r.gap / 0.1);                    // kept-frame slots between two frames of a window
  const N = Math.max(16, ...rows.map(r => (r.ws + r.T - 1) * k(r) + (k(r) > 1 ? 2 : 1)));
  const sw = (W - padL - padR) / N, X = i => padL + (i + 0.5) * sw, r0 = Math.min(6, sw * 0.28);
  const lineH = 24, out = [];
  let y = 8;
  const txt = (x, yy, s, a = '') => out.push(`<text x="${x}" y="${yy}" ${a}>${esc(s)}</text>`);
  // raw video: 5 video frames per kept frame
  txt(0, y + 12, '原始影片 50 fps：每 5 幀保留 1 幀 → 10 fps，相鄰保留幀差 0.1 s', 'class="lbl" font-weight="600" font-size="13"');
  y += 26;
  txt(padL - 10, y + 10, '影格', 'text-anchor="end" font-size="11"');
  for (let i = 0; i < N * 5; i++) {
    const x = padL + (i + 2.5) * sw / 5, kept = i % 5 === 0;
    out.push(`<line x1="${x}" x2="${x}" y1="${y + (kept ? 0 : 6)}" y2="${y + 14}" stroke="${kept ? 'var(--text-primary)' : 'var(--axis)'}" stroke-width="${kept ? 1.6 : 1}"/>`);
  }
  y += 22;
  txt(padL - 10, y + 4, '保留的幀', 'text-anchor="end" font-size="11"');
  for (let i = 0; i < N; i++) out.push(`<circle cx="${X(i)}" cy="${y}" r="${r0 - 1}" fill="var(--neutral)"/>`);
  y += 18;
  for (let i = 0; i < N; i += 2) if (X(i) < W - padR - 70) txt(X(i), y, `${(i / 10).toFixed(1)}`, 'text-anchor="middle" font-size="10.5"');
  txt(W - padR, y, '時間 (s)', 'text-anchor="end" font-size="10.5"');
  y += 22;
  const line = (label, frames, kind) => {
    txt(padL - 10, y + 4, label, 'text-anchor="end" font-size="11"');
    for (let i = 0; i < N; i++) out.push(`<circle cx="${X(i)}" cy="${y}" r="${r0 - 2}" fill="var(--grid)"/>`);
    const col = kind === 'b' ? 'var(--s2)' : 'var(--s1)';
    if (frames.length > 1) out.push(`<line x1="${X(frames[0])}" x2="${X(frames[frames.length - 1])}" y1="${y}" y2="${y}" stroke="${col}" stroke-width="1.5" opacity="0.55"/>`);
    for (const f of frames) out.push(kind === 'next'
      ? `<circle cx="${X(f)}" cy="${y}" r="${r0}" fill="var(--surface-1)" stroke="${col}" stroke-width="2"/>`
      : `<circle cx="${X(f)}" cy="${y}" r="${r0}" fill="${col}" stroke="var(--surface-1)" stroke-width="1.5"/>`);
    y += lineH;
  };
  for (const r of rows) {
    const kk = k(r), span = ((r.T - 1) * r.gap).toFixed(1);
    out.push(`<line x1="0" x2="${W}" y1="${y - 6}" y2="${y - 6}" stroke="var(--grid)"/>`);
    txt(0, y + 12, `T${r.T} × ${r.gap.toFixed(1)} s`, 'class="lbl" font-weight="700" font-size="13"');
    txt(padL, y + 12, `每個視窗 ${r.T} 幀、相鄰幀差 ${r.gap.toFixed(1)} s、涵蓋 ${span} s；下一個視窗往後 ${r.ws} 個取樣幀（${(r.ws * r.gap).toFixed(1)} s，重疊一半）`, 'font-size="11.5"');
    if (r.names.length) txt(padL, y + 27, r.names.slice(0, 4).join('、') + (r.names.length > 4 ? ' …' : ''), 'font-size="10.5"');
    y += r.names.length ? 58 : 44;
    const w1 = [...Array(r.T).keys()].map(i => i * kk);
    // span bracket over window 1
    const xa = X(w1[0]), xb = X(w1[w1.length - 1]);
    out.push(`<path d="M${xa},${y - 4}V${y - 9}H${xb}V${y - 4}" fill="none" stroke="var(--text-secondary)" stroke-width="1"/>`);
    txt((xa + xb) / 2, y - 12, `${span} s`, 'text-anchor="middle" font-size="10.5"');
    y += 6;
    line('視窗 1', w1, 'a');
    line(`視窗 2（+${(r.ws * r.gap).toFixed(1)} s）`, w1.map(f => f + r.ws * kk), 'next');
    if (kk > 1) line('奇數幀那條鏈', w1.map(f => f + 1), 'b');
    y += 8;
  }
  host.innerHTML = `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${y}" viewBox="0 0 ${W} ${y}">${out.join('')}</svg>`;
}
async function frames(v) {
  const rows = frameRows();
  v.innerHTML = figCard('fig_frames', 'T、幀間隔、視窗步距怎麼決定取哪些幀',
    `${S.sel.length && rows.some(r => r.names.length) ? '依側欄勾選的時序實驗畫出（相同設定合併成一列）。' : '沒有勾選時序實驗，畫的是這輪的五種視窗設定；勾選實驗後會改成畫它們的設定。'}
    實心藍點 = 一個訓練／推論視窗取的幀；空心 = 下一個視窗；灰點 = 這個視窗沒取到的保留幀。
    間隔 0.2 s 時，保留幀會拆成偶數幀、奇數幀兩條鏈各自切視窗（橘點），兩條鏈訓練和推論都會用到，所以沒有幀被丟掉，只是同一個視窗裡的幀相隔較遠。
    推論時一幀會落在好幾個視窗裡，取它最靠近視窗中心的那次預測。`)
    + `<div class="card"><h3>這輪各設定一覽</h3><div class="tbl-wrap"><table class="kv"><tr><th>設定</th><th>每個視窗</th><th>相鄰幀差</th><th>視窗涵蓋</th><th>步距（取樣幀）</th><th>每步看幾幀</th><th>8 萬幀要幾步</th></tr>
      ${FRAME_DEFAULT.map(([T, g, ws]) => `<tr><td>T${T} × ${g} s</td><td class="txt">${T} 幀</td><td class="txt">${g} s</td><td class="txt">${((T - 1) * g).toFixed(1)} s</td><td class="txt">${ws}（${(ws * g).toFixed(1)} s）</td><td class="txt">${T}</td><td class="txt">${(80000 / T).toLocaleString()}</td></tr>`).join('')}
      </table></div><p class="hint">固定看 8 萬幀時，T 越小每步看的幀越少、更新次數越多（T4 = 20,000 步，T8 = 10,000 步，T16 = 5,000 步）；幀間隔不影響更新次數。</p></div>`;
  drawFig('fig_frames', 'frame_sampling', h => framesSvg(h, rows));
}

// ---------------------------------------------------------------- tab: validation curves
async function curves(v) {
  const exps = S.sel.map(exp).filter(e => e.val.length);
  const met = S.opt.curveMetric, xm = S.opt.curveX;
  const base = exp(S.ref)?.val_group || exps[0]?.val_group;
  const groups = [...new Set(exps.map(e => e.val_group))];
  const fx = (e, step) => xm === 'frames' ? step * (e.frames_per_step || 1) : step;
  let html = `<div class="card"><h2>驗證集曲線（訓練 log）</h2>
    <div class="toolbar">${seg('cm', [['mpjpe', 'MPJPE'], ['pa_mpjpe', 'PA-MPJPE']], met)} ${seg('cx', [['step', '橫軸：步數'], ['frames', '橫軸：看過的幀數']], xm)}
    <label><input type="checkbox" id="h0" ${S.opt.hideStep0 ? 'checked' : ''}> 隱藏第 0 步（~106 mm，會壓扁縱軸）</label></div>
    ${groups.length > 1 ? `<div class="note">⚠ 選到的實驗分屬 ${groups.length} 個驗證組（${groups.map(g => `<b>${esc(g || '無')}</b>`).join('、')}）。不同驗證組評的是不同的幀，<b>只能比同一組內的高低，跨組只能看趨勢</b>。虛線 = 和對照不同組。</div>` : ''}
    ${legend(exps.map(e => e.name), Object.fromEntries(exps.map(e => [e.name, { dash: e.val_group !== base, label: e.state === 'running' ? `（訓練中 ${int(e.step)}/${int(e.max_steps)}）` : '' }])))}
    <div id="vc"></div><p class="hint">細虛線 = 降學習率的步數。實線「接續」= 延長訓練的起點：從前一個 run 的最後權重接著訓練，Adam 和學習率重新開始，所以接續後 val 會先上升，再降學習率後才下降。</p></div>`;
  html += `<div class="card"><h2>摘要</h2><div class="tbl-wrap"><table><tr><th>模型</th><th>驗證組</th><th>每步幀數</th><th>目前步數</th><th>最後 val</th><th>最好 val（步數）</th><th>狀態</th></tr>
    ${S.sel.map(exp).map(e => { const vs = e.val.filter(p => p.step > 0 || !e.val.some(q => q.step > 0)); const last = e.val[e.val.length - 1]; const b = vs.length ? vs.reduce((a, p) => p[met] < a[met] ? p : a) : null;
      return `<tr><td>${mname(e.name)}</td><td class="txt">${esc(e.val_group || '—')}</td><td>${e.frames_per_step ?? '—'}</td><td>${int(e.step)} / ${int(e.max_steps)}</td><td>${last ? mm(last[met]) : '—'}</td><td>${b ? `${mm(b[met])}（${int(b.step)}）` : '—'}</td><td class="txt">${esc(stateText(e))}</td></tr>`; }).join('')}
    </table></div><p class="hint">要跨 T／幀間隔比較，請看「總覽」或「成對比較」的測試集數字；「val 對 test」分頁說明 val 能參考到什麼程度。</p></div>`;
  v.innerHTML = html;
  bindSeg(v, (id, val) => { if (id === 'cm') S.opt.curveMetric = val; else S.opt.curveX = val; render(); });
  $('h0').onchange = () => { S.opt.hideStep0 = $('h0').checked; render(); };
  C.lines($('vc'), {
    series: exps.map(e => ({ name: e.name, color: color(e.name), dash: e.val_group !== base, points: e.val.filter(p => !(S.opt.hideStep0 && p.step === 0)).map(p => [fx(e, p.step), p[met]]) })),
    markers: exps.flatMap(e => (e.lr_steps || []).map(s => ({ x: fx(e, s), color: color(e.name) }))
      .concat((e.stages || []).map(s => ({ x: fx(e, s), color: color(e.name), solid: true, label: '接續' })))),
    xLabel: xm === 'frames' ? '看過的幀數' : '步數', yLabel: `val ${MLAB[met]} (mm)`, height: 340,
    xFmt: (x, t) => t ? `${xm === 'frames' ? '看過 ' : '第 '}${int(x)}${xm === 'frames' ? ' 幀' : ' 步'}` : (x >= 1000 ? `${+(x / 1000).toFixed(1)}k` : x),
    yFmt: (x, t) => t ? mm(x) : x,
  });
}

// ---------------------------------------------------------------- tab: breakdown (motion deciles, matches, players)
async function breakdown(v) {
  const sm = await summaryOf();
  if (!sm) { v.innerHTML = noTestNote() + '<div class="card empty">選到的實驗都還沒有測試結果。</div>'; return; }
  const cmp = await compareOf();
  const T = tested();
  const dm = S.opt.decMetric;
  const subs = sm.subsets.filter(s => s !== 'all' && s !== 'hard');
  let html = noTestNote() + `<div class="card"><h2>依動作快慢分 10 組</h2><p class="hint">依參考答案的動作分數把 ${sm.frames.all.toLocaleString()} 幀分成 10 等份（每組約 ${int(sm.decile_frames[0])} 幀），1 = 最慢、10 = 最快。</p>
    <div class="toolbar">${seg('dm', [['mpjpe', 'MPJPE'], ['accel_err', 'Accel Error']], dm)}</div>${legend(T)}<div id="d1"></div></div>`;
  if (cmp) html += `<div class="card"><h2>MPJPE 和對照 ${mname(S.ref)} 的差，依動作快慢</h2><p class="hint">負值 = 在這組比對照好。線平 = 效果跟動作快慢無關。</p>${legend(T.filter(n => n !== S.ref))}<div id="d2"></div></div>`;
  html += `<div class="card"><h2>各場比賽、各球員（MPJPE，mm）</h2><p class="hint">球員 0 用鏡頭 0、4、9，球員 1 用鏡頭 1、5、8。粗體 = 該欄最好。</p><div class="tbl-wrap"><table>
    <tr><th>模型</th>${subs.map(s => `<th>${esc(s)}<br><span class="hint">${sm.frames[s].toLocaleString()} 幀</span></th>`).join('')}${S.ref && sm.models[S.ref] ? subs.map(s => `<th>Δ ${esc(s)}</th>`).join('') : ''}</tr>
    ${T.map(n => `<tr><td>${mname(n)}</td>${subs.map(s => { const x = sm.models[n][s].mpjpe; const b = Math.min(...T.map(m => sm.models[m][s].mpjpe)); return `<td class="${Math.abs(x - b) < 1e-9 ? 'best' : ''}">${mm(x)}</td>`; }).join('')}
      ${S.ref && sm.models[S.ref] ? subs.map(s => { const d = sm.models[n][s].mpjpe - sm.models[S.ref][s].mpjpe; return `<td class="${n === S.ref ? '' : d < 0 ? 'good' : 'bad'}">${n === S.ref ? '—' : sgn(d)}</td>`; }).join('') : ''}</tr>`).join('')}
    </table></div></div>`;
  v.innerHTML = html;
  bindSeg(v, (id, val) => { S.opt.decMetric = val; render(); });
  const xt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
  C.lines($('d1'), {
    series: T.map(n => ({ name: lab(n), color: color(n), points: sm.models[n].deciles[dm].map((y, i) => [i + 1, y]) })), xDomain: [0.7, 10.3], xTicks: xt,
    xLabel: '動作快慢（1 = 最慢，10 = 最快）', yLabel: `${MLAB[dm]}`, xFmt: (x, t) => t ? `第 ${x} 組` : x, yFmt: (x, t) => fmtMetric(dm, x), height: 300,
  });
  if (cmp) C.lines($('d2'), {
    series: T.filter(n => n !== S.ref).map(n => ({ name: lab(n), color: color(n), points: cmp[n].deciles.map((y, i) => [i + 1, y]) })), xDomain: [0.7, 10.3], xTicks: xt, yRef: 0,
    xLabel: '動作快慢（1 = 最慢，10 = 最快）', yLabel: 'Δ MPJPE (mm)', xFmt: (x, t) => t ? `第 ${x} 組` : x, yFmt: (x, t) => t ? sgn(x) : +x.toFixed(2), height: 260,
  });
}

// ---------------------------------------------------------------- tab: timeline of one rally/player
async function timeline(v) {
  const T = tested();
  if (!T.length) { v.innerHTML = noTestNote() + '<div class="card empty">選到的實驗都還沒有測試結果。</div>'; return; }
  const cmp = await compareOf();
  const sm = await summaryOf();
  const lst = cmp || await api(`/api/compare?test=${S.test}&ref=${encodeURIComponent(T[0])}&models=${encodeURIComponent(T[0])}`);
  let files = lst._files.map((f, i) => ({ f, i, n: lst._file_frames[i] })).filter(x => x.n >= S.opt.minFrames);
  const cands = cmp ? T.filter(n => n !== S.ref) : [];
  if (!cands.includes(S.opt.focus)) S.opt.focus = cands[cands.length - 1] || null;
  const focus = S.opt.focus;
  if (focus) {
    const d = cmp[focus].per_file;
    files.forEach(x => { x.d = d[x.i]; });
    if (S.opt.tlSort === 'gain') files.sort((a, b) => a.d - b.d);
    else if (S.opt.tlSort === 'loss') files.sort((a, b) => b.d - a.d);
  }
  if (!files.length) { v.innerHTML = '<div class="card empty">沒有符合長度條件的檔案，請降低「至少幾幀」。</div>'; return; }
  if (!S.opt.file || !files.find(x => x.f === S.opt.file)) S.opt.file = files[0].f;
  const tl = await api(`/api/timeline?test=${S.test}&file=${encodeURIComponent(S.opt.file)}&models=${encodeURIComponent(T.join(','))}`);
  const met = S.opt.tlMetric;
  const t = tl.frame.map(f => (f - tl.frame[0]) / 50);
  const bands = [];
  tl.hard.forEach((h, i) => { if (h) { if (bands.length && bands[bands.length - 1][2] === i - 1) { bands[bands.length - 1][1] = t[i] + 0.05; bands[bands.length - 1][2] = i; } else bands.push([t[i] - 0.05, t[i] + 0.05, i]); } });
  let html = noTestNote() + `<div class="card"><h2>單一 rally／球員的逐幀誤差</h2>
    <div class="toolbar">${focus ? `<label>排序依 <select id="focus">${cands.map(n => `<option value="${esc(n)}"${n === focus ? ' selected' : ''}>${esc(lab(n))}</option>`).join('')}</select> − 對照</label>` +
      seg('ts', [['gain', '改善最多'], ['loss', '變差最多'], ['name', '依名稱']], S.opt.tlSort) : ''}
    <label>至少 <select id="minf">${[0, 30, 50, 100, 200].map(k => `<option value="${k}"${k === S.opt.minFrames ? ' selected' : ''}>${k} 幀（${k / 10} s）</option>`).join('')}</select></label></div>
    <div class="toolbar"><label>檔案 <select id="file">${files.map(x => `<option value="${esc(x.f)}"${x.f === S.opt.file ? ' selected' : ''}>${esc(x.f)}（${x.n} 幀${x.d !== undefined ? `，${sgn(x.d)} mm` : ''}）</option>`).join('')}</select></label>
    ${seg('tm', [['mpjpe', 'MPJPE'], ['pa_mpjpe', 'PA-MPJPE'], ['accel_err', 'Accel Error']], met)}</div>
    <p class="hint">${tl.frame.length} 幀（${t[t.length - 1].toFixed(1)} s），黃底 = 困難幀（參考答案動作最快的 10%）。檔案排序依「${focus ? `${lab(focus)} − 對照 ${lab(S.ref)}` : '名稱'}」的檔案平均差。</p>
    ${legend(T)}<div id="t1"></div><h3 style="margin-top:10px">參考答案的動作分數（越高越快）</h3><div id="t2"></div></div>`;
  v.innerHTML = html;
  $('file').onchange = () => { S.opt.file = $('file').value; render(); };
  if ($('focus')) $('focus').onchange = () => { S.opt.focus = $('focus').value; S.opt.file = null; render(); };
  $('minf').onchange = () => { S.opt.minFrames = +$('minf').value; S.opt.file = null; render(); };
  bindSeg(v, (id, val) => { if (id === 'ts') S.opt.tlSort = val; else S.opt.tlMetric = val; if (id === 'ts') S.opt.file = null; render(); });
  C.lines($('t1'), {
    series: T.filter(n => tl.models[n]).map(n => ({ name: lab(n), color: color(n), points: tl.models[n][met].map((y, i) => [t[i], y]) })), bands, dots: false,
    xLabel: '時間（s）', yLabel: MLAB[met], xFmt: (x, tk) => tk ? `${x.toFixed(1)} s（第 ${tl.frame[t.indexOf(x)]} 幀）` : x, yFmt: (x) => fmtMetric(met, x), height: 300,
  });
  C.lines($('t2'), {
    series: [{ name: '動作分數', color: 'var(--neutral)', points: tl.score.map((y, i) => [t[i], y]) }], bands, dots: false, height: 140,
    xFmt: (x, tk) => tk ? `${x.toFixed(1)} s` : x, yFmt: (x) => int(x),
  });
}

// ---------------------------------------------------------------- tab: validation vs test
async function valtest(v) {
  const sm = await summaryOf();
  const exps = S.sel.map(exp);
  const last = e => e.val.length ? e.val[e.val.length - 1] : null;
  const refE = exp(S.ref);
  let html = `<div class="card"><h2>最後一步的 val 與測試 MPJPE</h2>
    <p class="hint">val 只在每個 rally／球員中段取 1 個視窗，視窗長度與幀間隔跟著訓練設定走，所以不同 T／幀間隔評的是不同的幀（驗證組不同）。已完成的模型裡，<b>同一驗證組內 val 的排名和 test 完全一致</b>，test 約比 val 高 1–2 mm；但 val 的差距大小不準，attention 的效果 val 只看到 test 的 0.1–0.4 倍。</p>
    <div class="tbl-wrap"><table><tr><th>模型</th><th>驗證組</th><th>最後 val（步數）</th><th>測試 MPJPE</th><th>test − val</th><th>Δ val vs 對照</th><th>Δ test vs 對照</th><th>說明</th></tr>
    ${exps.map(e => {
      const l = last(e); const t = sm?.models[e.name]?.all.mpjpe; const rl = refE ? last(refE) : null; const rt = sm?.models[S.ref]?.all.mpjpe;
      const same = refE && e.val_group && e.val_group === refE.val_group;
      const dv = e.name !== S.ref && same && l && rl ? l.mpjpe - rl.mpjpe : null;
      const dt = e.name !== S.ref && t !== undefined && rt !== undefined ? t - rt : null;
      const why = e.name === S.ref ? '對照' : !same ? '和對照不同驗證組：val 不能比' : t === undefined ? '還沒有測試結果' : (dv !== null && dt !== null ? (Math.sign(dv) === Math.sign(dt) ? (Math.abs(dt) < 0.2 ? '方向一致（test 差距 < 0.2 mm，倍數不穩）' : `方向一致；val 看到 ${(dv / dt).toFixed(2)} 倍的差`) : '方向相反') : '');
      return `<tr><td>${mname(e.name)}</td><td class="txt">${esc(e.val_group || '—')}</td><td>${l ? `${mm(l.mpjpe)}（${int(l.step)}）` : '—'}</td><td>${mm(t)}</td><td>${l && t !== undefined ? mm(t - l.mpjpe) : '—'}</td>
        <td>${dv === null ? '—' : sgn(dv)}</td><td class="${dt < 0 ? 'good' : dt > 0 ? 'bad' : ''}">${dt === null ? '—' : sgn(dt)}</td><td class="txt">${esc(why)}</td></tr>`;
    }).join('')}</table></div></div>`;
  v.innerHTML = html;
}

// ------------------------------------------------------------------ wiring
document.querySelectorAll('#tabs button').forEach(b => b.onclick = () => { S.tab = b.dataset.tab; saveHash(); render(); });
$('test').onchange = () => { S.test = $('test').value; saveHash(); renderSide(); render(); };
$('ref').onchange = () => { S.ref = $('ref').value; saveHash(); render(); };
$('clear').onclick = () => setSel([]);
$('reload').onclick = () => load().catch(e => flash(e.message));
function setTheme(t) {
  if (t === 'light' || t === 'dark') { document.documentElement.dataset.theme = t; localStorage.setItem('dash-theme', t); }
  else { delete document.documentElement.dataset.theme; localStorage.removeItem('dash-theme'); t = 'auto'; }
  document.querySelectorAll('#theme button').forEach(b => b.classList.toggle('on', b.dataset.v === t));
}
document.querySelectorAll('#theme button').forEach(b => b.onclick = () => setTheme(b.dataset.v));
setTheme(localStorage.getItem('dash-theme') || 'auto');
let rz; addEventListener('resize', () => { clearTimeout(rz); rz = setTimeout(render, 200); });
readHash();
if (!S.sel.length) { S.sel = PRESETS[0].sel.slice(); S.ref = PRESETS[0].ref; assignSlots(); }
load().catch(e => { $('view').innerHTML = `<div class="note">讀不到資料：${esc(e.message)}（server 有在跑嗎？）</div>`; });
