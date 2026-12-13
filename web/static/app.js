
const $ = s => document.querySelector(s);
let STOCKS = [], CURSOR = -1, FILTERED = [];
let CUR = null, PERIOD = 'w';
const THR = 0.85, WMODE = 'heavy';
let OV = null;                 // overview 数据
let SEL = {i0: 0, i1: 0};      // 当前选区（overview 局部索引）
let dragging = false, dragFrom = 0;
const DEFLEN = {d: 120, w: 52, m: 24};
const PW = 1280, PH = 332, PPAD = {l: 64, r: 18, t: 16, b: 26};

// ---------- 数据更新 ----------
function fmtDur(s) {
  if (s == null || !isFinite(s)) return '';
  if (s < 60) return Math.round(s) + ' 秒';
  if (s < 3600) return Math.round(s / 60) + ' 分';
  return (s / 3600).toFixed(1) + ' 小时';
}
function paintProgress(j) {
  const box = $('#prog'), fill = $('#pfill'), pct = $('#ppct'), lbl = $('#plbl');
  if (!box) return;
  const running = j && j.running;
  if (!running) { box.hidden = true; box.classList.remove('done'); return; }
  box.hidden = false;
  const p = Math.max(0, Math.min(100, j.percent == null ? 0 : j.percent));
  fill.style.width = p.toFixed(1) + '%';
  pct.textContent = p.toFixed(0) + '%';
  const idx = j.stepIdx && j.stepN ? `第 ${j.stepIdx}/${j.stepN} 步` : '';
  const nm = (j.stepName || j.step || '').replace(/^\s*\[?\d*\/?\d*\]?\s*/, '');
  const det = (j.detail || '').trim();
  const md = det.match(/^(\d+)\s*\/\s*(\d+)/);          // fetch 的 "1200/5581"
  const detShort = md ? `${md[1]}/${md[2]}` : '';
  lbl.textContent = [idx, nm, detShort].filter(Boolean).join(' · ')
    + (j.etaSec ? `　约剩 ${fmtDur(j.etaSec)}` : '');
}
async function doUpdate() {
  return startUpdate(0, '抓取最新行情 + 重建缓存');
}
async function doRebuild() {
  return startUpdate(1, '只重建本地缓存（不抓行情）');
}
async function startUpdate(fast, label, code) {
  const btn = $('#updbtn'), btn2 = $('#updbtn2'), tip = $('#updtip');
  btn.disabled = true; if (btn2) btn2.disabled = true;
  btn.textContent = '更新中…'; tip.textContent = label + '，正在启动…';
  paintProgress({ running: true, percent: 0, stepName: '启动' });
  try {
    const r = await fetch('/api/update?fast=' + fast + (code ? '&code=' + encodeURIComponent(code) : ''), {method: 'POST'});
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || '启动失败');
    pollUpdate();
  } catch (e) {
    btn.disabled = false; if (btn2) btn2.disabled = false;
    btn.textContent = '更新数据'; tip.textContent = e.message;
    paintProgress(null);
  }
}
async function pollUpdate() {
  const btn = $('#updbtn'), btn2 = $('#updbtn2'), tip = $('#updtip');
  try {
    const j = await (await fetch('/api/update/status')).json();
    if (j.running) {
      tip.textContent = '';
      paintProgress(j);
      setTimeout(pollUpdate, 1200);
      return;
    }
    paintProgress(null);
    btn.disabled = false; if (btn2) btn2.disabled = false;
    btn.textContent = '更新数据';
    if (j.ok) { tip.textContent = '已完成，正在重载…'; setTimeout(() => location.reload(), 900); }
    else { tip.textContent = '更新失败：' + (j.log || []).slice(-2).join(' '); }
  } catch (e) {
    paintProgress(null);
    btn.disabled = false; if (btn2) btn2.disabled = false;
    btn.textContent = '更新数据';
    tip.textContent = '状态查询失败';
  }
}
$('#updbtn').addEventListener('click', doUpdate);
const _b2 = document.getElementById('updbtn2');
if (_b2) _b2.addEventListener('click', doRebuild);
// 打开页面时如果正在更新（比如中途刷新），直接把进度条接上
(async () => {
  try {
    const j = await (await fetch('/api/update/status')).json();
    if (j.running) {
      const btn = $('#updbtn'), btn2 = $('#updbtn2');
      if (btn) { btn.disabled = true; btn.textContent = '更新中…'; }
      if (btn2) btn2.disabled = true;
      pollUpdate();
    }
  } catch (e) {}
})();

// ---------- 股票列表 ----------
async function loadStocks() {
  const r = await fetch('/api/stocks?period=' + PERIOD);
  const j = await r.json().catch(() => ({}));
  // 更新数据期间 /api/* 一律 503 {"error":...}（app.py 的 _guard_updating）。
  // 以前这里不看 r.ok / j.error，直接把 STOCKS 赋成 undefined：
  // 首屏 STOCKS.find 与搜索框 STOCKS.filter 双双抛未捕获 TypeError，页面白屏且没有任何提示。
  if (!r.ok || j.error || !Array.isArray(j.stocks)) {
    $('#last').textContent = '—';
    throw new Error(j.error || ('股票列表不可用（HTTP ' + r.status + '）'));
  }
  STOCKS = j.stocks;
  $('#last').textContent = j.last;
}
loadStocks().then(() => {
  const def = STOCKS.find(s => s.code === 'sz300979') || STOCKS[0];
  if (def) { CUR = def; $('#q').value = def.name + ' ' + def.code.slice(2); loadOverview(); }
}).catch(e => {
  $('#result').innerHTML = `<div class="err">${e.message}<br>
    更新数据期间接口会暂时不可用，等更新完成会自动重载。</div>`;
  const tip = $('#updtip'); if (tip) tip.textContent = e.message;
});

$('#q').addEventListener('input', e => {
  const q = e.target.value.trim().toLowerCase();
  const box = $('#sug');
  if (!q) { box.classList.remove('on'); return; }
  FILTERED = STOCKS.filter(s => s.code.includes(q) || s.name.toLowerCase().includes(q)).slice(0, 30);
  if (!FILTERED.length) { box.classList.remove('on'); return; }
  box.innerHTML = FILTERED.map((s, i) =>
    `<li data-i="${i}"><b>${s.name}</b> <span style="color:#999">${s.code.slice(2)}</span></li>`).join('');
  box.classList.add('on'); CURSOR = -1;
});
$('#sug').addEventListener('click', e => {
  const li = e.target.closest('li'); if (!li) return;
  pick(FILTERED[+li.dataset.i]);
});
$('#q').addEventListener('keydown', e => {
  const box = $('#sug');
  if (box.classList.contains('on')) {
    const items = box.querySelectorAll('li');
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      CURSOR = (CURSOR + (e.key === 'ArrowDown' ? 1 : -1) + items.length) % items.length;
      items.forEach((li, i) => li.classList.toggle('hl', i === CURSOR));
      items[CURSOR].scrollIntoView({block:'nearest'}); return;
    }
    if (e.key === 'Enter' && CURSOR >= 0) { e.preventDefault(); pick(FILTERED[CURSOR]); return; }
  }
});
function pick(s) {
  CUR = s; $('#q').value = s.name + ' ' + s.code.slice(2);
  $('#sug').classList.remove('on');
  loadOverview();
}
document.addEventListener('click', e => {
  if (!e.target.closest('#sug') && e.target.id !== 'q') $('#sug').classList.remove('on');
});

$('#segP').addEventListener('click', async e => {
  const b = e.target.closest('button'); if (!b) return;
  [...$('#segP').children].forEach(x => x.classList.toggle('on', x === b));
  PERIOD = b.dataset.v;
  await loadStocks();
  loadOverview();
});
// ---------- 拉单只股票全历史 ----------
// 选股时自动核对有没有新 K 线：没有就什么都不做（服务端只读缓存比对），
// 有才重建缓存并自动重画。
let AUTO_BUSY = false;
// 同一只股票 10 分钟内不重复核对：核对一次要 4~6 秒，来回切股票时没必要每次都问新浪。
// 想立刻核对：点右上角「更新数据」，或在地址栏刷新页面（sessionStorage 会清）。
const CHECK_TTL = 10 * 60 * 1000;
function shouldCheck(code) {
  try {
    const k = 'chk_' + code, now = Date.now();
    const last = +(sessionStorage.getItem(k) || 0);
    if (now - last < CHECK_TTL) return false;
    sessionStorage.setItem(k, String(now));
    return true;
  } catch (e) { return true; }
}
async function autoRefresh(code) {
  if (AUTO_BUSY || !code || !shouldCheck(code)) return;
  AUTO_BUSY = true;
  const tip = $('#updtip');
  try {
    const r = await fetch('/api/update?fast=1&code=' + encodeURIComponent(code), {method: 'POST'});
    if (!r.ok) return;                       // 409：已有更新在跑，不插队
    if (tip) tip.textContent = '核对最新行情…';
    for (;;) {
      await new Promise(res => setTimeout(res, 1200));
      let j;
      try { j = await (await fetch('/api/update/status')).json(); } catch (e) { break; }
      if (j.running) {
        // 只有真正在重建（会挡接口）时才显示进度条；纯核对只留一行小字
        if (j.blocking) paintProgress(j);
        if (tip) tip.textContent = j.blocking ? '' : '核对最新行情…';
        continue;
      }
      paintProgress(null);
      if (j.changed && j.ok && CUR && CUR.code === code) {
        if (tip) tip.textContent = '已更新到最新，正在重画…';
        setTimeout(() => { loadOverview(false); }, 500);
      } else if (tip) {
        tip.textContent = '';
      }
      break;
    }
  } catch (e) {
    paintProgress(null);
  } finally {
    AUTO_BUSY = false;
  }
}
async function loadOverview(auto = true) {
  if (!CUR) return;
  // 记下"这次请求属于谁"：await 回来后如果用户已经切走股票/周期，就把这次响应丢掉。
  // 以前没有这个判断，切股票时旧响应会把 OV 覆盖成上一只的，随后 analyze() 用
  // 「旧周期的 OV.offset + 新周期的 code」拼请求，得到一段与图上完全无关的比对。
  const myCode = CUR.code, myPeriod = PERIOD;
  $('#result').innerHTML = '<div class="idle">加载中…</div>';
  try {
    const r = await fetch(`/api/overview?period=${myPeriod}&code=${myCode}`);
    const j = await r.json();
    if (j.error) throw new Error(j.error);
    if (!CUR || myCode !== CUR.code || myPeriod !== PERIOD) return;
    OV = j;
    $('#pname').textContent = j.name;
    $('#pcode').textContent = j.code.slice(2);
    $('#pmeta').textContent = `${j.dates[0]} ~ ${j.dates[j.dates.length-1]} · ${j.T} 根${j.unit}K`;
    // 自动选取实测最优的模板长度（日线 120 / 周线 52 / 月线 24），不用手动拖
    const n = Math.min(j.tmplLen || DEFLEN[PERIOD], j.T);
    SEL = {i0: j.T - n, i1: j.T - 1};
    drawPicker();
    analyze().then(() => { if (auto) autoRefresh(j.code); });
  } catch (err) {
    if (!CUR || myCode !== CUR.code || myPeriod !== PERIOD) return;   // 已切走，别用错误覆盖新报告
    // 失败时把旧数据彻底清掉，否则图上还是上一只股票/上一周期的 K 线，选区还停在旧下标
    OV = null; SEL = {i0: 0, i1: 0};
    $('#result').innerHTML = `<div class="err">${err.message}</div>`;
    const pk = $('#picker'); if (pk) pk.innerHTML = '';
    const si = $('#selinfo'); if (si) si.innerHTML = '';
  }
}

// ---------- 选区图 ----------
function pickerGeom() {
  const T = OV.T, step = (PW - PPAD.l - PPAD.r) / Math.max(1, T);
  return {T, step, X: i => PPAD.l + (i + .5) * step};
}
function drawPicker() {
  if (!OV) return;
  const {T, step, X} = pickerGeom();
  const bars = OV.ohlc;
  let ys = [];
  bars.forEach(b => { if (b) ys.push(b[1], b[2]); });
  if (!ys.length) { $('#picker').innerHTML = '<div class="idle">该周期没有可画的 K 线</div>'; return; }
  const y0 = Math.min(...ys), y1 = Math.max(...ys), pd = (y1 - y0) * .06 || 1;
  const ylo = Math.max(0, y0 - pd), yhi = y1 + pd;
  const Y = v => PPAD.t + (1 - (v - ylo) / (yhi - ylo)) * (PH - PPAD.t - PPAD.b);
  const bw = Math.max(.6, step * .72);
  let s = `<svg viewBox="0 0 ${PW} ${PH}" id="psvg">`;
  // 网格
  for (let t = 0; t <= 4; t++) {
    const v = ylo + (yhi - ylo) * t / 4;
    s += `<line x1="${PPAD.l}" x2="${PW-PPAD.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="#ece7db"/>
      <text x="${PPAD.l-6}" y="${Y(v)+3.5}" font-size="11" fill="#a9a294" text-anchor="end">${v.toFixed(v<20?2:1)}</text>`;
  }
  // 蜡烛
  bars.forEach((b, i) => {
    if (!b) return;
    const x = X(i), up = b[3] >= b[0], col = up ? '#b02a1f' : '#1c6b4a';
    s += `<line x1="${x}" x2="${x}" y1="${Y(b[1])}" y2="${Y(b[2])}" stroke="${col}" stroke-width=".7"/>`;
    const yt = Y(Math.max(b[0], b[3])), yb = Y(Math.min(b[0], b[3]));
    s += `<rect x="${x-bw/2}" y="${yt}" width="${bw}" height="${Math.max(.7, yb-yt)}" fill="${col}"/>`;
  });
  // 选区
  const xa = X(SEL.i0) - step/2, xb = X(SEL.i1) + step/2;
  s += `<rect id="selrect" x="${xa}" y="${PPAD.t}" width="${Math.max(1, xb-xa)}" height="${PH-PPAD.t-PPAD.b}"
     fill="#2f5d8a" opacity="0.13"/>`;
  s += `<line id="sell" x1="${xa}" x2="${xa}" y1="${PPAD.t}" y2="${PH-PPAD.b}" stroke="#2f5d8a" stroke-width="1.2"/>`;
  s += `<line id="selr" x1="${xb}" x2="${xb}" y1="${PPAD.t}" y2="${PH-PPAD.b}" stroke="#2f5d8a" stroke-width="1.2"/>`;
  // 日期
  [0, Math.floor(T/2), T-1].forEach(i => {
    const an = i === 0 ? 'start' : (i === T - 1 ? 'end' : 'middle');
    s += `<text x="${X(i)}" y="${PH-6}" font-size="11" fill="#a9a294" text-anchor="${an}">${(OV.dates[i]||'')}</text>`;
  });
  // 事件层
  s += `<rect id="hit" x="${PPAD.l}" y="${PPAD.t}" width="${PW-PPAD.l-PPAD.r}" height="${PH-PPAD.t-PPAD.b}" fill="transparent" style="cursor:crosshair"/>`;
  s += `</svg>`;
  $('#picker').innerHTML = s;
  updateSelInfo();
  bindPicker();
}
function updateSelInfo() {
  const a = OV.dates[SEL.i0], b = OV.dates[SEL.i1];
  const n = SEL.i1 - SEL.i0 + 1;
  // 只有"默认选区（最后一根往前 N 根）"才是自动选的实测最优长度；
  // 用户拖过之后就必须照实说，否则他会以为这是算法推荐的区间。
  const defN = Math.min(OV.tmplLen || DEFLEN[PERIOD], OV.T);
  const isAuto = (SEL.i1 === OV.T - 1) && (n === defN);
  const head = isAuto
    ? `已自动选取最近 <b>${n}</b> ${OV.unit}（实测最优比对长度）`
    : `你手动选了 <b>${n}</b> ${OV.unit}`;
  $('#selinfo').innerHTML = `${head}：
    <b>${a} ~ ${b}</b>
    <span>· 想比对别的区间，在图上左右拖动即可改选</span>`;
}
function idxAt(clientX) {
  const svg = document.getElementById('psvg');
  if (!svg) return 0;
  const r = svg.getBoundingClientRect();
  const x = (clientX - r.left) / r.width * PW;
  const {T, step} = pickerGeom();
  let i = Math.round((x - PPAD.l) / step - .5);
  return Math.max(0, Math.min(T - 1, i));
}
function bindPicker() {
  const hit = document.getElementById('hit');
  if (!hit) return;
  hit.addEventListener('mousedown', e => {
    dragging = true; dragFrom = idxAt(e.clientX);
    SEL = {i0: dragFrom, i1: dragFrom};
    paintSel();
  });
}
window.addEventListener('mousemove', e => {
  if (!dragging) return;
  const i = idxAt(e.clientX);
  SEL = {i0: Math.min(dragFrom, i), i1: Math.max(dragFrom, i)};
  paintSel();
});
window.addEventListener('mouseup', e => {
  if (!dragging) return;
  dragging = false;
  if (SEL.i1 - SEL.i0 + 1 < 3) {
    const n = Math.min(OV.tmplLen || DEFLEN[PERIOD], OV.T);
    SEL = {i0: OV.T - n, i1: OV.T - 1};
    drawPicker();
    return;
  }
  analyze();
});
function paintSel() {
  const {step, X} = pickerGeom();
  const xa = X(SEL.i0) - step/2, xb = X(SEL.i1) + step/2;
  const rx = document.getElementById('selrect'), l = document.getElementById('sell'), r = document.getElementById('selr');
  if (!rx) return;
  rx.setAttribute('x', xa); rx.setAttribute('width', Math.max(1, xb - xa));
  l.setAttribute('x1', xa); l.setAttribute('x2', xa);
  r.setAttribute('x1', xb); r.setAttribute('x2', xb);
  updateSelInfo();
}

// ---------- 分析 ----------
async function analyze() {
  if (!OV || !CUR) return;
  // 同 loadOverview：把"这次请求属于哪个股票/周期/选区"记下来，回来时对不上就丢弃。
  // 以前没有这个判断，切股票后旧响应会直接 render() 覆盖新报告（报头是 A、图是 B）。
  const myCode = CUR.code, myPeriod = PERIOD;
  $('#result').innerHTML = '<div class="idle">正在全市场比对这段形态…</div>';
  const pickBox = document.getElementById('pickerwrap');
  if (pickBox) {
    pickBox.classList.add('loading');
    let sp = pickBox.querySelector('.chload');
    if (!sp) { sp = document.createElement('div'); sp.className = 'chload'; pickBox.appendChild(sp); }
    sp.innerHTML = '<div class="ring"></div><div class="t">正在全市场比对这段形态…</div>';
  }
  try {
    const i0 = OV.offset + SEL.i0, i1 = OV.offset + SEL.i1;
    const r = await fetch(`/api/analog?period=${myPeriod}&code=${myCode}&i0=${i0}&i1=${i1}&thr=${THR}&wmode=${WMODE}`);
    const j = await r.json();
    if (j.error) throw new Error(j.error);
    if (!CUR || myCode !== CUR.code || myPeriod !== PERIOD) return;
    render(j);
    const sp = document.querySelector('#pickerwrap .chload');
    if (sp) sp.remove();
    if (pickBox) pickBox.classList.remove('loading');
  } catch (err) {
    const sp = document.querySelector('#pickerwrap .chload');
    if (sp) sp.remove();
    if (pickBox) pickBox.classList.remove('loading');
    if (!CUR || myCode !== CUR.code || myPeriod !== PERIOD) return;
    $('#result').innerHTML = `<div class="err">${err.message}</div>`;
  }
}
function render(d) {
  const t = d.target, u = d.unit;
  // 每次出新报告都要把"看图模式"复位：SCENIDX 是全局的，
  // 不复位就会出现"图例写着零漂移波动带、图上画的是情景路径"（因为新报告没有 band）。
  SCENIDX = SCEN0;
  if (!d.total) {
    $('#result').innerHTML = `<div class="err">这段形态在全市场历史里找不到足够相似的片段（可能太独特，或区间太短、太长）。换一段长度不同的区间再试。</div>`;
    return;
  }
  // 版面：报头 → 结论条 →（左图 + 右栏：三个数字 / 多周期）→ 三个折叠区
  $('#result').innerHTML = `
    ${(t.later && t.gap < d.horizon) ? `<div class="tipbox">该股在所选区间之后只剩 <b>${t.gap} ${u}</b> 的交易数据，
      灰虚线只画到那里。</div>` : ''}

    <div class="rep-head">
      <b>${t.name}</b><span class="code">${t.code.slice(2)}</span>
      <span class="meta">截至 ${t.end}　区间末价 <b class="px">${t.price}</b></span>
      <span class="w">看未来 <select id="v2w">${
        (V2W[PERIOD]||[26]).map(w=>`<option value="${w}"${w===d.mainW?' selected':''}>${w} ${u}</option>`).join('')
      }</select></span>
    </div>

    <div class="verdict">
      <div class="vline1">
        <span id="tpbadge" class="sig">模型倾向 计算中…</span>
        <span id="oneline" class="oneline"></span>
      </div>
      <div class="vline2">
        <span id="tpcap" class="vcap">正在载入未来路径…</span>
      </div>
    </div>

    <div class="rp-grid">
      <div class="rp-main">
        <div id="chart1"></div>
        <div class="legend" id="legend">${legendHTML(t)}</div>
        <div class="strband">
          <div class="rep-sub">同行业强弱 · 量价+财务+事件</div>
          <div id="strside"><div class="idle">正在算强弱分位…</div></div>
        </div>
      </div>
      <aside class="rp-side">
        <div class="rep-sub">风险与状态</div>
        <div id="v2side" class="kpis"><div class="idle">正在算…</div></div>
        <div id="mtfbar" class="mtf"></div>
      </aside>
    </div>

    <div class="folds">
      <details class="rep-fold"><summary><span>历史相似片段</span><em>当时之后真的怎么走</em></summary>
        <div id="stagebar" class="stagebar"></div>
        <div id="v2cases"></div>
      </details>

      <details class="rep-fold"><summary><span>回放与误差追踪</span><em>检验准不准</em></summary>
        <div class="rprow">回看<select id="rpback">
          <option value="4">4 期前</option><option value="8">8 期前</option>
          <option value="13" selected>13 期前</option><option value="26">26 期前</option>
          <option value="52">52 期前</option></select></div>
        <div id="rpchart"><div class="idle">正在回放…</div></div>
        <div id="trackstat" class="rpstat"></div>
      </details>

      <details class="rep-fold"><summary><span>这些数字靠不靠谱</span><em>依据与口径</em></summary>
        <div id="v2detail"><div class="idle">正在算…</div></div>
      </details>
    </div>

    <p class="rep-foot">只作研究参考 · 不给目标价、不给上涨概率　|　${
      PERIOD === 'd' ? '日线' : (PERIOD === 'm' ? '月线' : '周线')
    } · 比对长度 ${t.L} ${u} · 候选片段 ${d.total || 0} 段 / 去重后 ${d.effN || 0} 段 · 数据截至 ${t.end}</p>`;
  d.scenIdx = SCENIDX;
  bindLegend();
  const tog = document.getElementById('lgscenToggle');
  if (tog) tog.onclick = () => selectScen(SCENIDX + 1);
  const rpback = document.getElementById('rpback');
  if (rpback) rpback.onchange = () => loadReplay();
  REND = d;
  // 紫线 / 区间 / 回放的期限 = 顶部「看未来 N 期」下拉框的档位（mainW），
  // **不是** `d.horizon`（那是比对推演图的长度＝模板长度×1，还会被可用历史压到 ≥10）。
  // 以前两者不一致：下拉框写「3 月」而紫线按 dz 画，长区间时 dz 被压成 10 却仍短，
  // 用户看到的就是"预测出来的时间很短"（华利集团月线，选 2021-04 至今）。
  REND.horizon = (V2W[PERIOD] || []).includes(d.mainW)
    ? d.mainW : (V2W[PERIOD] || [13])[0];
  drawMain($('#chart1'), d);
  $('#v2w').onchange = () => { loadV2(); if (REND) { REND.horizon = +$('#v2w').value; delete REND.trendpath; delete REND.band; loadTrendPath(); } };
  loadV2();
  loadTrendPath();
}

// ---------- 数字滚动（风险卡） ----------
function countUp(el) {
  if (!el || el.dataset.counted) return;
  const txt = el.textContent.trim();
  const m = txt.match(/^([+\-]?)(\d+(?:\.\d+)?)(.*)$/);
  if (!m) return;
  const sign = m[1], target = parseFloat(m[2]), tail = m[3];
  if (!isFinite(target) || target === 0) return;
  el.dataset.counted = '1';
  const t0 = performance.now(), dur = 520;
  const step = now => {
    const k = Math.min(1, (now - t0) / dur);
    const e = 1 - Math.pow(1 - k, 3);              // ease-out
    el.textContent = sign + (target * e).toFixed(tail ? 1 : Math.max(0, (m[2].split('.')[1] || '').length)) + tail;
    if (k < 1) requestAnimationFrame(step);
    else el.textContent = txt;
  };
  requestAnimationFrame(step);
}

// ---------- 图上的加载遮罩 ----------
function showChartLoad(msg) {
  const host = document.getElementById('chart1');
  if (!host) return;
  let el = host.querySelector('.chload');
  if (!el) {
    el = document.createElement('div');
    el.className = 'chload';
    host.appendChild(el);
  }
  el.innerHTML = `<div class="ring"></div><div class="t">${msg || '计算中…'}</div>`;
  host.classList.add('loading');
}
function hideChartLoad() {
  document.querySelectorAll('#chart1 .chload, .rep-main .chload').forEach(el => el.remove());
  const c1 = document.getElementById('chart1');
  if (c1) c1.classList.remove('loading');
}

// ---------- 趋势模型路径（紫色线）----------
let REND = null;

// false = 现在的模型路径（趋势模型给节点 + 残差块重抽样造波动）
// 融合区间**常显**（2026-12 用户要求："放一块，不用按钮切换"）：
// 主图永远同时画「紫线（形态中心）」+「80% 区间带」，不再有开关。
// 数据来自 /api/trend/band?mode=fuse（取不到时退 mode=shape，再退零漂移带）。
const BANDMODE = true;

function legendHTML(t) {
  const real = (t && t.later && (t.real || []).some(b => b))
    ? '<span><i style="background:#4a463c"></i>真实后续</span>' : '';
  // 图例里的日期：同年只写「12-04」，跨年写全「2026-12-31」；旧格式（2026W49）原样
  const refY = String(((REND && REND.trendpath && REND.trendpath.as_of)
    || (REND && REND.band && REND.band.as_of) || '')).slice(0, 4);
  const shortD = (v) => {
    const tx = String(v || '');
    const m = tx.match(/^(\d{4})-(\d{2})-(\d{2})$/);
    if (!m) return tx;
    return (refY && m[1] === refY) ? `${m[2]}-${m[3]}` : tx;
  };
  if (BANDMODE) {
    const b = REND && REND.band;
    const fuse = b && b.mode === 'fuse';
    const shape = b && b.mode === 'shape';
    const sp = scenPaths(REND && REND.trendpath);
    const si = Math.max(0, Math.min(sp.length - 1, SCENIDX | 0));
    const cnm = (si > 0 && sp[si]) ? `紫线＝${sp[si].name}`
      : (fuse ? '紫线（形态中心）'
        : (shape ? '紫线（形态中心·D4）' : '中心（零漂移）'));
    return `<span class="lgmode">画法：${(fuse || shape) ? '紫线 + 区间' : '中心 + 区间'}</span>
      <span><i style="background:#6b3fa0"></i><b>${cnm}</b></span>
      <span><i style="background:#c9bcd8"></i>${(b && b.level_pct) || 80}% 区间（σ·√k 标定）</span>
      <span class="lgwrap"><i style="background:#cbbfe0"></i>其他可能${
        [1, 2, 3].map(i => `<button type="button" class="scenchip${SCENIDX === i ? ' on' : ''}" data-scen="${i}">可能 ${i}</button>`).join('')
      }<button type="button" class="lgbtn" id="lgscenToggle">换一条 ↻</button></span>${real}`;
  }
  const baseNm = (() => {
    try {
      const sp = scenPaths(REND && REND.trendpath);
      return (sp && sp[0] && sp[0].name) || '代表性情景';
    } catch (e) { return '代表性情景'; }
  })();
  const tp0 = (REND && REND.trendpath) || null;
  const SIM0 = (tp0 && tp0.sim) ? tp0.sim : null;

  // 图例必须跟着**实际画法**走：以前不管有没有情景路径，都把
  // 「昨天的路径 / 今天的重预测」列出来，于是"节点插值 + 市场条件情景"那张图上，
  // 深绿的条件情景虚线会被误认为"昨天的路径"。
  const modeChip = SIM0
    ? `<span class="lgmode">画法：紫线 + 区间</span>`
    : `<span class="lgmode">画法：节点插值（该时点没有可用情景）</span>`;

  if (!SIM0) {
    return `${modeChip}
      <span><i style="background:#6b3fa0"></i><b id="lgsimname">${baseNm}</b></span>
      ${(tp0 && tp0.band) ? '<span><i style="background:#e6dbf0"></i>检验过的波动范围</span>' : ''}
      ${real}`;
  }

  // 「昨天的路径」已从图上移除（2026-12，用户要求）：它和主路径常常差 40% 以上，
  // 画在一起既占空间又容易被误读成"坐标没对齐"。roll 数据仍留在接口里供评估。
  return `${modeChip}
    <span><i style="background:#6b3fa0"></i><b id="lgsimname">${baseNm}</b>（点线可切换）</span>
    <span class="lgwrap"><i style="background:#cbbfe0"></i>其他可能${
      [1, 2, 3].map(i => `<button type="button" class="scenchip${SCENIDX === i ? ' on' : ''}" data-scen="${i}">可能 ${i}</button>`).join('')
    }<button type="button" class="lgbtn" id="lgscenToggle">换一条 ↻</button></span>
    ${real}`;
}

// 区间带**常显**：不再有开关。这里只负责按当前股票/周期/档位取一次数据。
// silent=true 时只把数据放进 REND.band、**不自己重画**——给 loadTrendPath 用：
// 那里要"先取区间、再一次性画"，否则会先画出单条紫线、两三秒后才跳成"紫线+区间"（闪动）。
async function ensureBand(silent) {
  if (!REND || !OV || !CUR) return;
  if (REND.band && REND.band.as_of_index === (OV.offset + SEL.i1)
      && REND.band.horizon === REND.horizon) return;
  const myRend = REND, myCode = CUR.code, myPeriod = PERIOD;
  const i1 = OV.offset + SEL.i1, H = REND.horizon;
  let j = null;
  try {
    // 页面口径 = **F1 融合**（`mode=fuse`：校准中心水平 + 现有紫线的形态，幅度按 |MDD| 重新标定）。
    // 说明：V3.49 的严格样本外重测显示 F1 在四个档位都比 A（现有紫线）更差、也比 D4 差，
    // 但用户明确选择页面显示 F1，所以这里以 fuse 为主口径；取不到退 D4（`mode=shape`），
    // 再取不到退零漂移带。数值上的好坏见 README 版本表 V3.49 / V3.50.3。
    const r = await fetch(`/api/trend/band?period=${myPeriod}&code=${myCode}` +
                          `&horizon=${H}&as_of_index=${i1}&mode=fuse&level=0.6`);
    if (r.ok) { j = await r.json(); if (j && j.error) j = null; }
    if (!j) {
      const r2 = await fetch(`/api/trend/band?period=${myPeriod}&code=${myCode}` +
                             `&horizon=${H}&as_of_index=${i1}&mode=shape&level=0.6`);
      if (r2.ok) { j = await r2.json(); if (j && j.error) j = null; }
    }
    if (!j) {
      const r3 = await fetch(`/api/trend/band?period=${myPeriod}&code=${myCode}` +
                             `&horizon=${H}&as_of_index=${i1}`);
      if (r3.ok) { j = await r3.json(); if (j && j.error) j = null; }
    }
  } catch (e) {
    return;                                  // 取不到就不画带，不影响紫线
  }
  if (REND !== myRend || myPeriod !== PERIOD || !j) return;
  REND.band = j;
  if (silent) return;                        // 调用方自己会画
  drawMain(document.getElementById('chart1'), REND);
  bindScenClicks();
  refreshLegend();
  paintSimCaption();
}

function bindLegend() {
  const cyc = document.getElementById('lgscenToggle');
  if (cyc) cyc.onclick = () => selectScen(SCENIDX + 1);
  document.querySelectorAll('#legend .scenchip').forEach(b => {
    b.onclick = () => selectScen(+b.dataset.scen);
  });
}

// 选中情景 / 切模式后重画图例（顺便刷新哪个小按钮是亮的）
function refreshLegend() {
  const lg = document.getElementById('legend');
  if (lg) lg.innerHTML = legendHTML(REND && REND.target);
  bindLegend();
}

// 情景切换：0 = 代表性情景（融合/medoid），1..3 = 另外 3 种可能
// 调试钩子：URL 带 ?scen=2 时以该情景启动（默认 0），方便核对"换一条"到底有没有换线
const SCEN0 = (() => {
  try {
    const q = new URLSearchParams(location.search).get("scen");
    return q == null ? 0 : Math.max(0, Math.min(3, +q || 0));
  } catch (e) { return 0; }
})();
let SCENIDX = SCEN0;

// 图、图例、说明文字共用这一份路径清单（以前图只画 3 条、标签却按 6 条循环）
function scenPaths(tp) {
  if (!tp || !tp.sim) return [];
  // 主路径 = **条件中心**（sim.center）。V3.25 起后端给出 center：
  // 实测三种候选（medoid 8.64pt / 骨架 8.18 / 校准 8.04 / 零漂移 7.99，逐期 MAE 周线 H=26）
  // 说明 medoid 里的随机残差是纯噪声，而"市场腿=0"的架构下最优中心就是平的。
  // 老缓存没有 center 时回退到 medoid，避免接口降级把图带崩。
  // 主紫线 = sim.main（校准中心 + 真实残差形状，终点锚定在中心上）。
  // 回退顺序：main → center（纯直线）→ medoid（老缓存）。
  const hasMain = Array.isArray(tp.sim.main) && tp.sim.main.length > 1;
  const hasCenter = Array.isArray(tp.sim.center) && tp.sim.center.length > 1;
  const main = hasMain ? tp.sim.main
    : (hasCenter ? tp.sim.center : (Array.isArray(tp.sim.medoid) ? tp.sim.medoid : []));
  const mainName = hasMain ? '条件中心 + 情景形状'
    : (hasCenter ? '条件中心' : '代表性情景');
  if (main.length < 2) return [];         // 没有主路径就别返回半成品，否则下游取 [0].price 会抛错
  return [{ name: mainName, arr: main }]
    .concat((tp.sim.scenarios || []).slice(0, 3)
      .filter(sc => Array.isArray(sc) && sc.length > 1)
      .map((sc, i) => ({ name: '可能 ' + (i + 1), arr: sc })));
}

function paintSimCaption() {
  const cap = document.getElementById('tpcap');
  if (!cap) return;
  if (BANDMODE && REND && REND.band) {
    const b = REND.band, last = b.points[b.points.length - 1];
    const shape = (b.mode === 'shape');
    const fuse = (b.mode === 'fuse');
    // 区间端点百分比要按**当前画出来的那条**算：切到 可能1/2/3 时区间整体挪到那条情景上，
    // 所以 hi/lo 的相对幅度不变、绝对价位跟着变（与图上标注保持一致）。
    const midRef = (last.mid != null && last.mid > 0) ? last.mid : b.price;
    let endPx = midRef;
    if (fuse || shape) {          // 两种画法的带都会跟着所选情景整体平移（V3.47 的规则）
      const sp0 = scenPaths(REND && REND.trendpath);
      const si0 = Math.max(0, Math.min(sp0.length - 1, SCENIDX | 0));
      const arr0 = (si0 > 0 && sp0[si0] && sp0[si0].arr) ? sp0[si0].arr : null;
      if (arr0 && arr0.length) endPx = arr0[arr0.length - 1].price;
    }
    const hiRel = (last.hi / midRef) * endPx;
    const loRel = (last.lo / midRef) * endPx;
    const _sp = (v) => (v >= 0 ? '+' : '') + v.toFixed(0) + '%';
    const bandTxt = `（名义 ${b.level_pct || 80}%，σ=${b.sigma_pct}%，${b.horizon} 期后约 `
      + `${_sp((loRel / b.price - 1) * 100)} ~ ${_sp((hiRel / b.price - 1) * 100)}）`;
    if (fuse) {
      const sp = scenPaths(REND && REND.trendpath);
      const si = Math.max(0, Math.min(sp.length - 1, SCENIDX | 0));
      const sName = (si > 0 && sp[si]) ? sp[si].name : '紫线（校准中心 + 形态）';
      cap.innerHTML = `正在看：<b>${sName}</b>＋<b>${b.level_pct || 80}% 区间</b>` + bandTxt
        + (si > 0
          ? `　<span style="color:#b03a3a">紫线与区间都跟着「${sName}」走；淡色细线是另外几种可能</span>`
          : `　<span style="color:#b03a3a">形态幅度按 |MDD| 标定（缩放 ×${b.shape_scale || 1}）；`
            + `中心那条线不含方向信息</span>`);
    } else if (shape) {
      // D4 口径（V3.49 结论后成为页面默认）：水平仍是零漂移，起伏来自"状态序列最像的历史片段"，
      // 幅度按 |MDD|≈k·σ·√H 反解标定。四档位 × 三折重测里，它在形态类方法中误差最小。
      const spS = scenPaths(REND && REND.trendpath);
      const siS = Math.max(0, Math.min(spS.length - 1, SCENIDX | 0));
      cap.innerHTML = `正在看：<b>形态中心（D4：零漂移＋状态检索形态）</b>＋<b>区间</b>`
        + bandTxt
        + (siS > 0
          ? `　<span style="color:#b03a3a">紫线与区间都跟着「${spS[siS].name}」走；中心那条线不含方向信息</span>`
          : `　<span style="color:#b03a3a">中心那条线不含方向信息；区间只回答"能晃多宽、最坏跌多深"</span>`);
    } else {
      cap.innerHTML = `正在看：<b>零漂移中心</b>（假设不涨不跌，${b.price}）＋<b>波动范围</b>`
        + bandTxt
        + `　<span style="color:#b03a3a">这不是方向预测，只回答"能晃多宽"</span>`;
    }
    if (b.level_measured_cov_pct != null) {
      cap.innerHTML += `<div style="margin-top:3px;font-size:11.5px;color:#5b574d">`
        + `该档位实测：名义 ${b.level_pct || 80}% 的带，样本外实际覆盖了 `
        + `${b.level_measured_cov_pct}% 的路径（名义越低带越窄、漏得越多，两者一一对应）</div>`;
    }
    if ((shape || fuse) && b.n_cand) {
      cap.innerHTML += `<div style="margin-top:3px;font-size:11.5px;color:#5b574d">`
        + `形态取自 ${b.n_cand} 段状态序列最像的历史片段（幅度按 |MDD|≈${b.k_mdd}·σ·√H 标定）</div>`;
    }
    // 标称 80% ≠ 实测可靠程度：把该档位的样本外真实覆盖率摆出来
    if (b.measured_cov_pct != null) {
      cap.innerHTML += `<div style="margin-top:3px;font-size:11.5px;color:#5b574d">`
        + `该档位实测：${b.coverage_note || ('样本外覆盖率 ' + b.measured_cov_pct + '%')}</div>`;
    }
    return;
  }
  const tp = (REND && REND.trendpath) || null;
  if (!tp || !tp.sim) return;
  const paths = scenPaths(tp);
  if (!paths.length) return;
  const i = Math.max(0, Math.min(paths.length - 1, SCENIDX));
  const arr = paths[i].arr, a0 = arr[0].price, a1 = arr[arr.length - 1].price;
  const chg = (a1 / a0 - 1) * 100;
  // 第一项图例永远指主路径本身（选别的情景会体现在小按钮高亮和下面那句话里）
  const nm = document.getElementById('lgsimname');
  if (nm) nm.textContent = paths[0].name;
  // 「昨天的路径」已从图上移除（2026-12），这里不再为它写说明文字。
  // roll 数据仍在 /api/trend/path 里，供评估脚本读取。
  cap.innerHTML = `正在看：<b>${paths[i].name}</b>（终点 ${a1.toFixed(2)}，${chg > 0 ? '+' : ''}${chg.toFixed(1)}%）`
    + `　<span style="color:#b03a3a">是"可能的样子"，不是预测</span>`;
  // 把 500 条模拟路径的**分布**摆出来：medoid 只是最中间的那条代表性路径，
  // 不是"概率最高的走势"。这里给终点分位与上涨占比，并明确标注不是校准概率。
  const dist = tp.sim && tp.sim.dist;
  if (dist) {
    cap.innerHTML += `<div style="margin-top:3px;font-size:11.5px;color:#5b574d">`
      + `${dist.n_paths} 条模拟路径的终点分布：`
      + `P10 ${dist.end_p10 > 0 ? '+' : ''}${dist.end_p10}%　`
      + `P50 ${dist.end_p50 > 0 ? '+' : ''}${dist.end_p50}%　`
      + `P90 ${dist.end_p90 > 0 ? '+' : ''}${dist.end_p90}%　`
      + `其中 ${dist.up_share}% 的路径终点高于起点`
      + `　<span style="color:#b03a3a">情景分布，未做频率校准</span></div>`;
  }
  // 紫线是**超额**路径（模型学的是个股相对全市场），必须写清楚，否则会被当成目标价
  if (tp.sim && tp.sim.return_basis === 'excess_over_market') {
    const ml = tp.sim.market_leg || {};
    cap.innerHTML += `<div style="margin-top:2px;font-size:11.5px;color:#5b574d">`
      + `口径：相对大盘的超额收益（等价于假设大盘不涨不跌）。`
      + (ml.reason ? `市场整体那条腿：${ml.reason}` : '市场整体那条腿没有通过独立样本外验收，暂不加回。')
      + `</div>`;
  }
  // 图例里的名字与日期依赖 trendpath（模板里先渲染过一次时还没有），这里补一次
  refreshLegend();
}

function bindScenClicks() {
  document.querySelectorAll('#chart1 path[data-scen]').forEach(p => {
    p.style.cursor = 'pointer';
    p.onclick = () => selectScen(+p.dataset.scen);
  });
}

function selectScen(i) {
  const tp = (REND && REND.trendpath) || null;
  const n = scenPaths(tp).length;
  if (!n) return;
  SCENIDX = ((i % n) + n) % n;
  REND.scenIdx = SCENIDX;
  drawMain(document.getElementById('chart1'), REND);
  bindScenClicks();
  refreshLegend();
  paintSimCaption();
}

async function loadTrendPath() {
  if (!REND || !OV || !CUR) return;
  const H = REND.horizon;
  const i1 = OV.offset + SEL.i1;
  // 请求序号：日线一次要 20~60 秒，期间用户很可能已经切了股票/周期。
  // 以前 await 回来直接写全局 REND.trendpath，于是 A 股的紫线被画到 B 股的 K 线上
  // （纵轴被 A 的价格撑开，B 的 K 线压成一条线）。
  const myCode = CUR.code, myPeriod = PERIOD, myRend = REND;
  const cap = document.getElementById('tpcap');
  const badge = document.getElementById('tpbadge');
  if (cap) cap.innerHTML = '正在计算趋势模型路径…';
  const est = REND.unit === '天' ? '约 20~60 秒' : (REND.unit === '月' ? '约 10 秒' : '约 10~35 秒');
  showChartLoad(`趋势模型与区间计算中…<br><b>进入该档位会现算一次（${est}，含区间标定），算完就缓存，切换档位/换股秒开</b>`);
  try {
    const r = await fetch(`/api/trend/path?period=${myPeriod}&code=${myCode}&horizon=${H}&as_of_index=${i1}`);
    const j = await r.json();
    if (j.error) throw new Error(j.error);
    if (!CUR || myCode !== CUR.code || myPeriod !== PERIOD || REND !== myRend) {
      hideChartLoad(); return;                  // 已经切走了，丢弃这次响应
    }
    REND.trendpath = j;
    // 先把区间拿到，再一次性画：否则会先出现"单条紫线"，两三秒后跳成"紫线+区间"（闪动）。
    // 初次请求区间要现算（周线约 2~3 秒），这段时间继续显示"趋势模型计算中…"的加载层。
    await ensureBand(true);
    if (!CUR || myCode !== CUR.code || myPeriod !== PERIOD || REND !== myRend) {
      hideChartLoad(); return;
    }
    hideChartLoad();
    drawMain($('#chart1'), REND);
    bindScenClicks();
    refreshLegend();
    paintSimCaption();
    if (badge) {
      const s = j.state_proba || {};
      const Vs = (j.validation || {});
      // ic_mean 越高越好 → 用 strong（绿）；以前条件与配色写反了
      const hcls = (Vs.ic_mean != null && Vs.ic_mean > 0.08) ? 'sig-strong' : 'sig-mid';
      if (j.trend_state && j.state_proba) {
        badge.innerHTML = `模型倾向 <b>${j.trend_state}</b>（上涨 ${((s['上涨']||0)*100).toFixed(0)}% · `
          + `横着走 ${((s['震荡']||0)*100).toFixed(0)}% · 下跌 ${((s['下跌']||0)*100).toFixed(0)}%）`
          + (Vs.ic_mean != null ? `　<span class="sig ${hcls}">排序准确度 ${Vs.ic_mean.toFixed(2)}</span>` : '');
      } else {
        // 后端在"该时点没有可用的因果分类器"时明确返回 null（不编造）。
        // 以前 `||0` 会把"没有"渲染成"上涨 0% / 横着走 0% / 下跌 0%"。
        badge.innerHTML = `<span class="sig sig-mid">趋势状态：该时点算不出来</span>`
          + `<span class="v2note">（早于第一个样本外折，或该股历史太短；不编造概率）</span>`
          + (Vs.ic_mean != null ? `　<span class="sig ${hcls}">排序准确度 ${Vs.ic_mean.toFixed(2)}</span>` : '');
      }
    }
    // 图例里的"检验过的波动范围"由 legendHTML 自己按"画不画得出"决定（见那里的注释），
    // 以前在这里把 #lgband 打开、紧接着 refreshLegend 又把 display:none 盖回去，等于永远不显示。
    if (LASTV2) { const dt2 = document.getElementById('v2detail'); if (dt2) dt2.innerHTML = v2detail(LASTV2); }
    const ol = document.getElementById('oneline');
    if (ol) {
      const st = j.stage, mt = j.mtf;
      const a = [];
      if (st) a.push(st.label);
      if (mt && mt.verdict) a.push(mt.verdict);
      // 继承已退出生成链路（只作评估/对照），结论条里不再出现"按 X% 继承"
      ol.textContent = a.join(' · ');
    }
    const sb = document.getElementById('stagebar');
    if (sb) {
      const st = j.stage;
      if (!st) { sb.innerHTML = ''; }
      else {
        const updown = (up, down, hi, lo) => up ? hi : (down ? lo : '—');
        const chips = [
          `趋势阶段 <b>${st.label}</b>`,
          `高点${updown(st.hh, st.lh, '抬高', '降低')}·低点${updown(st.hl, st.ll, '抬高', '降低')}`,
          `区间位置 <b>${st.pos120}%</b>`,
          st.false_break ? '疑似假突破' : ''
        ].filter(Boolean);
        sb.innerHTML = chips.map(c =>
          `<span class="chip${c === '疑似假突破' ? ' warn' : ''}">${c}</span>`).join('');
      }
    }
    const mb = document.getElementById('mtfbar');
    if (mb) {
      const m = j.mtf;
      if (!m || !m.items) { mb.innerHTML = ''; }
      else {
        const COL = { '上涨': '#b02a1f', '下跌': '#1c6b4a', '震荡': '#8a8375' };
        const ARR = { '上涨': '↗', '下跌': '↘', '震荡': '→' };
        mb.innerHTML = m.items.map(it => `
          <div class="mtfcard">
            <div class="h">${it.label} · ${it.bars} ${REND.unit}</div>
            <div class="t" style="color:${COL[it.trend]}">${ARR[it.trend]} ${it.trend}</div>
            <div class="n">${it.ret_pct > 0 ? '+' : ''}${it.ret_pct}%　位置 ${it.pos_pct}%</div>
            <div class="bar"><i style="left:0;width:${Math.max(2, Math.min(100, it.pos_pct))}%"></i></div>
          </div>`).join('')
          + `<p class="mtfv">${m.verdict}</p>`;
      }
    }
    paintSimCaption();
    bindScenClicks();
    loadReplay();
    loadTrack();
  } catch (e) {
    hideChartLoad();
    if (!CUR || myCode !== CUR.code || myPeriod !== PERIOD) return;
    if (cap) cap.innerHTML = `左：你选的 ${REND.target.L} ${REND.unit}真实K线　右：趋势模型路径不可用`
      + `（${e.message}）`;
    // 失败时也要把下面两个折叠区推进到"有结果"的状态，否则它们永远停在"正在回放…"
    loadReplay();
    loadTrack();
  }
}

// ---------- 历史预测回放 ----------
function drawReplay(box, r) {
  const pred = r.pred || [], act = r.actual || [];
  if (pred.length < 2) { box.innerHTML = '<div class="idle">没有回放数据</div>'; return; }
  const W = 1240, HH = 240, pad = {l: 54, r: 16, t: 12, b: 26};
  const xmax = Math.max(...pred.map(q => q.step)), ys = pred.concat(act).map(q => q.price);
  const y0 = Math.min(...ys), y1 = Math.max(...ys), pd2 = (y1 - y0) * .1 || 1;
  const X = v => scale(v, [0, xmax], [pad.l, W - pad.r]);
  const Y = v => scale(v, [y0 - pd2, y1 + pd2], [HH - pad.b, pad.t]);
  let svg = `<svg viewBox="0 0 ${W} ${HH}">`;
  for (let t = 0; t <= 4; t++) {
    // Y 的值域是 [y0-pd2, y1+pd2]，跨度 = (y1-y0)+2*pd2。这里原来写成 +2*pd2 再加一次，
    // 等于按 (y1-y0)+3*pd2 等分：t=4 时 v = y1+2*pd2，落在值域之外，顶线连同刻度被画到框外。
    const v = (y0 - pd2) + (y1 + pd2 - (y0 - pd2)) * t / 4;
    svg += `<line x1="${pad.l}" x2="${W - pad.r}" y1="${Y(v)}" y2="${Y(v)}"
      stroke="#f0ebdf"/><text x="${pad.l - 8}" y="${Y(v) + 3.5}" font-size="10" fill="#a9a294"
      text-anchor="end">${v.toFixed(1)}</text>`;
  }
  const amap = {}; act.forEach(q => amap[q.step] = q.price);
  const both = pred.filter(q => amap[q.step] != null);
  if (both.length > 1) {
    let d = `M ${X(both[0].step)} ${Y(both[0].price)}`;
    both.forEach(q => d += ` L ${X(q.step)} ${Y(amap[q.step])}`);
    let back = ` L ${X(both[both.length-1].step)} ${Y(both[both.length-1].price)}`;
    for (let i = both.length - 1; i >= 0; i--) back += ` L ${X(both[i].step)} ${Y(both[i].price)}`;
    svg += `<path d="${d}${back}" fill="#6b3fa0" opacity=".08"/>`;
  }
  let dp = `M ${X(pred[0].step)} ${Y(pred[0].price)}`;
  pred.forEach(q => dp += ` L ${X(q.step)} ${Y(q.price)}`);
  svg += `<path d="${dp}" fill="none" stroke="#6b3fa0" stroke-width="2.4"/>`;
  if (act.length > 1) {
    let da = `M ${X(act[0].step)} ${Y(act[0].price)}`;
    act.forEach(q => da += ` L ${X(q.step)} ${Y(q.price)}`);
    svg += `<path d="${da}" fill="none" stroke="#3c3931" stroke-width="2"/>`;
  }
  [[pred, '#6b3fa0'], [act, '#3c3931']].forEach(([arr, col]) => {
    const q = arr[arr.length - 1];
    if (q) svg += `<circle cx="${X(q.step)}" cy="${Y(q.price)}" r="3" fill="${col}"><title>${q.price}</title></circle>`;
  });
  const hEff = (r.horizon_effective != null) ? r.horizon_effective : r.H;
  svg += `<text x="${pad.l}" y="${HH - 8}" font-size="10.5" fill="#a9a294">回放日 ${r.as_of}（价 ${r.price}） → 往后 ${r.H} 期`
    + (hEff < r.H ? `，实际只走到第 ${hEff} 期` : '') + `</text>`;
  svg += `<text x="${W - pad.r}" y="${HH - 8}" font-size="10.5" fill="#6b3fa0" text-anchor="end">紫线＝当时的预测</text>`;
  svg += `<text x="${W - pad.r}" y="${HH - 20}" font-size="10.5" fill="#3c3931" text-anchor="end">黑线＝后来实际</text>`;
  svg += `</svg>`;
  const m = r.metrics || {};
  const hEff2 = (r.horizon_effective != null) ? r.horizon_effective : r.H;
  const partial = hEff2 < (r.H || 0);
  const chips = [
    `<span class="chip ${m.dir_ok ? 'good' : 'bad'}">方向${m.dir_ok ? '对' : '错'}（预测 ${m.pred_ret_pct}% / 实际 ${m.actual_ret_pct}%）</span>`,
    `<span class="chip">第 ${hEff2} 期终点误差 ${m.end_err_pct}%</span>`,
    `<span class="chip">路径平均误差 ${m.path_mae_pt}%</span>`,
    `<span class="chip">回撤 预测 ${m.mdd_pred_pct}% / 实际 ${m.mdd_actual_pct}%</span>`,
    (partial && act.length < pred.length
      ? `<span class="chip warn">「看未来 ${r.H} 期」但只过去了 ${hEff2} 期：上面几个数都只到第 ${hEff2} 期</span>`
      : ''),
    `<span class="chip">严格因果：${r.model_used || '当时可用的模型'}</span>`,
    (m.zd_path_mae_pt != null
      ? `<span class="chip ${m.mae_skill > 0 ? 'good' : 'bad'}">比「不涨不跌」${m.mae_skill > 0 ? '更准' : '更差'} ${Math.abs((m.mae_skill || 0) * 100).toFixed(1)}%</span>`
      : '')
  ];
  box.innerHTML = svg + `<div class="rpstat">${chips.join('')}</div>`;
}

async function loadReplay() {
  const box = document.getElementById('rpchart');
  const sel = document.getElementById('rpback');
  if (!box || !sel || !CUR) return;
  const myCode = CUR.code, myPeriod = PERIOD;
  const H = (REND && REND.horizon) || 26;
  box.innerHTML = '<div class="idle">正在回放…</div>';
  try {
    const r = await fetch(`/api/trend/replay?period=${myPeriod}&code=${myCode}&back=${sel.value}&horizon=${H}`);
    const j = await r.json();
    if (!box.isConnected) return;                  // 报告已被重绘，别往游离节点里写
    if (j.error) { box.innerHTML = `<div class="idle">回放不可用：${j.error}</div>`; return; }
    drawReplay(box, j);
  } catch (e) {
    if (box.isConnected) box.innerHTML = `<div class="idle">回放失败：${e.message}</div>`;
  }
}

// ---------- 预测误差追踪 ----------
async function loadTrack() {
  const box = document.getElementById('trackstat');
  if (!box) return;
  const myPeriod = PERIOD;
  // 带上正在看的档位：不同 horizon 的难度差极大，混在一起算命中率没有意义
  const myH = (REND && REND.horizon) ? REND.horizon : '';
  try {
    const j = await (await fetch(`/api/trend/track?period=${myPeriod}` +
                                 (myH ? `&horizon=${myH}` : ''))).json();
    if (!box.isConnected) return;
    if (j.error || !j.n) {
      box.innerHTML = `<span class="chip">${j.error || j.note || '还没有记录'}</span>`;
      return;
    }
    const a = j.all || {}, r = j.recent || {};
    const chips = [
      `<span class="chip">已结算 <b>${j.matured}</b> / 记录 ${j.n} 条</span>`,
      a.dir_hit != null ? `<span class="chip ${a.dir_hit >= 55 ? 'good' : (a.dir_hit <= 45 ? 'bad' : '')}">方向命中 ${a.dir_hit}%（抛硬币 50%）</span>` : '',
      a.mae_med != null ? `<span class="chip">路径误差中位 ${a.mae_med}%（占区间末价）</span>` : '',
      (j.roll && j.roll.all && j.roll.all.mae_new != null && j.roll.all.mae_final != null)
        ? `<span class="chip ${(1 - j.roll.all.mae_final / j.roll.all.mae_new) > 0 ? 'good' : 'bad'}">继承（仅评估）${(1 - j.roll.all.mae_final / j.roll.all.mae_new) > 0 ? '更好' : '更差'} ${Math.abs((1 - j.roll.all.mae_final / j.roll.all.mae_new) * 100).toFixed(1)}%</span>`
        : '',
      ...[...(j.health || []), ...((j.roll && j.roll.health) || [])]
        .filter(x => x.level !== 'info')
        .map(x => `<span class="chip ${x.level === 'bad' ? 'bad' : 'warn'}">${x.level === 'bad' ? '⚠ ' : '! '}${x.msg}</span>`)
    ].filter(Boolean);
    box.innerHTML = chips.join('');
  } catch (e) {
    if (box.isConnected) box.innerHTML = `<span class="chip">统计失败：${e.message}</span>`;
  }
}

// ---------- 风险与统计（EWMA + 个股自身历史 + 相似案例展示） ----------
const V2W = {w: [4, 13, 26, 52], d: [5, 20, 60, 120], m: [1, 3, 6, 12, 24]};
const v2f = (x, n = 1) => (x == null || isNaN(x)) ? '—' : (x > 0 ? '+' : '') + Number(x).toFixed(n);
const v2p = (x, n = 1) => (x == null || isNaN(x)) ? '—' : Number(x).toFixed(n);   // 波动/幅度等无符号量
let LASTV2 = null;
// 同行业强弱分位：把"这只股票在同行里排第几、历史上同排位后来跑赢多少"摆出来。
// 数值全部来自**样本外**十分位标定（scripts/build_strength.py），不是训练段自评。
async function loadStrength() {
  const box = document.getElementById('strside');
  if (!box || !CUR) return;
  const myCode = CUR.code, myRend = REND;
  box.innerHTML = '<div class="idle">正在算强弱分位…</div>';
  try {
    const r = await fetch(`/api/trend/strength?period=w&code=${myCode}`);
    if (!r.ok) throw new Error('no snapshot');
    const j = await r.json();
    if (j.error) throw new Error(j.error);
    if (!CUR || myCode !== CUR.code) return;
    const HS = [['13', '短 · 13 周'], ['26', '中 · 26 周'], ['52', '长 · 52 周']];
    const card = (H, name) => {
      const v = (j.horizons || {})[H] || {};
      const s = v.self;
      if (!s) {
        return `<div class="scard"><div class="h">${name}</div>
          <div class="top"><span class="g">—</span><span class="x">—</span></div>
          <div class="bar"></div><div class="n">这只股票没有强弱打分</div></div>`;
      }
      const dec = (v.deciles || [])[s.decile - 1];
      const mkt = v.mkt_mean_pct;
      const lift = (dec != null && mkt != null) ? (dec - mkt) : null;
      const cls = lift == null ? '' : (lift > 0 ? ' pos' : ' neg');
      const w = Math.max(2, Math.min(100, s.ind_pct));
      return `<div class="scard">
        <div class="h">${name}</div>
        <div class="top"><span class="g">${s.decile}/10</span>
          <span class="x${cls}">${lift == null ? '—'
            : (lift > 0 ? '+' : '') + lift.toFixed(1) + '%'}</span></div>
        <div class="bar"><b style="width:${w}%"></b><i style="left:${w}%"></i></div>
        <div class="n">同行业分位 ${s.ind_pct}%（0 最弱 →100 最强）<br>
          该组历史 ${dec != null ? (dec > 0 ? '+' : '') + dec.toFixed(1) + '%' : '—'}
          ／市场 ${mkt != null ? (mkt > 0 ? '+' : '') + mkt.toFixed(1) + '%' : '—'}</div>
      </div>`;
    };
    box.innerHTML = `<div class="sgrid">${HS.map(([H, n]) => card(H, n)).join('')}</div>
      <details class="sdet"><summary>怎么读 / 边界</summary>
        组＝当日同行业截面十分位（10 最强）；分位条越长越强；超额＝该组历史平均 − 同期全市场。<br>
        模型＝量价 + 季度财务 + 事件，同日截面打分并按行业去均值；十分位收益用
        <b>样本外</b> purged 3 折标定。实测单调性 0.93~0.95，多空 +8.0 / +12.5 / +16.9%，
        只做多超额 +2.6 / +4.3 / +5.5%（13/26/52 周，p 全部 &lt; 0.001）。<br>
        未扣交易成本、未剔除 ST/停牌/小市值。<b>这不是目标价</b>，只说同行里谁更强。
        快照 ${j.built_at || ''}。
      </details>`;
  } catch (e) {
    box.innerHTML = '<div class="idle">强弱分位暂不可用（快照未生成或该股数据不足）</div>';
  }
}

async function loadV2() {
  const side = $('#v2side'), cs = $('#v2cases'), dt = $('#v2detail');
  if (!side || !OV || !CUR) return;
  const myCode = CUR.code, myPeriod = PERIOD;
  const W = $('#v2w') ? $('#v2w').value : '';
  side.innerHTML = '<div class="idle">正在算风险估计…</div>';
  if (cs) cs.innerHTML = ''; if (dt) dt.innerHTML = '<div class="idle">加载中…</div>';
  loadStrength();                      // 同行业强弱分位（独立接口，失败不影响风险估计）
  try {
    const i0 = OV.offset + SEL.i0, i1 = OV.offset + SEL.i1;
    const r = await fetch(`/api/v2/report?period=${myPeriod}&code=${myCode}&W=${W}&i0=${i0}&i1=${i1}`);
    const j = await r.json();
    if (j.error) throw new Error(j.error);
    if (!CUR || myCode !== CUR.code || myPeriod !== PERIOD) return;   // 已切走
    LASTV2 = j;
    side.innerHTML = v2side(j);
    side.querySelectorAll('.kpi .v').forEach(countUp);
    cs.innerHTML = v2cases(j);
    dt.innerHTML = v2detail(j);
  } catch (e) {
    LASTV2 = null;                     // 失败时清掉，别让 loadTrendPath 把上一只股票的明细填进来
    if (!CUR || myCode !== CUR.code || myPeriod !== PERIOD) return;
    side.innerHTML = `<div class="err">风险估计失败：${e.message}</div>`;
    if (dt) dt.innerHTML = `<div class="err">风险估计失败：${e.message}</div>`;
    if (cs) cs.innerHTML = '';
  }
}
function v2spark(path, split) {
  const W = 240, HH = 62, pad = 4;
  const lo = Math.min(...path), hi = Math.max(...path), rng = (hi - lo) || 1;
  const X = i => pad + i / (path.length - 1) * (W - 2 * pad);
  const Y = v2 => HH - pad - (v2 - lo) / rng * (HH - 2 * pad);
  let dd = '';
  path.forEach((v2, i) => { dd += (i ? 'L' : 'M') + X(i).toFixed(1) + ',' + Y(v2).toFixed(1); });
  const sp = split != null ? X(split - 1) : null;
  return `<svg viewBox="0 0 ${W} ${HH}" preserveAspectRatio="none" style="width:100%;height:62px;display:block">
    ${sp != null ? `<line x1="${sp}" y1="0" x2="${sp}" y2="${HH}" stroke="#a9a294" stroke-opacity=".55" stroke-dasharray="3 3"/>` : ''}
    <line x1="0" y1="${Y(0)}" x2="${W}" y2="${Y(0)}" stroke="#e2ddcf"/>
    <path d="${dd}" fill="none" stroke="#2f5d8a" stroke-width="1.4"/></svg>`;
}
function v2side(d) {
  const B = d.base || {};
  const kpi = (k, v, s2, cls) => `<div class="kpi"><div class="v ${cls||''}">${v}</div>
      <div class="k">${k}</div>${s2?`<div class="s">${s2}</div>`:''}</div>`;
  // 样本不足时后端会返回 null（原来是 NaN，浏览器 JSON.parse 直接报错），这里显示「—」
  const pc = (x, n = 1) => (x == null || isNaN(x)) ? '—'
    : (x > 0 ? '+' : '') + Number(x).toFixed(n) + '%';
  const rg = (a, b) => (a == null || b == null || isNaN(a) || isNaN(b)) ? '样本不足'
    : `${v2f(a)}% ~ ${v2f(b)}%`;
  // 拖到历史区间时，"今天"其实是选区末根——文案跟着改，否则用户会以为这是当下的数字
  const kLast = !OV || !SEL || SEL.i1 >= (OV.T - 1);
  return `
    ${kpi('近期波动', pc(B.vol, 1).replace('+', ''), '越大＝晃得越厉害；它平时约 ' + pc(B.vol_p50).replace('+', '') + '')}
    ${kpi('最坏能跌多深', pc(B.mdd2_p50), '从阶段高点到低点，多半在 ' + rg(B.mdd2_p10, B.mdd2_p90), 'neg')}
    ${kpi(kLast ? '从今天算起的回撤' : '从区间末算起的回撤', pc(B.mdd1_p50),
          (kLast ? '现在买入' : '在那天买入') + '，之后最可能先跌这么多', 'neg')}
    ${(B.enough === false)
      ? `<p class="v2note" style="margin:2px 0 0">这只股票的历史只有 ${B.n_windows || 0} 段可用窗口
         （要求 ≥${B.min_windows || 5}），所以上面几个分位数**算不出来**，标「—」。
         不是"没有风险"，是"样本不够，不给数字"。</p>` : ''}`;
}
function v2cases(d) {
  const sd = x => x > 0 ? 'pos' : (x < 0 ? 'neg' : '');
  if (!(d.cases||[]).length) return '';
  return `<p class="lead">历史上跟它像的片段（只看当时之后真的发生了什么，不当预测用）
      　发生在 ${(d.trust&&d.trust.span)?d.trust.span[0]+' → '+d.trust.span[1]:'—'}
      　后来涨跌幅大多落在 ${v2f(d.range.p10)}% ~ ${v2f(d.range.p90)}%</p>
    <div class="case-grid">
      ${d.cases.map(c=>`<div class="case">
        <div class="ct"><span>${c.name}</span>
          <span class="cr ${sd(c.ret)}">之后 ${v2f(c.ret)}%</span></div>
        <div class="cd">${c.start} ~ ${c.end}</div>
        ${v2spark(c.path, c.path.length - d.horizon)}</div>`).join('')}
    </div>`;
}
function v2detail(d) {
  const B = d.base || {}, T = d.trust || {}, F = d.freq || {};
  const tp = (REND && REND.trendpath) || null;
  const V = (tp && tp.validation) || {};
  const span = F.span ? F.span[0]+' ~ '+F.span[1] : (B.own_span ? B.own_span[0]+' ~ '+B.own_span[1] : '—');
  const row = (k, v) => `<tr><td>${k}</td><td>${v}</td></tr>`;
  const MK = (tp && tp.market) || null;
  const MKT = MK
    ? (MK.enabled ? '试算过并且通过了检验，已加进紫线'
       : '<span class="v2note">试过四种办法预测大盘，都没通过检验，所以一律按“不涨不跌”处理，没有人为加上涨趋势</span>')
    : '—';
  const CAL = (tp && tp.calibration) || null;
  const tpCal = CAL
    ? `修正过：模型本来过度自信，给出的概率按历史频率往回拽了 ${((+CAL.lam || 0) * 100).toFixed(0)}%（0%＝完全信模型，100%＝完全用历史比例）`
    : '—';
  const BS = (tp && tp.band_status) || null;
  const tpBand = (BS && BS.enabled)
    ? '画了：这一档的波动范围通过检验（实际走势大部分落在里面）'
    : '<span class="v2note">没画：这一档的波动范围没通过检验，画出来会误导（只有日线 60 天那档通过）</span>';
  const tpRow = V.ic_mean != null
    ? `<b>排序准不准（谁比谁强）：</b>${V.ic_mean.toFixed(2)}　`
      + `<span class="v2note">0＝瞎猜，1＝完全正确；三次独立检验都是正的，越高越可信</span>`
      + `<br><b>涨还是跌：</b>准度和抛硬币差不多`
      + `<span class="v2note">（${V.n_folds} 次独立检验的综合得分 ${(V.cls?.macro_f1||[]).map(x=>x.toFixed(2)).join(' / ') || '—'}；`
      + `“永远猜横盘”约 0.21，只比它好一点点）</span>`
      + `<br><b>价格高度：</b>不准<span class="v2note">（平均误差和“假设不涨不跌”差不多，`
      + `${V.skill_min != null ? (V.skill_min > 0 ? '+' : '') + V.skill_min : '—'}% ~ `
      + `${V.skill_max != null ? (V.skill_max > 0 ? '+' : '') + V.skill_max : '—'}%）</span>`
      + `<br><span class="v2note">模型训练于 ${tp.trained_at}</span>`
    : (tp ? `已经算出来了，<span class="v2note">但这一档还没做过检验</span>` : '未加载');
  return `
  <p class="lead">都是用没参与训练的历史数据算出来的；不同项目之间不要直接比大小。</p>
  <div class="rep-2col">
    <div>
      <table class="v2tab">
        <tr><th style="width:172px">项目</th><th>结果与意思</th></tr>
        ${row('找到几段真正不同的历史', `${T.effN ?? d.raw.effN} 段（一开始匹配到 ${d.raw.n} 段，去掉时间重叠的）`)}
        ${row('这些片段后来差多少', T.disp_iqr != null ? `中间一半的差距 ${v2f(T.disp_iqr)} 个百分点（从 ${v2f(T.disp_min)}% 到 ${v2f(T.disp_max)}%）` : '—')}
        ${row('现在算波动大还是小', (T.vol_z != null ? `${v2f(T.vol_z,2)}（0＝和平时差不多，越大＝越剧烈）` : '—')
            + (T.mae_same_vol != null
               ? `　<span class="v2note">同波动状态下的历史「收益点预测」误差 ${v2f(T.mae_same_vol)} 个百分点（${T.n_same_vol} 条）——注意这是**涨跌幅预测**的误差，不是上面「波动/回撤」那三个数字的误差</span>`
               : ''))}
        ${row('这只股票自己的历史', `用了 ${B.n_windows||0} 段（${span}）；平时波动 ${v2p(B.vol_p50)}%，现在 ${v2p(B.vol)}%`)}
        ${row('未来走势模型（紫线）', tpRow)}
        ${row('大盘整体会涨会跌？', MKT)}
        ${row('涨跌概率修正过吗', tpCal)}
        ${row('图上的浅色区间', tpBand)}
        ${row('这个页面不提供', '不给“能涨到多少”的价位；不给“上涨概率”；相似案例不参与风险计算')}
      </table>
    </div>
    <div>
      <table class="v2tab">
        <tr><th style="width:104px">参考了什么</th><th style="width:150px">具体数值</th><th>怎么理解</th><th style="width:56px">可信度</th></tr>
        ${d.basis.map(b=>`<tr><td>${b.name}</td><td>${b.value}</td>
          <td class="v2note">${b.note}</td><td class="gr">${b.grade}</td></tr>`).join('')}
      </table>
      <ul class="v2notes">${d.notes.map(n=>`<li>${n}</li>`).join('')}</ul>
    </div>
  </div>`;
}
// ---------- 绘图 ----------
function scale(vb, dom, rng) { const [a,b]=dom,[c,e]=rng; return c + (vb-a)/(b-a)*(e-c); }
// 停牌空洞：用虚线把断开的两端连起来，并在够宽处标注
function gapMarks(bars, X, Y, unit) {
  let out = '';
  let prev = -1;
  for (let i = 0; i < bars.length; i++) {
    if (!bars[i]) continue;
    if (prev >= 0 && i - prev > 1) {
      const n = i - prev - 1;
      const x1 = X(prev), x2 = X(i);
      out += `<line x1="${x1.toFixed(1)}" y1="${Y(bars[prev][3]).toFixed(1)}" x2="${x2.toFixed(1)}" y2="${Y(bars[i][0]).toFixed(1)}"
        stroke="#cfc7b6" stroke-width="1" stroke-dasharray="3 3"/>`;
      if (x2 - x1 > 42) {
        out += `<text x="${((x1+x2)/2).toFixed(1)}" y="${(Y((bars[prev][3]+bars[i][0])/2)-4).toFixed(1)}"
          font-size="10.5" fill="#a9a294" text-anchor="middle">停牌 ${n}${unit}</text>`;
      }
    }
    prev = i;
  }
  return out;
}

function candles(bars, X, Y, bw) {  let s = '';
  bars.forEach((b, i) => {
    if (!b) return;
    const [o,h,l,c] = b, x = X(i), up = c >= o, col = up ? '#b02a1f' : '#1c6b4a';
    s += `<line x1="${x}" x2="${x}" y1="${Y(h).toFixed(1)}" y2="${Y(l).toFixed(1)}" stroke="${col}" stroke-width="1"/>`;
    const yt = Y(Math.max(o,c)), yb = Y(Math.min(o,c));
    s += `<rect x="${(x-bw/2).toFixed(1)}" y="${yt.toFixed(1)}" width="${bw.toFixed(1)}" height="${Math.max(1,yb-yt).toFixed(1)}" fill="${col}"/>`;
  });
  return s;
}
function drawMain(el, d) {
  const L = d.target.L, H = d.horizon, bars = d.target.ohlc || [];
  const W = 1280, HH = 470, pad = {l: 62, r: 56, t: 16, b: 34};
  const xmin = -(L - 1), xmax = H;
  let ys = [];
  bars.forEach(b => { if (b) ys.push(b[1], b[2]); });
  const tp = (d.trendpath && d.trendpath.path && d.trendpath.path.length) ? d.trendpath.path : null;
  const SIM = (d.trendpath && d.trendpath.sim) ? d.trendpath.sim : null;
  // 波动带模式：中心零漂移 + 该股 EWMA 波动放大的 80% 区间
  const BD = (BANDMODE && d.band && d.band.points && d.band.points.length) ? d.band.points : null;
  if (BD) BD.forEach(q => ys.push(q.lo, q.hi));
  if (tp && !SIM) {
    tp.forEach(q => ys.push(q.price));
    if (d.trendpath.band) d.trendpath.band.forEach(q => ys.push(q.lo, q.hi));
  }
  if (SIM) {
    (SIM.medoid || []).forEach(q => ys.push(q.price));
    (SIM.scenarios || []).forEach(sc => sc.forEach(q => ys.push(q.price)));
  }
  (d.target.real || []).forEach(b => { if (b) ys.push(b[1], b[2]); });
  // 注意用 Number.isFinite：后端把 NaN/Inf 统一换成 null（app.py 的 _json_safe），
  // 而 JS 里 isFinite(null) === true、Number(null) === 0，会把纵轴下限拉到 0，
  // 整张 K 线被压成顶部一条线。
  ys = ys.filter(v => Number.isFinite(v));
  if (!ys.length) { el.innerHTML = '<div class="idle">无数据</div>'; return; }
  const y0 = Math.min(...ys), y1 = Math.max(...ys), pd = (y1-y0)*.08 || 1;
  const ylo = Math.max(0, y0 - pd), yhi = y1 + pd;
  const X = i => scale(i, [xmin, xmax], [pad.l, W-pad.r]);
  const Y = v => scale(v, [ylo, yhi], [HH-pad.b, pad.t]);
  const step = (W-pad.l-pad.r)/(xmax-xmin);
  let s = `<svg viewBox="0 0 ${W} ${HH}">`;
  s += `<defs><clipPath id="cm"><rect x="${pad.l}" y="${pad.t}" width="${W-pad.l-pad.r}" height="${HH-pad.t-pad.b}"/></clipPath>`
    + `<pattern id="futureHatch" width="12" height="12" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">`
    + `<rect width="12" height="12" fill="#f9f6ee"/><line x1="0" y1="0" x2="0" y2="12" stroke="#ece5d4" stroke-width="1.2"/></pattern></defs>`;
  for (let t = 0; t <= 5; t++) {
    const v = ylo + (yhi - ylo) * t / 5;
    const pct = d.target.price ? ((v/d.target.price-1)*100) : 0;
    s += `<line x1="${pad.l}" x2="${W-pad.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="#ece7db"/>
      <text x="${pad.l-6}" y="${Y(v)+3.5}" font-size="11" fill="#a9a294" text-anchor="end">${v.toFixed(v<20?2:1)}</text>
      <text x="${W-pad.r+5}" y="${Y(v)+3.5}" font-size="10.5" fill="#b3ab9b">${pct>0?'+':''}${pct.toFixed(0)}%</text>`;
  }
  s += `<g clip-path="url(#cm)"><rect x="${X(0)}" y="${pad.t}" width="${W-pad.r-X(0)}" height="${HH-pad.t-pad.b}" fill="url(#futureHatch)"/>`;
  if (BD) {
    // ---- 中心 + 波动带 ----
    // 带宽（z_k·σ·√k）与中心无关，所以可以整体挪到任意一条路径上：
    //   lo = 情景价 × (lo/mid)，hi = 情景价 × (hi/mid)
    // 这样切到「可能 1/2/3」时，区间会跟着那条情景走，而不是钉在融合中心上。
    const p0 = d.band.price;
    const scenSel = (d.scenIdx | 0) || 0;
    const hasMid = BD[0].mid != null;
    let LO = BD.map(q => q.lo), HI = BD.map(q => q.hi), MID = BD.map(q => (hasMid ? q.mid : p0));
    let scenArr = null;
    if (scenSel > 0) {
      const sp = scenPaths(d.trendpath);
      const arr = (sp[scenSel] || {}).arr || [];
      if (arr.length > 1) {
        scenArr = arr;
        const xs = arr.map(q => q.step), ys2 = arr.map(q => q.price);
        const at = (st) => {                       // 情景节点线性插值到区间各步
          if (st <= xs[0]) return ys2[0];
          if (st >= xs[xs.length - 1]) return ys2[ys2.length - 1];
          let k = 0;
          while (k < xs.length - 2 && xs[k + 1] < st) k++;
          const span = (xs[k + 1] - xs[k]) || 1;
          return ys2[k] + (ys2[k + 1] - ys2[k]) * (st - xs[k]) / span;
        };
        MID = BD.map(q => at(q.step));
        LO = BD.map((q, i) => hasMid && q.mid ? MID[i] * (q.lo / q.mid) : q.lo);
        HI = BD.map((q, i) => hasMid && q.mid ? MID[i] * (q.hi / q.mid) : q.hi);
      }
    }
    let dband = `M ${X(BD[0].step)} ${Y(HI[0])}`;
    for (let i = 1; i < BD.length; i++) dband += ` L ${X(BD[i].step)} ${Y(HI[i])}`;
    for (let i = BD.length - 1; i >= 0; i--) dband += ` L ${X(BD[i].step)} ${Y(LO[i])}`;
    s += `<path d="${dband} Z" fill="#8d6bb0" opacity=".13" pointer-events="none"/>`;
    [['hi', HI], ['lo', LO]].forEach(([kk, AR]) => {
      let dp = `M ${X(BD[0].step)} ${Y(AR[0])}`;
      for (let i = 1; i < BD.length; i++) dp += ` L ${X(BD[i].step)} ${Y(AR[i])}`;
      s += `<path d="${dp}" fill="none" stroke="#8d6bb0" stroke-width="1.1" stroke-dasharray="4 3"
        opacity=".85" pointer-events="none"/>`;
    });
    // 不再画"融合基准中心"的参照虚线：用户反馈那就是"多出来的那条线"。
    // 需要对比时，看淡色的其他情景即可。
    // 紫线 = 当前所选路径（默认融合中心，切情景后就是那条情景）
    let dm = `M ${X(BD[0].step)} ${Y(MID[0])}`;
    for (let i = 1; i < BD.length; i++) dm += ` L ${X(BD[i].step)} ${Y(MID[i])}`;
    s += `<path d="${dm}" fill="none" stroke="#6b3fa0" stroke-width="2.2" pointer-events="none"/>`;
    const lastB = BD[BD.length - 1];
    const hiEnd = HI[HI.length - 1], loEnd = LO[LO.length - 1];
    s += `<text x="${X(lastB.step)}" y="${Y(hiEnd) - 7}" font-size="10.5" fill="#6b3fa0"
      text-anchor="end" pointer-events="none">${((hiEnd / p0 - 1) * 100) >= 0 ? "+" : ""}${((hiEnd / p0 - 1) * 100).toFixed(0)}%</text>`
      + `<text x="${X(lastB.step)}" y="${Y(lastB.lo) + 14}" font-size="10.5" fill="#6b3fa0"
      text-anchor="end" pointer-events="none">${((loEnd / p0 - 1) * 100) >= 0 ? "+" : ""}${((loEnd / p0 - 1) * 100).toFixed(0)}%</text>`;
    s += `<circle cx="${X(0)}" cy="${Y(p0)}" r="3" fill="#6b3fa0" pointer-events="none"/>`;
  }
  s += candles(bars, i => X(xmin+i), Y, Math.max(1.5, step*.66));
  // 「市场偏强 / 偏弱」条件情景已删除（2026-12）：
  // 它只是"假设大盘 ±1σ 会怎样"，不是预测，`path_market.py` 又已经否决了市场漂移的
  // 可预测性；画在图上反而被当成目标价，与"不给目标价"的立场冲突。
  if (tp && !SIM && d.trendpath.band) {
    const bd = d.trendpath.band, n = bd.length;
    const X0 = i => X(i);
    let dd = `M ${X0(0)} ${Y(bd[0].hi)}`;
    for (let i = 1; i < n; i++) dd += ` L ${X0(bd[i].step)} ${Y(bd[i].hi)}`;
    for (let i = n - 1; i >= 0; i--) dd += ` L ${X0(bd[i].step)} ${Y(bd[i].lo)}`;
    s += `<path d="${dd} Z" fill="#6b3fa0" opacity=".13"/>`;
  }
  if (tp && !SIM) {
    // 节点之间用单调三次（Fritsch–Carlson）平滑连接：只是画法，中间点不是独立预测
    const H = d.horizon, nodes = tp;
    const xs = nodes.map(q => q.step), ys2 = nodes.map(q => q.price);
    const px = [];
    const n = xs.length;
    const dl = [];
    for (let i = 0; i < n - 1; i++) dl.push((ys2[i+1] - ys2[i]) / (xs[i+1] - xs[i]));
    const m = new Array(n).fill(0);
    for (let i = 1; i < n - 1; i++) {
      if (dl[i-1] * dl[i] <= 0) m[i] = 0;
      else {
        m[i] = (dl[i-1] + dl[i]) / 2;   // 简化：加权平均后再做单调限幅
        const lim = 3 * Math.min(Math.abs(dl[i-1]), Math.abs(dl[i]));
        if (Math.abs(m[i]) > lim) m[i] = Math.sign(m[i]) * lim;
      }
    }
    m[0] = dl[0]; m[n-1] = dl[n-2];
    let seg = 0;
    for (let i = 0; i <= H; i++) {
      while (seg < n - 2 && xs[seg+1] < i) seg++;
      const h = xs[seg+1] - xs[seg], t = Math.max(0, Math.min(1, (i - xs[seg]) / h));
      const t2 = t*t, t3 = t2*t;
      const v = (2*t3 - 3*t2 + 1) * ys2[seg] + (t3 - 2*t2 + t) * h * m[seg]
              + (-2*t3 + 3*t2) * ys2[seg+1] + (t3 - t2) * h * m[seg+1];
      px.push(v);
    }
    let dp = `M ${X(0)} ${Y(px[0])}`;
    for (let i = 1; i < px.length; i++) dp += ` L ${X(i)} ${Y(px[i])}`;
    s += `<path id="tpline" d="${dp}" fill="none" stroke="#6b3fa0" stroke-width="2.8" opacity=".95"/>`;
    const stepLab = Math.max(1, Math.round(nodes.length / 4));
    const lastNx = X(nodes[nodes.length - 1].step);
    let lblX = -1e9, ord = 0;
    let hiNode = nodes[0];
    nodes.forEach(q => { if (q.price > hiNode.price) hiNode = q; });
    s += `<circle cx="${X(hiNode.step)}" cy="${Y(hiNode.price)}" r="3.6" fill="#6b3fa0"
      stroke="#fff" stroke-width="1.6"><title>这条路径最高 ${hiNode.price}（第 ${hiNode.step} ${d.unit}）</title></circle>`;
    s += `<text x="${X(hiNode.step)}" y="${Y(hiNode.price) - 13}" font-size="10.5" fill="#4f2c74"
      text-anchor="middle" font-variant-numeric="tabular-nums">最高 ${hiNode.price.toFixed(2)}</text>`;
    nodes.forEach((q, i) => {
      const cx = X(q.step), cy = Y(q.price);
      // 注意：节点的 ret 是**相对全市场的超额**（模型学的是截面超额，水平按随机游走=不涨不跌），
      // 不是"这只票会涨 x%"。tooltip 必须写清楚，否则会被当成目标价。
      const tip = `${q.date || ''}  第 ${q.step} ${d.unit}  价 ${q.price}`
        + `  相对大盘 ${q.ret > 0 ? '+' : ''}${q.ret}%（大盘按不涨不跌假设）`;
      const isEnd = i === nodes.length - 1;
      s += `<circle cx="${cx}" cy="${cy}" r="${isEnd ? 3.4 : 2.6}" fill="#6b3fa0"${isEnd ? ' class="pulseNode"' : ''}>`
         + `<title>${tip}</title></circle>`;
      const isLast = i === nodes.length - 1;
      if (isLast || (i > 0 && i % stepLab === 0)) {
        if (!isLast && Math.abs(cx - lastNx) < 58) return;   // 别贴着末点
        if (Math.abs(cx - lblX) < 48) return;               // 别和上一个标注叠在一起
        lblX = cx;
        const lbl = `${q.ret > 0 ? '+' : ''}${q.ret.toFixed(1)}%`;
        const above = (ord++ % 2 === 0);
        const anch = isLast ? 'end' : 'middle';
        const dx = isLast ? -5 : 0;
        s += `<text x="${cx + dx}" y="${above ? cy - 9 : cy + 14}" font-size="10.5" fill="#6b3fa0"
          text-anchor="${anch}" font-variant-numeric="tabular-nums">${lbl}</text>`;
        if (isLast && q.date) {
          s += `<text x="${cx + dx}" y="${above ? cy - 20 : cy + 25}" font-size="10" fill="#a9a294"
            text-anchor="${anch}">${String(q.date)}</text>`;
        }
      }
    });
  }
  s += gapMarks(bars, i => X(xmin + i), Y, d.unit);
  if (SIM) {
    const paths = scenPaths(d.trendpath);
    // 「昨天的路径」已按用户要求从图上移除（2026-12）：
    // 它和主路径（今天的重预测）经常差 40% 以上，画在一起既占视觉空间又容易被误读成
    // "坐标没对齐"。数据仍由 /api/trend/path 的 roll 字段提供，供评估脚本使用
    // （roll.final_role = "evaluation_only"），只是不再出图。
    const sel = Math.max(0, Math.min(paths.length - 1, d.scenIdx | 0));
    // 每条情景都配一条**透明的粗命中线**（stroke-width 16）：细线上的 1px 命中区
    // 以前几乎点不到，尤其被区间的半透明填充压住时。可见线本身 pointer-events:none，
    // 点击全部落在粗命中线上。
    const line = (arr, col, w, op, idx) => {
      if (!arr || arr.length < 2) return '';
      let dd = `M ${X(arr[0].step)} ${Y(arr[0].price)}`;
      for (let i = 1; i < arr.length; i++) dd += ` L ${X(arr[i].step)} ${Y(arr[i].price)}`;
      const vis = (op > 0.01)
        ? `<path d="${dd}" fill="none" stroke="${col}" stroke-width="${w}" opacity="${op}"
             pointer-events="none"/>` : '';
      const hit = `<path data-scen="${idx}" d="${dd}" fill="none" stroke="transparent"
        stroke-width="16" stroke-linecap="round" pointer-events="stroke" style="cursor:pointer"/>`;
      return vis + hit;
    };
    paths.forEach((p, i) => { if (i !== sel) s += line(p.arr, '#b9a8d4', 1.3, .40, i); });
    const cur = (paths[sel] || {}).arr || [];
    // 有区间时，紫线与区间都由 band 块负责（MID 已跟着所选情景走），这里不再重复描主路径。
    const mainOp = BD ? 0 : .97;
    // sim.medoid 缺失/降级时不要把整张图带崩（下面有一段用 cur[0].price 的绘制）
    if (cur.length > 1) {
    // 主路径先垫一层极淡的粗线，让它从网格里浮起来
    if (cur && cur.length > 1 && !BD) {
      let dg = `M ${X(cur[0].step)} ${Y(cur[0].price)}`;
      for (let i = 1; i < cur.length; i++) dg += ` L ${X(cur[i].step)} ${Y(cur[i].price)}`;
      s += `<path d="${dg}" fill="none" stroke="#6b3fa0" stroke-width="9" opacity=".07"
        pointer-events="none"/>`;
    }
    s += line(cur, '#6b3fa0', 2.6, mainOp, sel);
    // 悬停说明：把当前趋势阶段与结构原因带进每个节点
    const ST = (d.trendpath && d.trendpath.stage) || null;
    const why = ST ? `当时判断：${ST.label}｜高点${ST.hh ? '抬高' : (ST.lh ? '降低' : '—')}·`
      + `低点${ST.hl ? '抬高' : (ST.ll ? '降低' : '—')}｜回调 ${ST.pullback_pct}%｜`
      + `ATR 历史 ${ST.atr_rank} 分位${ST.false_break ? '｜疑似假突破' : ''}` : '';
    const first = cur[0], last = cur[cur.length - 1];
    const lastIdx = cur.length - 1, lastX = X(cur[lastIdx].step);
    const everyM = Math.max(1, Math.round((cur.length - 1) / 5));
    let lblX = -1e9, ord = 0;
    cur.forEach((q, idx) => {
      const isLast = idx === lastIdx;
      if (!isLast && !(idx > 0 && idx % everyM === 0)) return;
      const cx = X(q.step);
      if (!isLast && Math.abs(cx - lastX) < 58) return;   // 别贴着末点
      if (Math.abs(cx - lblX) < 48) return;               // 别和上一个标注叠在一起
      lblX = cx;
      const pct = (q.price / first.price - 1) * 100;
      const above = (ord++ % 2 === 0);
      s += `<text x="${cx + (isLast ? -6 : 0)}" y="${above ? Y(q.price) - 8 : Y(q.price) + 14}"
        font-size="10.5" fill="#6b3fa0" text-anchor="${isLast ? 'end' : 'middle'}"
        font-variant-numeric="tabular-nums">${pct > 0 ? '+' : ''}${pct.toFixed(1)}%`
        + `<title>第 ${q.step} ${d.unit}后 · 价 ${q.price}（${pct > 0 ? '+' : ''}${pct.toFixed(1)}%）`
        + `${why ? '\n' + why : ''}</title></text>`;
    });
    // 最高点：加一个点并标出手数
    let hi = cur[0];
    cur.forEach(q => { if (q.price > hi.price) hi = q; });
    s += `<circle cx="${X(hi.step)}" cy="${Y(hi.price)}" r="3.6" fill="#6b3fa0" stroke="#fff" stroke-width="1.6">
      <title>这条路径最高 ${hi.price}（${((hi.price / first.price - 1) * 100).toFixed(1)}%，第 ${hi.step} ${d.unit}）</title></circle>`;
    s += `<text x="${X(hi.step)}" y="${Y(hi.price) - 13}" font-size="10.5" fill="#4f2c74"
      text-anchor="middle" font-variant-numeric="tabular-nums">最高 ${hi.price.toFixed(2)}</text>`;
    s += `<circle cx="${X(last.step)}" cy="${Y(last.price)}" r="3.2" fill="#6b3fa0" class="pulseNode">
      <title>${paths[sel].name} 终点 ${last.price}（${((last.price / first.price - 1) * 100).toFixed(1)}%）${why ? '\n' + why : ''}</title></circle>`;
    }
  }
  // 真实后续
  const realBars = (d.target.real || []);
  const lastBar = bars.length ? bars[bars.length - 1] : null;
  // 末根 K 线可能是 null（停牌/退市整理，engine.bars() 会置空），直接取 [3] 会抛 TypeError
  const realOk = d.target.later && lastBar && lastBar[3] != null && realBars.some(b => b);
  if (realOk) {
    let dd = `M ${X(-0.5)} ${Y(lastBar[3])}`;
    let started = false;
    realBars.forEach((b,i) => { if (b) { dd += ` L ${X(i+1)} ${Y(b[3])}`; started = true; } });
    if (started) s += `<path d="${dd}" fill="none" stroke="#555" stroke-width="1.8" stroke-dasharray="4 3"/>`;
  }
  s += `</g>`;
  s += `<line x1="${X(0)}" x2="${X(0)}" y1="${pad.t}" y2="${HH-pad.b}" stroke="#555" stroke-dasharray="4 3"/>`;
  s += `<text x="${X(0)+4}" y="${pad.t+11}" font-size="11.5" fill="#555">此时 →</text>`;
  const asOfTxt = (d.trendpath && d.trendpath.as_of) ? String(d.trendpath.as_of) : '';
  if (asOfTxt) {
    s += `<text x="${X(0)+4}" y="${pad.t+24}" font-size="10" fill="#a9a294"
      font-variant-numeric="tabular-nums">${asOfTxt}</text>`;
  }
  s += `<text x="${X(xmin)}" y="${HH-5}" font-size="11.5" fill="#a9a294">${d.target.start}</text>`;
  // 未来区的横轴日期：4 等分点 + 末点。数据里已有的就是真实日期，越界的按周期外推
  const FD = (d.trendpath && d.trendpath.future_dates) || (d.band && d.band.future_dates) || [];
  if (FD.length) {
    const Hn = FD.length;
    const picks = [...new Set([1, 2, 3, 4].map(t => Math.round(Hn * t / 4))
      .filter(k => k >= 1 && k <= Hn))];
    if (picks[picks.length - 1] !== Hn) picks.push(Hn);
    const fmtD = (v) => {
      const m = String(v || '').match(/^(\d{4})-(\d{2})-(\d{2})$/);
      if (m) return `${m[2]}-${m[3]}`;
      const w = String(v || '').match(/^(\d{4})W(\d+)$/);     // 旧周标签
      return w ? `${w[1].slice(2)}W${w[2]}` : String(v || '');
    };
    picks.forEach((k, idx) => {
      const q = FD[k - 1] || [];
      const txt = fmtD(q[0]);
      if (!txt) return;
      const x = X(k), isLast = (k === Hn);
      s += `<line x1="${x}" x2="${x}" y1="${HH-pad.b}" y2="${HH-pad.b+3}" stroke="#d9d3c4"/>`;
      s += `<text x="${isLast ? x - 2 : x}" y="${HH-5}" font-size="10.5" fill="#8d8878"
        text-anchor="${isLast ? 'end' : 'middle'}"
        font-variant-numeric="tabular-nums">${txt}<title>第 ${k} ${d.unit}后${
          q[1] ? '（按周期外推）' : '（真实日期）'}：${q[0]}</title></text>`;
    });
  }
  s += `</svg>`;
  el.innerHTML = s;
  // 紫线描线动画（只在支持 getTotalLength 时做，失败不影响显示）
  try {
    const pl = el.querySelector('#tpline');
    if (pl && pl.getTotalLength) {
      const L = pl.getTotalLength();
      pl.style.strokeDasharray = L;
      pl.style.strokeDashoffset = L;
      pl.getBoundingClientRect();
      pl.style.transition = 'stroke-dashoffset .95s cubic-bezier(.22,.61,.36,1)';
      pl.style.strokeDashoffset = 0;
    }
  } catch (e) {}
}


















