"use strict";
// vb09/web/views/config.js —— 起飞配置
// 2026-10-30 第 5 步从 monitor.html 的内联脚本原样切出 (按原顺序用普通 <script> 加载, 共用全局作用域)
// =====================================================================
// 起飞配置
// =====================================================================
let SCHEMA = null, baseKnobs = {}, baseName = "", defaults = null, lastPreviewOk = false;
let baseSets = "";        // 载入档案时的 set. 行 (判断"改过没有")
let patrolEditor = null, gateDraft = null;
let localization = "vins", windowLive = "check";
const sourceLabel = v => ({vins: "VINS", micovio: "MicoVIO"})[v] || "未核实";
function launchOptions() {
  return {localization, window_live: formTarget() === "window" ? windowLive : ""};
}
function liveSource() {
  const el = $("#cfg-live-source");
  if (!el) return;
  const active = S?.script_alive ? S.telemetry?.localization : null, startup = S?.startup_localization;
  const mismatch = [startup, active?.source].some(v => v && v !== localization);
  el.className = "pick-desc " + (mismatch || active?.valid === false ? "bad" : "");
  el.textContent = S?.mode === "fake" ? "模拟监控 · 不核实机载定位"
    : `机载启动 ${sourceLabel(startup)} · 任务遥测 ${sourceLabel(active?.source)}` +
      (mismatch ? " · 与所选定位不一致" : active?.valid ? " · 有效" : " · 待机载预检") +
      (active?.fault || active?.reason ? " · " + (active.fault || active.reason) : "");
}
const isPatrolPreview = r => !!r?.derived?.patrol?.preview_only;

// ---- 配置页表单状态: 存浏览器, 刷新/重开页面还在; 同时决定监控页用的参考配置 (REF) ----
const normSets = t => String(t || "").split("\n").map(l => l.trim()).filter(Boolean).join("\n");
function sameKnobs(a, b) {
  a = a || {}; b = b || {};
  for (const k of new Set([...Object.keys(a), ...Object.keys(b)])) {
    const x = a[k] ?? "", y = b[k] ?? "";
    if (x === "" && y === "") continue;
    if (String(x) === String(y)) continue;
    if (x !== "" && y !== "" && +x === +y) continue;
    return false;
  }
  return true;
}
function formState() {
  return {base: baseName, baseKnobs, baseSets, localization, knobs: readKnobs(), sets: $("#cfg-sets").value};
}
const dirtyOf = st => !sameKnobs(st.knobs, st.baseKnobs) || normSets(st.sets) !== normSets(st.baseSets);
const refLabel = st => st.base ? st.base + (dirtyOf(st) ? " *已改" : "")
                               : (dirtyOf(st) ? "未存的配置" : "代码默认值");
function loadFormState() {
  try { const v = JSON.parse(store("fm_cfg_form") || "null"); return v && typeof v === "object" ? v : null; }
  catch (e) { return null; }
}
function setRef(r, st) {
  // ★2026-10-19: 带上 task —— 脚本没在跑时监控页靠它选布局 (curTask)
  REF = {params: r.params, derived: r.derived, task: r.task || (r.derived && r.derived.task) || null,
         label: refLabel(st), dirty: dirtyOf(st), stale: false};
  requestRender();
}
// 页面打开时 (还没进配置页) 就把上次在配置页选的那套恢复成参考配置
async function restoreRef() {
  const st = loadFormState();
  if (!st) return;
  let knobs = st.knobs || {}, sets = st.sets || "";
  if (st.base && !dirtyOf(st)) {        // 没改过 → 以磁盘上的档案为准 (可能别人改过)
    try {
      const r = await getJSON("/api/site?name=" + encodeURIComponent(st.base));
      if (r.ok) { knobs = r.knobs || {}; sets = (r.sets || []).join("\n"); }
    } catch (e) {}
  }
  const r = await previewRaw({knobs, sets, localization: st.localization || "vins",
    window_live: knobs.target === "窗户" ? "check" : ""});
  if (!REF && r && r.ok && r.derived && !isPatrolPreview(r)) setRef(r, st);
}
let pvTimer = null, pvSeq = 0;
const DEFAULT_OF = {   // 旋钮 → 从默认 dry-run 结果里取"默认值"作占位
  z_low: r => r.derived && r.derived.z_band && r.derived.z_band[0],
  z_high: r => r.derived && r.derived.z_band && r.derived.z_band[1],
  takeoff_h: r => r.params.TAKEOFF_HEIGHT, xy_radius: r => r.params.GATE_XY_MAX,
  // ★2026-10-19 穿环 (stage12)
  dash_v: r => r.params.DASH_V, d_back: r => r.params.D_BACK, d_rear: r => r.params.D_REAR,
  d_side: r => r.params.D_SIDE, l_f: r => r.params.L_F, l_r: r => r.params.L_R,
  w_half: r => r.params.W_HALF, dash_acc: r => r.params.DASH_ACC, brake_acc: r => r.params.BRAKE_ACC,
  pass_run: r => r.params.PASS_RUN, back_margin: r => r.params.M_BACK, brake_over: r => r.params.BRAKE_OVER_T,
  t_lag: r => r.params.T_LAG, e_along: r => r.params.E_ALONG, v_tear_min: r => r.params.V_TEAR_MIN,
  entry_ang_max: r => r.params.ENTRY_ANG_MAX, d_straight: r => r.params.D_STRAIGHT,
  run_max: r => r.params.D_RUN_MAX,
};
// ---------------------------------------------------------------------------
// ★2026-11-06 表单按"目标 + 模式"组织 (模式元数据来自 /api/schema 的 modes = vb09/flight/mode_spec.py)
//   · 目标 / 模式: 顶部两组按钮 (背后仍是 data-k 的 <select>, readKnobs / 档案格式不变)
//   · 旋钮的 section (区) 决定归属: 只显示当前模式用到的区; 没有 section 的 (现场 / 高度 / 水平) 总显示
//   · 别的区里填了值的旋钮: 不显示, 值保留 (存档案照样写), 表单底部一行"另有 N 项"
//   · 这里不写任何模式名 / 区名: 加模式只改 mode_spec.py
// ---------------------------------------------------------------------------
const TASK_OF = {"穿环": "gate"};
function formTask() {
  const el = document.querySelector('[data-k="task"]');
  return (el && TASK_OF[el.value]) || (defaults && defaults.task) || "gate";
}
const MS = () => (SCHEMA && SCHEMA.modes) || {modes: [], sections: [], default_mode: "dash"};
function modeSpec(key) { return MS().modes.find(m => m.key === key) || null; }
function formMode() {
  // 和 profile/gate.knob_activity 同一规则: set.GATE_SHADOW = True (旧写法) 优先, 再看 mode 旋钮, 再看代码默认
  if (/^\s*GATE_SHADOW\s*=\s*(True|true|1)\s*$/m.test(($("#cfg-sets") || {}).value || "")) return "shadow";
  const el = document.querySelector('[data-k="mode"]');
  const m = el && el.value && MS().modes.find(x => x.label === el.value);
  return m ? m.key : ((defaults && defaults.params && defaults.params.MISSION_MODE) || MS().default_mode);
}
function formTarget() {
  const el = document.querySelector('[data-k="target"]');
  const t = el && el.value && (SCHEMA.targets || []).find(x => x.label === el.value);
  return t ? t.key : (defaults?.derived?.mode?.target || "ring");
}
const secLabel = s => ((MS().sections.find(x => x.key === s) || {}).label) || s;
function applyTaskFilter() {
  if (!SCHEMA) return;
  const task = formTask(), mode = formMode(), spec = modeSpec(mode);
  const act = new Set(spec ? spec.sections : MS().sections.map(s => s.key));
  const hiddenSet = [];
  const isWindow = formTarget() === "window";
  for (const k of SCHEMA.knobs) {
    const f = document.querySelector(`.f[data-f="${k.key}"]`);
    if (!f) continue;
    const el = f.querySelector("[data-k]");
    const offTask = Array.isArray(k.tasks) && !k.tasks.includes(task);
    const offMode = (!!k.section && !act.has(k.section)) ||
      (isWindow && (["scan", "track"].includes(k.section) || k.key === "repo_v"));
    f.hidden = (offTask && !(el && el.value !== "")) || offMode ||
      (isWindow && (k.key === "task" || (k.key === "dock_follow" && el.value !== "跟随红点")));
    f.classList.toggle("other-task", offTask);
    if (offMode && el && el.value !== "") hiddenSet.push(k);
  }
  const immediate = document.querySelector('[data-k="agl_recovery"]')?.value === "直接处置";
  for (const name of ["agl_wait_s", "agl_reacquire_s"]) {
    const field = document.querySelector(`.f[data-f="${name}"]`);
    if (field) field.hidden = immediate;
  }
  for (const fs of $$("#cfg-form fieldset")) fs.hidden = ![...fs.querySelectorAll(".f")].some(f => !f.hidden);
  const adv = $("#cfg-adv");
  if (adv) {
    const vis = [...adv.querySelectorAll(".f")].filter(f => !f.hidden);
    adv.hidden = !vis.length;
    const sm = adv.querySelector("summary");
    if (sm) sm.textContent = `高级：${[...new Set(vis.map(f => f.closest("fieldset").dataset.legend))].join(" / ")}`
                             + `（${vis.length} 项，空着 = 按上面的旋钮推导）`;
  }
  // 别的模式的设置: 只报数, 不显示 (值留在表单里, 存档案照样写进去)
  const hb = $("#cfg-hidden");
  if (hb) {
    hb.hidden = !hiddenSet.length;
    hb.textContent = hiddenSet.length ? `另有 ${hiddenSet.length} 项其他模式的设置（已保留在档案里，当前模式不用）：`
      + hiddenSet.map(k => k.label).join("、") : "";
    hb.title = hiddenSet.map(k => `${k.label} = ${document.querySelector(`[data-k="${k.key}"]`).value}  （${secLabel(k.section)}）`).join("\n");
  }
  renderPickers();
  patrolEditor?.setContext(formTarget(), mode);
  const ta = $("#cfg-sets");
  if (ta) ta.placeholder = "GATE_HOLD_S=2";
}
// ---- 目标 / 模式 按钮组 ----
function renderPickers() {
  const box = $("#cfg-pick");
  if (!box || !SCHEMA) return;
  const mode = formMode(), tgt = formTarget(), spec = modeSpec(mode);
  const elM = document.querySelector('[data-k="mode"]'), elT = document.querySelector('[data-k="target"]');
  const btns = (el, items, cur, isDefault) => items.map(it =>
    `<button type="button" class="seg${it.key === cur ? " on" : ""}" data-pick="${esc(el.dataset.k)}" data-v="${esc(it.label)}"
      title="${esc(it.desc || "")}">${esc(it.label)}${it.key === cur && isDefault ? '<em>默认</em>' : ""}</button>`).join("");
  const sup = ((SCHEMA.target_support || {})[tgt] || {})[mode];
  const supTxt = !SCHEMA.target_support || !SCHEMA.target_support[tgt] ? ""
    : !sup ? `<span class="sw danger">这种目标不支持这个模式 —— 校验会拒绝</span>`
    : sup[0] === "experimental" ? `<span class="sw warnn">实验性${sup[1] ? "：" + esc(sup[1]) : ""}</span>` : "";
  const shadowOld = /^\s*GATE_SHADOW\s*=\s*(True|true|1)\s*$/m.test($("#cfg-sets").value || "");
  const follow = mode === "dock" && document.querySelector('[data-k="dock_follow"]')?.value === "跟随红点";
  const isWindow = tgt === "window";
  const option = (key, value, current, label) =>
    `<button type="button" class="seg${current === value ? " on" : ""}" data-${key}="${value}" aria-pressed="${current === value}">${label}</button>`;
  const markup = `
    <div class="pick-row"><span class="pick-l">定位</span><div class="segs">
      ${option("localization", "vins", localization, "VINS")}
      ${option("localization", "micovio", localization, "MicoVIO")}</div></div>
    <div id="cfg-live-source"></div>
    <div class="pick-desc">定位和联调方式只写入本次启动脚本。网页不会切换定位或启动飞行。</div>
    <div class="pick-row"><span class="pick-l">目标</span><div class="segs">${btns(elT, SCHEMA.targets || [], tgt, !elT.value)}
      </div><button type="button" class="btn sm" data-window-settings aria-haspopup="dialog" aria-controls="win-settings"
        title="独立导出离线实验参数，不用于实机">窗户离线参数</button></div>
    ${isWindow ? `<div class="pick-row"><span class="pick-l">停靠</span><div class="segs">
      ${option("window-live", "check", windowLive, "check 拆桨联调")}
      ${option("window-live", "drive", windowLive, "drive 实飞")}</div></div>
      <div class="pick-desc"><span class="sw ${windowLive === "check" ? "okk" : "danger"}">
        ${windowLive === "check" ? "不解锁，不发飞行设定点" : "SSH 输入 FLY 且预检通过后会解锁起飞"}</span>
        单窗 4 m · 只在检测窗口点选，回 SSH 等 READY 后按 K 回车，M 撤销。重载档案会回到 check。</div>`
    : `<div class="pick-row"><span class="pick-l">模式</span><div class="segs">${btns(elM, MS().modes, mode, !elM.value && !shadowOld)}</div></div>
    <div class="pick-desc">${follow ? "静止锁定 → 跟随移动红点 → 回手动段" : spec ? esc(spec.desc) : ""}
      ${spec ? `<span class="sw ${spec.drives ? "danger" : "okk"}">${spec.drives ? "这一趟会冲刺" : "不冲刺"}</span>` : ""}
      ${shadowOld ? `<span class="sw warnn">set.GATE_SHADOW = True（旧写法）→ 按影子飞</span>` : ""}
      ${supTxt}</div>`}`;
  // 数字框失焦会触发 change。不要在 mousedown 和 click 之间替换同一组按钮。
  if (box.pickerMarkup !== markup) {
    box.pickerMarkup = markup;
    box.innerHTML = markup;
  }
  liveSource();
}
document.addEventListener("click", e => {
  const opt = e.target.closest("button[data-localization],button[data-window-live]");
  if (opt) {
    if (opt.dataset.localization) localization = opt.dataset.localization;
    if (opt.dataset.windowLive) windowLive = opt.dataset.windowLive;
    renderPickers(); schedulePreview();
    return;
  }
  const b = e.target.closest("button[data-pick]");
  if (!b) return;
  const el = document.querySelector(`[data-k="${b.dataset.pick}"]`);
  if (b.dataset.pick === "target" && b.dataset.v !== el.value) {
    // 窗户使用独立的室内档案，避免把红点巡逻、跟随和原始覆盖带进来。
    if (b.dataset.v === "窗户") {
      if (!SCHEMA.window_preset) {
        alert("无法载入 config/window_4m.conf，请核对机载版本。" + (SCHEMA.window_preset_error || ""));
        return;
      }
      gateDraft = formState();
      baseName = ""; baseKnobs = {}; baseSets = "";
      $("#cfg-sets").value = "";
      setKnobs(SCHEMA.window_preset);
      $("#cfg-base").value = "";
      suggestName();
    } else if (formTarget() === "window") {
      baseName = gateDraft?.base || ""; baseKnobs = gateDraft?.baseKnobs || {}; baseSets = gateDraft?.baseSets || "";
      $("#cfg-sets").value = gateDraft?.sets || "";
      setKnobs(gateDraft?.knobs || {});
      $("#cfg-base").value = baseName;
      suggestName();
      gateDraft = null;
    }
  }
  el.value = b.dataset.v;
  markChanged(); applyTaskFilter(); schedulePreview();
});

async function initConfig() {
  try { SCHEMA = await getJSON("/api/schema"); }
  catch (e) { $("#cfg-form").innerHTML = '<p class="bad">取不到旋钮表（flight_profile.py 不在？）</p>'; return; }
  MODE_INFO = SCHEMA.modes || MODE_INFO;
  if (SCHEMA.patrol) patrolEditor = createPatrolEditor($("#cfg-patrol"), SCHEMA.patrol, schedulePreview);
  const st = loadFormState();
  localization = st?.localization || (S?.startup_localization === "micovio" ? "micovio" : "vins");
  buildForm();
  if (st) {
    baseName = st.base || ""; baseKnobs = st.baseKnobs || {}; baseSets = st.baseSets || "";
  }
  await refreshSites();
  if (st) {
    const exists = baseName && [...$("#cfg-base").options].some(o => o.value === baseName);
    if (exists && !dirtyOf(st)) await loadSite();          // 没改过 → 重新读磁盘上的档案
    else {
      if (baseName && !exists) { baseName = ""; baseKnobs = {}; baseSets = ""; }
      setKnobs(st.knobs || {}); $("#cfg-sets").value = st.sets || "";
    }
    suggestName();
  }
  // 先跑一次"全空"= 代码默认值, 用来填占位
  const r = await previewRaw({knobs: {}, sets: ""});
  if (r && r.params) {
    defaults = r;
    for (const k of SCHEMA.knobs) {
      const el = document.querySelector(`[data-k="${k.key}"]`);
      if (!el || !DEFAULT_OF[k.key]) continue;
      const v = DEFAULT_OF[k.key](r);
      if (nz(v)) el.placeholder = "默认 " + (+v.toFixed(3));
    }
  }
  applyTaskFilter();
  schedulePreview(0);
}
const PICKERS = new Set(["mode", "target"]);       // 用按钮组显示的 choice 旋钮
function buildForm() {
  // 分组: 有 section 的按区 (legend = 区名), 没有的按旋钮表的 group。adv:true 的进「高级」折叠区
  const gkey = k => k.section ? "§" + k.section : k.group;
  const glabel = g => g.startsWith("§") ? secLabel(g.slice(1)) : g;
  const fs = ks => {
    const groups = [];
    for (const k of ks) { if (!groups.includes(gkey(k))) groups.push(gkey(k)); }
    return groups.map(g => `<fieldset data-legend="${esc(glabel(g))}"><legend>${esc(glabel(g))}</legend>${
      ks.filter(k => gkey(k) === g).map(field).join("")}</fieldset>`).join("");
  };
  const ks = SCHEMA.knobs.filter(k => !PICKERS.has(k.key));
  const basic = ks.filter(k => !k.adv), adv = ks.filter(k => k.adv);
  const hiddenSel = SCHEMA.knobs.filter(k => PICKERS.has(k.key)).map(k =>
    `<select data-k="${k.key}" hidden><option value=""></option>${k.choices.map(c => `<option>${esc(c)}</option>`).join("")}</select>`).join("");
  const form = $("#cfg-form");
  form.innerHTML = `<div id="cfg-pick" class="pick"></div>${hiddenSel}` + fs(basic) +
    (adv.length ? `<details id="cfg-adv"><summary>高级</summary>${fs(adv)}</details>` : "") +
    `<div id="cfg-hidden" class="note small" hidden></div>`;
  form.addEventListener("input", () => { markChanged(); schedulePreview(); });
  form.addEventListener("change", () => { markChanged(); applyTaskFilter(); schedulePreview(); });
  $("#cfg-sets").addEventListener("input", () => applyTaskFilter());
  applyTaskFilter();
}
function field(k) {
  let input;
  if (k.type === "choice")
    input = `<select data-k="${k.key}"><option value="">（默认${k.default == null ? "" : " " + esc(k.default)}）</option>${k.choices.map(c => `<option>${esc(c)}</option>`).join("")}</select>`;
  else if (k.type === "float")
    input = `<input type="number" step="any" data-k="${k.key}" ${nz(k.min) ? `min="${k.min}"` : ""} ${nz(k.max) ? `max="${k.max}"` : ""} ${nz(k.default) ? `placeholder="默认 ${esc(k.default)}"` : ""}>`;
  else input = `<input type="text" data-k="${k.key}" maxlength="40">`;
  const range = [nz(k.min) ? "≥" + k.min : "", nz(k.max) ? "≤" + k.max : ""].filter(Boolean).join(" ");
  return `<label class="f" data-f="${k.key}"><span class="fl">${esc(k.label)}${k.unit ? `<em>${esc(k.unit)}</em>` : ""}</span>${input}
    <small>${esc(k.help)}${range ? ` <span class="dim">(${range})</span>` : ""}</small></label>`;
}
function readKnobs() {
  const out = patrolEditor?.readFields() || {};
  for (const el of $$("#cfg-form [data-k]")) if (el.value !== "") out[el.dataset.k] = el.value;
  return out;
}
function setKnobs(kn) {
  windowLive = "check";
  for (const el of $$("#cfg-form [data-k]")) el.value = kn[el.dataset.k] ?? "";   // 包括隐藏的 (别的模式的值保留)
  patrolEditor?.setFields(kn);
  // 档案里填了高级项 → 自动展开, 免得"看不见但生效"
  const adv = $("#cfg-adv");
  if (adv && SCHEMA) adv.open = adv.open || SCHEMA.knobs.some(k => k.adv && kn[k.key] !== undefined && kn[k.key] !== "");
  markChanged();
  applyTaskFilter();
}
function markChanged() {
  for (const el of $$("#cfg-form [data-k]")) {
    const b = baseKnobs[el.dataset.k];
    const cur = el.value;
    const same = (b === undefined || b === null) ? cur === "" : String(b) === cur || (+b === +cur && cur !== "");
    const f = el.closest(".f");
    if (f) f.classList.toggle("chg", !same);
    else {                                        // 目标 / 模式按钮组: 和档案不同就给按钮组描黄边
      const b = document.querySelector(`button[data-pick="${el.dataset.k}"]`);
      if (b) b.parentElement.classList.toggle("chg", !same);
    }
  }
}
async function refreshSites() {
  try {
    const r = await getJSON("/api/sites");
    const bad = r.bad || [];
    $("#cfg-dir").textContent = r.dir + (bad.length ? `  ⚠ 跳过 ${bad.length} 个读不了的: ${bad.map(b => b.name).join(", ")}` : "");
    $("#cfg-dir").title = bad.map(b => `${b.name}.conf  ${b.error}`).join("\n");
    $("#cfg-dir").classList.toggle("warn", bad.length > 0);
    $("#cfg-base").innerHTML = `<option value="">（不载入，从代码默认值开始）</option>` +
      r.sites.map(s => `<option value="${esc(s.name)}">${esc(s.name)}  · ${new Date(s.mtime * 1000).toLocaleString()}</option>`).join("");
    if (baseName) $("#cfg-base").value = baseName;
  } catch (e) {}
}
async function loadSite() {
  const name = $("#cfg-base").value;
  gateDraft = null;
  if (!name) { baseKnobs = {}; baseName = ""; baseSets = ""; $("#cfg-sets").value = ""; setKnobs({}); suggestName(); schedulePreview(0); return; }
  let r;
  try { r = await getJSON("/api/site?name=" + encodeURIComponent(name)); }
  catch (e) { r = {ok: false, error: "连不上飞机上的监控服务"}; }
  // ★2026-10-21 读不出来就停在这里, 不要把表单清空成代码默认值还显示"校验通过"
  if (!r || !r.knobs) { alert("档案「" + name + "」载入失败：" + ((r && r.error) || "未知错误") + "\n表单没有改动。"); return; }
  if (r.errors && r.errors.length) alert("档案有错误：\n" + r.errors.join("\n"));
  baseKnobs = r.knobs || {}; baseName = name;
  $("#cfg-sets").value = baseSets = (r.sets || []).join("\n");      // 档案里的 set.KEY 行
  setKnobs(baseKnobs); suggestName(); schedulePreview(0);
}
function suggestName() {
  const d = new Date(), p = n => String(n).padStart(2, "0");
  $("#sv-name").value = (baseName || "site") + `_${p(d.getMonth() + 1)}${p(d.getDate())}_${p(d.getHours())}${p(d.getMinutes())}`;
}
let pvKey = null;          // 上一次排进去的预览内容
function schedulePreview(ms) {
  // 改完一个框直接点按钮时, 框的 change 事件在 mousedown 那一刻触发; 如果这里再禁用一次按钮,
  // 这一下点击就被吞了。内容和刚排过的一样 (input 事件已经排过) → 不重跑。
  const key = JSON.stringify([launchOptions(), readKnobs(), normSets($("#cfg-sets").value)]);
  if (ms === undefined && key === pvKey) return;
  if (pvKey !== null && key !== pvKey && $("#sv-cmds").childElementCount) {
    $("#sv-cmds").replaceChildren();
    $("#sv-msg").className = "small warn";
    $("#sv-msg").textContent = "表单已变更，之前生成的文件不会自动更新。";
  }
  pvKey = key;
  clearTimeout(pvTimer);
  const seq = ++pvSeq;
  LAST_PV = null;
  if (LN) renderLauncher();
  lastPreviewOk = false;
  setSaveEnabled(false);
  $("#pv-verdict").className = "verdict busy"; $("#pv-verdict").textContent = "校验中…";
  pvTimer = setTimeout(() => runPreview(seq), ms ?? 450);
}
async function previewRaw(body) {
  try {
    return await getJSON("/api/preview", {method: "POST", headers: {"Content-Type": "application/json"},
                                         body: JSON.stringify(body)});
  } catch (e) { return {ok: false, errors: ["连不上飞机上的监控服务"]}; }
}
async function runPreview(seq) {
  const st = formState();
  const r = await previewRaw({knobs: st.knobs, sets: st.sets, ...launchOptions()});
  if (seq !== pvSeq) return;            // 只显示最后一次
  try { store("fm_cfg_form", JSON.stringify(st)); } catch (e) {}
  if (r && r.ok && r.derived && !isPatrolPreview(r)) setRef(r, st);
  else if (REF) REF.stale = true;      // 监控页继续画上一套通过的, 卡片上注明
  renderPreview(r);
}
let LAST_PV = null;       // 最近一次预览结果, 窗口尺寸变化时重画用
function previewNotices(r) {
  const notes = ["仅做静态校验（dry-run），未执行实机预检。"];
  if (r.localization) notes.push(`定位 ${sourceLabel(r.localization)}${r.window_live ? " · 窗户 " + r.window_live : ""}。`);
  if (r.monitor_mode === "fake") notes.push("监控服务使用模拟数据。");
  const p = r.params || {}, cfg = r.launcher_height_sources || r.height_sources;
  const cm = v => Number((100 * v).toPrecision(6));
  if ((r.ok || r.exit_code === 0) && Number.isFinite(p.STATIC_XY_STD_MAX) && Number.isFinite(p.STATIC_Z_STD_MAX))
    notes.push(`本档案静置标准差上限 XY ${cm(p.STATIC_XY_STD_MAX)} cm，Z ${cm(p.STATIC_Z_STD_MAX)} cm。`);
  if (cfg?.tfmini_config) {
    const range = cfg.min_cm == null ? "" : `（${cfg.min_cm}–${cfg.max_cm} cm）`;
    notes.push(`TFmini ${cfg.tfmini_default ? "默认文件" : "启动指定文件"} ${cfg.tfmini_config}${range}，未核实运行中的节点。`);
  }
  if (cfg?.clearance_config) {
    const limits = cfg.control_limits_m ? `，控制范围 ${cfg.control_limits_m.join("–")} m` : "";
    const ground = cfg.ground_slant_limits_m ? `，静置斜距 ${cfg.ground_slant_limits_m.join("–")} m` : "";
    notes.push(`净空来源 ${cfg.clearance_config}，可靠斜距下限 ${cfg.reliable_min_m} m${limits}${ground}。`);
  }
  const sources = new Set([r.clearance_source, r.launcher_clearance_source]);
  if (sources.has("yaml")) notes.push("净空配置来自本地 YAML，未核实 ROS 实时参数。");
  if (sources.has("ros")) notes.push("净空配置读取自 ROS 参数。");
  if (sources.has("ros") && sources.has("yaml")) notes.push("预览与启动档案校验使用了不同配置来源。");
  const comparisons = new Set([r.clearance_comparison, r.launcher_clearance_comparison]);
  if (r.clearance_diff?.length || r.launcher_clearance_diff?.length || comparisons.has("different"))
    notes.push("ROS 参数与本地装机 YAML 存在差异。");
  else if (comparisons.has("equal") && !comparisons.has("unavailable") && !comparisons.has("not_compared"))
    notes.push("ROS 与 YAML 已比对的净空字段相同。");
  if (comparisons.has("unavailable")) notes.push("无法完成 ROS 与 YAML 比对。");
  if (comparisons.has("not_compared")) notes.push("未比对 ROS 与 YAML。");
  if (sources.has("ros") || sources.has("yaml")) notes.push("尚未计入实测静置净空，现场校验可能不同。");
  return notes;
}
function previewWarnings(r) {
  const messages = new Map();
  function add(label, items) {
    for (const message of items || []) {
      if (!messages.has(message)) messages.set(message, new Set());
      messages.get(message).add(label);
    }
  }
  add("档案预览", r.warnings);
  add("启动档案", r.launcher_warnings);
  add("启动档案校验错误", r.launcher_errors);
  return [...messages].map(([message, labels]) => [...labels].join("、") + "：" + message);
}
function renderPreview(r) {
  loadColors();
  LAST_PV = r;
  const patrol = patrolEditor?.enabled();
  lastPreviewOk = !!r.ok && (!patrol || isPatrolPreview(r));
  setSaveEnabled(lastPreviewOk);
  $("#pv-time").textContent = new Date().toLocaleTimeString();
  const v = $("#pv-verdict");
  v.className = "verdict " + (lastPreviewOk ? "ok" : "bad");
  if (lastPreviewOk && r.launcher_ok === false && !patrol) {
    v.className = "verdict warn";
    v.textContent = "档案静态校验通过，启动选项不匹配，不能生成脚本";
  } else if (patrol) {
    v.textContent = !lastPreviewOk ? "✗ 航线校验未通过"
      : r.launcher_ok ? "✓ 巡逻启动档案校验通过，可生成启动脚本"
      : "✓ 航线预览通过，可保存档案";
  } else v.textContent = r.ok ? "✓ 档案静态校验通过" : "✗ 档案静态校验未通过";
  $("#pv-err").innerHTML = (r.errors || []).map(e => `<li>${esc(e)}</li>`).join("");
  v.textContent += " · " + previewNotices(r).join(" ");
  $("#pv-warn").innerHTML = previewWarnings(r).map(e => `<li>${esc(e)}</li>`).join("");
  if (!r.ok && r.stderr) $("#pv-err").innerHTML += `<li><pre class="small">${esc(r.stderr)}</pre></li>`;
  patrolEditor?.renderPreview(r.derived, r.errors || []);
  // 标出出错的旋钮: 旋钮级错误带键名, 生效值级错误带中文名 (如"停靠距离")
  for (const f of $$(".f")) f.classList.remove("err");
  for (const e of (r.errors || [])) for (const k of (SCHEMA ? SCHEMA.knobs : []))
    if (e.startsWith(k.key + "=") || e.startsWith(k.key + " ") || e.includes(k.key + "(")
        || (k.label.length >= 3 && e.includes(k.label))) {
      const f = document.querySelector(`.f[data-f="${k.key}"]`); if (f) f.classList.add("err");
    }
  const d = r.derived, p = r.params || {};
  const isGate = (r.task || (d && d.task)) === "gate";
  // 开关 (2026-11-06: 按模式 —— 不冲刺的模式不列冲刺开关, 也不说"锁定后会冲刺")
  const sw = d && d.switches ? d.switches : null;
  const mi = (d && d.mode) || null;
  const dashSec = !mi || (mi.sections || []).includes("dash");
  $("#pv-sw").innerHTML = r.window_live
    ? `<span class="sw ${r.window_live === "drive" ? "danger" : "okk"}">窗户 ${esc(r.window_live)} · ${r.window_live === "drive" ? "实飞" : "仅联调"}</span>`
    : !sw ? "" : !isGate ? "" : !dashSec ? [
    `<span class="sw okk">${esc(mi.label)}：不冲刺</span>`,
    mi.support && mi.support[0] === "experimental" ? `<span class="sw warnn">目标 + 模式：实验性</span>` : "",
    `<span class="sw ${sw.GATE_ALLOW_SIM_DRIVE ? "danger" : "okk"}">${sw.GATE_ALLOW_SIM_DRIVE ? "SIM 识别可驱动！" : "SIM 识别拦截"}</span>`,
    `<span class="sw">${sw.GATE_REQUIRE_NORMAL ? "必须有法向 n" : "无法向按视线进入"}</span>`].join("") : [
    `<span class="sw ${sw.GATE_SHADOW ? "okk" : "danger"}">${sw.GATE_SHADOW ? "影子模式（不摆位不冲刺）" : "配置含冲刺动作（仅预览）"}</span>`,
    `<span class="sw ${sw.GATE_SLOW_POLICY === 2 ? "danger" : "okk"}">${
      {0: "场地不够：不降速（回手动段）", 1: "场地不够：降速要按 Y 确认", 2: "场地不够：自动降速"}[sw.GATE_SLOW_POLICY ?? 1]}</span>`,
    nz(sw.GATE_VIRTUAL_OFFSET) && sw.GATE_VIRTUAL_OFFSET > 0
      ? `<span class="sw info">虚拟环：前移 ${fx(sw.GATE_VIRTUAL_OFFSET, 1)} m，停在纸前</span>` : "",
    `<span class="sw ${sw.GATE_CONFIRM_DASH ? "okk" : "danger"}">${sw.GATE_CONFIRM_DASH ? "冲刺前按 G" : "锁定后直接冲刺"}</span>`,
    `<span class="sw ${sw.GATE_ALLOW_SIM_DRIVE ? "danger" : "okk"}">${sw.GATE_ALLOW_SIM_DRIVE ? "SIM 识别可冲刺！" : "SIM 识别拦截"}</span>`,
    `<span class="sw">${sw.GATE_REQUIRE_NORMAL ? "必须有法向 n" : "无法向按视线进入"}</span>`].join("");
  if (d) {
    const pvw = PREVIEWS[(mi && mi.preview) || "dash"] || PREVIEWS.dash;
    drawTop($("#pv-top"), {d, drone: {x: 0, y: 0, yaw: Math.PI / 2}, trail: [], mode: "fence", noLabel: true,
                           lim: d.phase_envelope && d.phase_envelope.takeoff ? d.phase_envelope.takeoff[0] : null,
                           marks: pvw.marks ? pvw.marks(d) : null});
    drawHeight($("#pv-h"), {d, z: d.takeoff_height});
    const pe = d.phase_envelope || {};
    const t = d.timeouts || {}, s = d.speeds || {}, sf = d.safety || {};
    const row = (k, val) => `<dt>${k}</dt><dd class="num">${val}</dd>`;
    const hc = d.height_protection;
    const heightRows = hc ? [
      row("手动 / 巡逻 / 定点停靠", [hc.agl_manual, hc.agl_patrol, hc.agl_dock].map(v => esc(v || "—")).join(" / ")),
      [hc.agl_manual, hc.agl_patrol, hc.agl_dock].includes("激光定高")
        ? row("地面 / 垂直限速", `${esc(hc.agl_surface)} / ${fx(hc.agl_cruise_vz, 2)} m/s`)
          + row("断流处理", esc(laserRecoveryText(hc))) : "",
      row("飞行净空保护", esc(hc.agl_mode)),
      row("飞行净空下限 / 上限", ["min", "max"].map(side =>
        hc[`agl_${side}_enable`] === "启用" ? `${fx(hc[`agl_${side}_m`], 2)} m` : "关").join(" / ")),
      row("起飞 / 降落高度参照", `${esc(hc.agl_takeoff)} / ${esc(hc.agl_landing)}`),
      row("预期 PX4 主高度源", esc(hc.agl_px4_height_source || "任一非测距")),
      hc.agl_mode === "启用" || hc.agl_takeoff === "激光辅助" || hc.agl_landing === "激光辅助"
        ? row("起飞净空上限", `${fx(hc.agl_takeoff_max_m, 2)} m`) : "",
      hc.agl_landing === "激光辅助" ? row("降落交接净空", `${fx(hc.agl_land_handoff_m, 2)} m`) : "",
    ].join("") : "";
    $("#pv-env").innerHTML = pvw.rows(d, row) + heightRows;
  } else { $("#pv-env").innerHTML = ""; prep($("#pv-top")); prep($("#pv-h")); }
  $("#pv-applied").innerHTML = (r.applied || []).map(([k, v]) => `<div>${esc(k)} = ${esc(v)}</div>`).join("") || '<span class="muted">（无，全是代码默认值）</span>';
  $("#pv-lines").innerHTML = (r.lines || []).map(l => `<li>${esc(l)}</li>`).join("");
  if (LN) renderLauncher();
}
// ★2026-11-06 右侧核对表按模式的 preview 选 (mode_spec.MODE_SPECS[..].preview)。加一种预览 = 这里加一项
const PREVIEWS = {
  dash: {rows: (d, row) => gateEnvRows(d, row)},
  dock: {rows: (d, row) => dockEnvRows(d, row), marks: d => dockMarks(d)},
};
function takeoffHeightText(d) {
  const vz = d.speeds?.TAKEOFF_VZ_MAX;
  const height = `${fx(d.takeoff_height)} m`;
  return vz == null ? height : `${height} · 爬升限速 ${fx(vz, 2)} m/s`;
}
function takeoffTimeoutText(d) {
  const t = d.timeouts || {};
  const timeout = fx(t.TAKEOFF_TIMEOUT, 1);
  const hc = d.height_protection;
  const active = hc && (hc.agl_mode === "启用" || hc.agl_takeoff === "激光辅助" || hc.agl_landing === "激光辅助");
  if (t.TAKEOFF_TOTAL_TIMEOUT != null) {
    const total = `起飞总时限 ${fx(t.TAKEOFF_TOTAL_TIMEOUT, 1)} s`;
    const baseWait = (t.TAKEOFF_TIMEOUT >= 10 && t.TAKEOFF_TOTAL_TIMEOUT > t.TAKEOFF_TIMEOUT)
      ? Math.max(t.TAKEOFF_TIMEOUT, 0.5 * t.TAKEOFF_TOTAL_TIMEOUT)
      : t.TAKEOFF_TIMEOUT;
    const wait = Math.min(baseWait, t.TAKEOFF_TOTAL_TIMEOUT);
    return active ? `${total} · 等待离地最多 ${fx(wait, 1)} s` : total;
  }
  const climb = fx(t.TAKEOFF_CLIMB_TIMEOUT ?? t.TAKEOFF_TIMEOUT, 1);
  return active ? `等待离地 ${timeout} s · 爬升 ${climb} s` : `起飞 ${timeout} s`;
}
function dockEnvRows(d, row) {
  const k = d.dock || {}, pe = d.phase_envelope || {}, sf = d.safety || {}, t = d.timeouts || {};
  const fitTxt = nz(k.d) && nz(d.xy_soft)
    ? (k.d <= d.xy_soft + 1e-9 ? `目标在起飞点前 ≤ ${fx(k.d + d.xy_soft)} m 都能停到（停靠点要在水平范围内）`
                               : "") : "";
  return [
    row("瞄点高度带", `${fx(d.z_band && d.z_band[0])} ~ ${fx(d.z_band && d.z_band[1])} m · 硬顶 ${fx(d.max_height, 1)} m`),
    row("起飞高度", takeoffHeightText(d)),
    row("水平", `范围 ${fx(d.xy_soft)} · 硬围栏 ${fx(d.xy_hard)} · 起降 ${fx(d.base_drift)} m`),
    row("停靠", `目标前 ${fx(k.d)} m${k.d_auto ? "（自动）" : ""} · ${k.follow ? "跟随红点" : "悬停"} ${fx(k.hold, 0)} s`),
    k.follow ? row("跟随限制", `指令 ≤ ${fx(k.follow_v, 2)} m/s · 丢失即定点，${fx(k.follow_loss_s, 1)} s 后退出`) : "",
    fitTxt ? row("停靠点", esc(fitTxt)) : "",
    d.mode?.target === "window" ? row("自动抵近指令上限", "0.30 m/s · 8°/s") : k.z_scan ? row("上下扫描", `高度 ${fx(k.z_scan[0])} → ${fx(k.z_scan[1])} m · 视角跨度 ` +
        (k.span_deg < k.span_min ? `<b class="warn">${fx(k.span_deg, 1)}°</b>（要 ≥ ${fx(k.span_min, 0)}°）`
                                 : `${fx(k.span_deg, 1)}°（要 ≥ ${fx(k.span_min, 0)}°）`))
             : row("上下扫描", "不扫（没有法向时按视线停靠）"),
    row("速度硬限", `gate ${fx(pe.gate && pe.gate[1])} m/s（按摆位速度）`),
    row("时间", `${takeoffTimeoutText(d)} · 降落 ${fx(t.DESCEND_TIMEOUT, 0)} s`),
    row("安全", `倾角停桨 ${fx(sf.MAX_TILT_DEG, 0)}° · 视觉断供 ${fx(sf.VISION_LOST_LAND_S)} s`),
    `<dt></dt><dd class="small muted">俯视图：目标画在起飞点正前方停靠距离处（示意），此时停靠点就是起飞点</dd>`,
  ].join("");
}
function dockMarks(d) {
  const k = d.dock || {};
  if (!nz(k.d)) return null;
  return [{x: 0, y: k.d, label: "目标（示意）", color: "tgt"}, {x: 0, y: 0, label: "停靠点", color: "ok"}];
}
// ★2026-10-19 穿环 (stage12) 的包络核对表。字段见 flight_profile._derived_gate
function gateEnvRows(d, row) {
  const g = d.gate || {}, st = d.site || {}, pe = d.phase_envelope || {}, sf = d.safety || {};
  const t = d.timeouts || {};
  const ch = (Array.isArray(d.speed_chain) ? d.speed_chain : []).filter(x => Array.isArray(x) && nz(x[1]));
  const m = ch.length ? ch.reduce((a, b) => (b[1] < a[1] ? b : a), ch[0]) : null;
  return [
    row("瞄点高度带", `${fx(d.z_band && d.z_band[0])} ~ ${fx(d.z_band && d.z_band[1])} m · 硬顶 ${fx(d.max_height, 1)} m`),
    row("起飞高度", takeoffHeightText(d)),
    row("水平", `范围 ${fx(d.xy_soft)} · 硬围栏 ${fx(d.xy_hard)} · 起降 ${fx(d.base_drift)} m`),
    row("场地", `环后 ${fx(st.D_BACK)} · 起飞点后方 ${fx(st.D_REAR)} · 两侧 ${fx(st.D_SIDE)} m`),
    row("机体", `机头 ${fx(st.L_F)} · 机尾 ${fx(st.L_R)} · 半宽 ${fx(st.W_HALF)} m → 瞄点离环心 ≤ ${fx(g.r_safe)} m`),
    row("冲刺", (nz(g.v_plan) && g.v_plan < g.dash_v - 1e-9
        ? `<b class="warn">${fx(g.v_plan, 1)} m/s</b>（环后空间限速，设定 ${fx(g.dash_v, 1)}）`
        : `${fx(g.dash_v, 1)} m/s`) +
        ` · 加 ${fx(g.dash_acc, 1)} / 减 ${fx(g.brake_acc, 1)} m/s² · 用时 ${fx(g.t_dash)} s`),
    nz(g.pass_run) ? row("过纸冲刺", `机头碰纸后再冲 ${fx(g.pass_run)} m 才刹车（+滞后补偿 ${fx(g.pass_lag)} m）`) : "",
    row("助跑 / 刹车", `起跑点距纸 ${fx(g.d_align)} m · 刹车起点 s=${fx(g.s_brake)} · 停止 s=${fx(g.overshoot)} m`),
    nz(g.back_margin) ? row("环后墙", (nz(g.brake_over) ? `含刹车超调 ${fx(g.brake_over)} m 后` : "") +
        `机头离墙 ${fx(g.back_margin + g.tol)} m（要求 ≥ ${fx(g.back_margin)}）` +
        (nz(g.d_back_need) ? ` · 按 ${fx(g.dash_v, 1)} m/s 冲要环后空间 ≥ ${fx(g.d_back_need)} m` : ""))
      : row("刹停窗口", Array.isArray(g.stop_window) ? `${fx(g.stop_window[0])}~${fx(g.stop_window[1])}，±${fx(g.tol)}` : "—"),
    row("撞纸速度", `${fx(g.v_hit)} m/s`),
    row("速度硬限", `gate ${fx(pe.gate && pe.gate[1])} m/s（冲刺前自动收紧）`),
    ch.length ? row("速度上限链", ch.map(x => `${esc(x[0])} ${fx(x[1])}`).join(" · ") +
                    (m ? ` → <b class="warn">实际 ≤ ${fx(m[1])} m/s（瓶颈：${esc(m[0])}）</b>` : "")) : "",
    row("时间", `${takeoffTimeoutText(d)} · 降落 ${fx(t.DESCEND_TIMEOUT, 0)} s`),
    row("安全", `倾角停桨 ${fx(sf.MAX_TILT_DEG, 0)}° · 视觉断供 ${fx(sf.VISION_LOST_LAND_S)} s`),
    `<dt></dt><dd class="small muted">以上按"正对进入"估算；起飞后按环的实际位置重新规划，场地放不下会自动降速</dd>`,
  ].join("");
}
let _lastPatrolFlag = null;
function setSaveEnabled(en) {
  const patrol = !!patrolEditor?.enabled();
  const canSave = en && $("#cfg-armed").hidden;
  const canLaunch = canSave && LAST_PV?.launcher_ok !== false && (!patrol || LAST_PV?.launcher_ok);
  if (_lastPatrolFlag !== patrol) {
    _lastPatrolFlag = patrol;
    $("#sv-cmds").replaceChildren();
    $("#sv-msg").textContent = "";
    if (patrol) $("#sv-more").open = true;
  }
  $("#pv-flight").hidden = false;
  const suffix = SCHEMA && formTarget() === "window" ? windowLive : "";
  if ($("#sv-temp").launchMode !== suffix) {
    $("#sv-temp").launchMode = suffix;
    $("#sv-temp").textContent = suffix ? `生成窗户 ${suffix} 脚本（不存档案）` : "生成启动脚本（不存档案）";
    $("#sv-go").textContent = suffix ? `保存并生成窗户 ${suffix} 脚本` : "保存并生成启动脚本";
  }
  $("#sv-btn").disabled = !canSave;
  $("#sv-go").disabled = $("#sv-temp").disabled = !canLaunch;
}
function dangerOk(sets, verb) {
  const danger = [];
  if (/GATE_SHADOW\s*=\s*(False|false|0)\b/.test(sets)) danger.push("关闭穿环影子模式（锁定后会冲刺）");
  if (/GATE_ALLOW_SIM_DRIVE\s*=\s*(True|true|1)\b/.test(sets)) danger.push("允许 SIM 识别结果驱动冲刺");
  if (/GATE_CONFIRM_DASH\s*=\s*(False|false|0)\b/.test(sets)) danger.push("冲刺前不再等 G 确认");
  return !danger.length || confirm("这次配置包含危险开关：\n\n· " + danger.join("\n· ") + "\n\n确定" + verb + "？");
}
function launcherCommands(launcher) {
  const win = launcher.target === "window";
  const ip = store("fm_uav_ip") || "192.168.2.20";
  const host = /^\d{1,3}(\.\d{1,3}){3}$/.test(ip) ? ip : "192.168.2.20";
  const tunnel = win ? " -L 5568:127.0.0.1:5568" : "";
  const ground = win ? "--window-stage /path/inspection.py" : `--drone ${host}`;
  const live = launcher.window_live;
  return cmdRow("终端 1 · 普通 SSH。已有相同转发时复用原终端，不要重复连接",
      `ssh -o ExitOnForwardFailure=yes -L 8080:127.0.0.1:8080${tunnel} visbot@${host}`) +
    cmdRow("终端 2 · 笔记本检测窗口，需要同版代码" + (win ? "，替换插件路径并与 SSH 使用同一网络环境" : "，模式 2 允许实机使用结果"),
      `python gcs_gate.py --target ${launcher.target} --mode 2 ${ground}`) +
    cmdRow(`回终端 1 · 核对机况、${sourceLabel(launcher.localization)} 和检测画面，前台运行` +
      (live === "check" ? "（check 联调，不起飞）" : live === "drive" ? "（drive 实飞，FLY 确认后预检起飞）" : "（可解锁起飞）"),
      launcher.command);
}
// 只生成启动脚本, 不存档案 (配置进飞机上的临时文件, 每次覆盖)
async function genTemp() {
  if ($("#sv-temp").disabled) return;
  const sets = $("#cfg-sets").value;
  if (!dangerOk(sets, "生成")) return;
  setSaveEnabled(false);
  const msg = $("#sv-msg");
  msg.className = "small muted"; msg.textContent = "生成中（飞机上会再跑一次完整校验）…";
  const st = formState(), sent = pvSeq;
  let r;
  try {
    r = await getJSON("/api/launcher_temp", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({...launchOptions(), knobs: st.knobs, sets, base: st.base ? refLabel(st) : ""})});
  } catch (e) { r = {ok: false, error: "连不上飞机（flight_monitor.py 是旧版？要和这个网页一起更新）"}; }
  if (sent !== pvSeq) { staleSave(msg); return; }
  setSaveEnabled(lastPreviewOk && $("#cfg-armed").hidden);
  if (!r.ok) {
    msg.className = "small bad";
    msg.textContent = "✗ " + (r.error || "生成失败") + ((r.errors && r.errors.length) ? "：" + r.errors.join("；") : "");
    $("#sv-cmds").innerHTML = ""; return;
  }
  msg.className = "small ok";
  msg.textContent = `✓ 仅生成脚本，未启动飞行 ${r.launcher.command}（临时配置「${refLabel(st)}」，没有存为档案）`;
  $("#sv-cmds").innerHTML = launcherCommands(r.launcher);
  pollLauncher(true).then(renderLauncher);
}
function staleSave(msg) {
  msg.className = "small warn";
  msg.textContent = "提交后表单已变化，磁盘可能保留之前的配置。请重新核对。";
  $("#sv-cmds").replaceChildren();
  pollLauncher(true).then(renderLauncher);
}
async function save(withLauncher) {
  if ($(withLauncher ? "#sv-go" : "#sv-btn").disabled) return;
  const name = $("#sv-name").value.trim(), sent = pvSeq;
  const knobs = readKnobs();
  const sets = $("#cfg-sets").value;
  if (!dangerOk(sets, "保存")) return;
  setSaveEnabled(false);
  const msg = $("#sv-msg");
  msg.className = "small muted"; msg.textContent = "保存中（飞机上会再跑一次完整校验）…";
  let r;
  try {
    r = await getJSON("/api/save", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({...launchOptions(), name, knobs, sets, overwrite: $("#sv-over").checked,
                            launcher: !!withLauncher})});
  } catch (e) { r = {ok: false, error: "连不上飞机"}; }
  if (sent !== pvSeq) { staleSave(msg); return; }
  setSaveEnabled(lastPreviewOk);
  if (!r.ok) {
    msg.className = "small bad";
    msg.textContent = "✗ " + (r.error || "保存失败") + ((r.errors && r.errors.length) ? "：" + r.errors.join("；") : "");
    $("#sv-cmds").innerHTML = ""; return;
  }
  msg.className = "small ok";
  msg.textContent = "✓ 已保存 " + r.path + (r.launcher ? "，已生成脚本，未启动飞行 " + r.launcher.command : "");
  $("#sv-cmds").innerHTML = r.launcher
    ? launcherCommands(r.launcher)
    : cmdRow("终端预览（dry-run）", r.dry_run_command) +
      (r.patrol_check_command ? cmdRow("启动档案静态检查（dry-run）", r.patrol_check_command) : "");
  if (r.launcher) pollLauncher(true);
  baseName = name; baseKnobs = knobs; baseSets = sets; markChanged(); refreshSites();
  const st = formState();
  try { store("fm_cfg_form", JSON.stringify(st)); } catch (e) {}
  if (REF && !r.patrol_enabled) { REF.label = refLabel(st); REF.dirty = dirtyOf(st); }
  HELP = null;                       // 帮助页的档案下拉框下次重新拉
}
// ---------------- 启动脚本状态 (和 fly.sh 运行时的自查用同一套判断) ----------------
let LN = null, lnFetchMs = 0;
async function pollLauncher(once) {
  if (activeTab === "cfg" || once) {
    try { LN = await getJSON("/api/launcher"); lnFetchMs = Date.now(); } catch (e) { LN = null; }
  }
  if (!once) setTimeout(pollLauncher, 3000);
}
function renderLauncher() {
  const box = $("#ln-box");
  if (!LN || LN.error || typeof LN.exists !== "boolean" || Date.now() - lnFetchMs > 10000) {
    box.className = "ln warn";
    box.textContent = "启动脚本状态未知" + (LN?.error ? " · " + LN.error : "");
    return;
  }
  if (!LN.exists) {
    box.className = "ln";
    box.innerHTML = `<span class="muted">还没有启动脚本 ${esc(LN.command)} —— 点「生成启动脚本」</span>`;
    return;
  }
  const age = (LN.now - LN.gen_ts) + (Date.now() - lnFetchMs) / 1000;
  const fa = s => s >= 3600 ? `${Math.floor(s / 3600)} 小时 ${Math.floor(s % 3600 / 60)} 分`
                : s >= 60 ? `${Math.floor(s / 60)} 分 ${Math.floor(s % 60)} 秒` : `${Math.max(0, Math.floor(s))} 秒`;
  const bad = [], warn = [];
  const what = LN.temp ? "临时配置" : "档案";
  if (LN.conf_missing) bad.push(what + "已不存在 —— 运行会被拒绝");
  else if (LN.conf_changed) warn.push(what + "在生成之后被改过" + (LN.temp ? "（别的电脑又生成过一次？）" : ""));
  if (LN.script_missing) bad.push("飞行脚本已不存在 —— 运行会被拒绝");
  else if (LN.script_changed) warn.push("飞行脚本在生成之后被改过");
  if (age > LN.max_age) warn.push(`已超过 ${LN.max_age} 秒`);
  const formDigest = LAST_PV && LAST_PV.config_digest;
  const lnDigest = LN.config_digest;
  const checked = LAST_PV?.ok && LAST_PV.launcher_ok !== false &&
    (!patrolEditor?.enabled() || (isPatrolPreview(LAST_PV) && LAST_PV.launcher_ok === true));
  if (LAST_PV && !checked) bad.push("当前表单或启动档案校验未通过");
  if (!LAST_PV) warn.push("等待当前表单校验");
  else if (!formDigest || !lnDigest) warn.push("配置摘要不完整，无法核对");
  else if (formDigest !== lnDigest) warn.push("当前网页表单与磁盘配置不一致");
  if (![LN.conf_changed, LN.conf_missing, LN.script_changed, LN.script_missing]
      .every(value => typeof value === "boolean")) warn.push("文件核对状态不完整");
  if (!Number.isFinite(age) || !Number.isFinite(LN.max_age) || age < 0)
    warn.push("脚本有效期未知");
  const cls = bad.length ? "bad" : warn.length ? "warn" : "ok";
  const st = cls === "ok" ? `文件未检测到变更 · 剩余有效期 ${fa(LN.max_age - age)}`
           : (bad.length ? "✗ " : "⚠️ ") + [...bad, ...warn].join("；");
  const matchNote = cls === "ok"
    ? "✓ 当前网页表单与该启动脚本配置一致（仅核对配置内容，不代表脚本正在运行）。"
    : "尚未通过生成时配置核对。";
  box.className = "ln " + cls;
  box.innerHTML = `<div>当前 <code>${esc(LN.command)}</code> → ${LN.temp ? "<b>临时配置</b>（没有存为档案）"
      : "档案 <b>" + esc(LN.site) + "</b>"} · ${sourceLabel(LN.localization)} · ${esc(LN.target)} ${esc(LN.window_live)}${LN.patrol_live ? " · 红点搜索巡逻" : ""}，${fa(age)}前生成
    （${new Date(LN.gen_ts * 1000).toLocaleTimeString()}）</div>
    <div>${matchNote}</div>
    <div><b class="st ${cls}">${esc(st)}</b></div>
    <div class="row"><button class="btn sm" id="ln-regen">${LN.temp ? "按这份临时配置重新生成" : "按这个档案重新生成"}</button>
      <button class="btn sm" data-copy="${esc(LN.command)}">复制命令</button></div>`;
  const same = checked && lnDigest && lnDigest === formDigest;
  $("#ln-regen").disabled = !same || !$("#cfg-armed").hidden;
  box.querySelector("[data-copy]").disabled = !same || cls !== "ok";
  $("#ln-regen").onclick = regenLauncher;
}
async function regenLauncher() {
  if (!LN || !LN.site) return;
  if (!LAST_PV?.ok || $("#ln-regen").disabled) return;
  const sent = pvSeq;
  const b = $("#ln-regen"); b.disabled = true; b.textContent = "校验中…";
  let r;
  try {
    r = await getJSON("/api/launcher", {method: "POST", headers: {"Content-Type": "application/json"},
                                        body: JSON.stringify({...launchOptions(), name: LN.site, temp: !!LN.temp, config_digest: LAST_PV.config_digest})});
  } catch (e) { r = {ok: false, error: "连不上飞机"}; }
  if (sent !== pvSeq) { staleSave($("#sv-msg")); return; }
  if (!r.ok) alert("没有生成：" + (r.error || "") + ((r.errors && r.errors.length) ? "\n" + r.errors.join("\n") : ""));
  else $("#sv-cmds").innerHTML = launcherCommands(r.launcher);
  await pollLauncher(true);
  renderLauncher();
}
setInterval(() => { if (activeTab === "cfg") renderLauncher(); }, 1000);

function cmdRow(label, cmd) {
  return `<div class="small muted" style="margin-top:8px">${esc(label)}</div>
    <div class="cmd"><code>${esc(cmd)}</code><button class="btn" data-copy="${esc(cmd)}">复制</button></div>`;
}
document.addEventListener("click", async e => {
  const b = e.target.closest("[data-copy]"); if (!b) return;
  const txt = b.dataset.copy;
  try { await navigator.clipboard.writeText(txt); }
  catch (err) { const ta = document.createElement("textarea"); ta.value = txt; document.body.appendChild(ta); ta.select(); document.execCommand("copy"); ta.remove(); }
  const old = b.textContent; b.textContent = "已复制"; setTimeout(() => b.textContent = old, 1200);
});
