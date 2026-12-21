// Offline view regression tests. Run with node --test tools/monitor_status_test.js
const {test} = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");
const path = require("node:path");

function view() {
  const elements = new Map();
  function $(id) {
    if (!elements.has(id)) elements.set(id, {
      textContent: "", className: "", classList: {toggle() {}},
      addEventListener() {}, replaceChildren() {}, querySelector: q => $(id + " " + q),
    });
    return elements.get(id);
  }
  const context = vm.createContext({
    window: $("window"), document: Object.assign($("doc"), {body: $("body")}),
    $, $$: () => [], store() {}, setTimeout() {}, setInterval() {}, loadColors() {},
    prep() {}, esc: String, lastOkMs: Date.now(), S: {mode: "fake"},
  });
  for (const file of ["live.js", "views/config.js"]) {
    const filename = path.join(__dirname, "../vb09/web", file);
    vm.runInContext(fs.readFileSync(filename, "utf8"), context, {filename});
  }
  return { $, run: code => vm.runInContext(code, context) };
}

test("preview reports static validation, simulated data and mixed sources", () => {
  const {$, run} = view();
  run("renderPreview({ok:true,monitor_mode:'fake',clearance_source:'ros',launcher_clearance_source:'yaml'})");
  for (const word of ["dry-run", "模拟数据", "不同配置来源", "静置净空"])
    assert.ok($("#pv-verdict").textContent.includes(word));
});

test("preview shows profile thresholds and identifies configured sensor paths", () => {
  const {$, run} = view();
  run("renderPreview({ok:true, params:{STATIC_XY_STD_MAX:.0154,STATIC_Z_STD_MAX:.05}," +
      "height_sources:{tfmini_config:'/field/node.json',clearance_config:'/flight_ctrl/ground_clearance'," +
      "min_cm:5,max_cm:1200,reliable_min_m:.05,ground_slant_limits_m:[.05,.2]}})");
  for (const word of ["1.54", "Z 5 cm", "node.json", "ground_clearance", "5–1200 cm", "静置斜距 0.05–0.2 m"])
    assert.ok($("#pv-verdict").textContent.includes(word), word);
});

test("invalid profile cannot advertise fallback thresholds as effective", () => {
  const {run} = view();
  const notes = run("previewNotices({ok:false,exit_code:2,params:{STATIC_XY_STD_MAX:.015,STATIC_Z_STD_MAX:.03}})");
  assert.ok(!notes.join(" ").includes("本档案静置"));
});

test("source depends on fresh telemetry, fake takes precedence", () => {
  const {run} = view();
  assert.match(run("monitorSource({mode:'fake',script_alive:true,telemetry:{}})"), /模拟数据/);
  assert.match(run("monitorSource({mode:'ros',script_alive:false})"), /无新鲜/);
  assert.match(run("monitorSource({mode:'ros',script_alive:true,telemetry:{}})"), /ROS 脚本遥测/);
  assert.match(run("monitorSource({})"), /未知/);
});

test("fake link has its own warning and stale data is marked", () => {
  const {$, run} = view();
  run("linkTick()");
  assert.equal($("#link").textContent, "模拟");
  assert.match($("#link").className, /warn/);
  run("lastOkMs-=4000; linkTick()");
  assert.match($("#c-data b").textContent, /过期/);
  assert.match($("#mode-tag").textContent, /历史数据/);
});

test("missing, failed or expired launcher status is unknown", () => {
  const {$, run} = view();
  for (const status of ["LN=null", "LN={exists:false,error:'读取失败'}", "LN={exists:true}; lnFetchMs-=15000"]) {
    run("lnFetchMs=Date.now(); " + status + "; renderLauncher()");
    assert.match($("#ln-box").textContent, /未知/);
  }
});

test("simulated request, descent, automatic landing and cleanup are distinct", () => {
  const {$, run} = view();
  for (const [phase, expected] of [
    ["hover", "已请求降落"], ["descend", "遥测阶段：下降"],
    ["auto_land", "遥测阶段：自动降落"], ["cleanup", "脚本结束阶段"],
  ]) {
    run(`updateHint({phase:"${phase}",land:true,land_reason:"示例事件"})`);
    const text = $("#hint-t").textContent;
    for (const part of ["【模拟】", expected, "落地状态未核实", "示例事件"])
      assert.ok(text.includes(part), text);
    assert.equal($("#hint").title, text);
  }
});

test("manual J uses live landing config, descent reports the actual controller", () => {
  const {$, run} = view();
  run("S.mode='ros'; isGatePhase = p => p === 'gate'; SEG = {}; PHASE = {};");
  run("var hp={config:{agl_landing:'激光辅助'}}; updateHint({phase:'gate',gate:{seg:'manual'},height_protection:hp})");
  assert.match($("#hint-t").textContent, /J 正常降落（激光辅助）.*L 请求 PX4 紧急降落/);
  run("updateHint({phase:'gate',gate:{seg:'manual'}})");
  assert.doesNotMatch($("#hint-t").textContent, /激光辅助/);
  assert.match($("#hint-t").textContent, /J 正常降落.*L 请求 PX4/);
  run("updateHint({phase:'gate',gate:{seg:'manual'},mission:{stage:'patrol',state:'paused'},height_protection:{config:{agl_landing:'局部 Z'}}})");
  assert.match($("#hint-t").textContent, /巡逻已暂停.*J 正常降落（局部 Z）.*L 请求 PX4/);
  run("updateHint({phase:'descend',height_protection:hp})");
  assert.doesNotMatch($("#hint-t").textContent, /激光辅助降落中/);
  run("hp.latest={phase:'descend',decision:{state:'laser_landing'}}; updateHint({phase:'descend',height_protection:hp})");
  assert.match($("#hint-t").textContent, /激光辅助降落中.*L.*PX4.*落地状态未核实/);
  run("updateHint({phase:'descend',land:true,height_protection:hp})");
  assert.match($("#hint-t").textContent, /正在交接 PX4/);
  assert.doesNotMatch($("#hint-t").textContent, /按 L/);
});

test("laser wait replaces old review instructions and yields to landing", () => {
  const {$, run} = view();
  run("S.mode='ros'; isGatePhase = p => p === 'gate'; SEG = {}; PHASE = {};");
  run(`var paused={phase:'gate',gate:{seg:'patrol_review'},patrol:{state:'patrol_review'},
    height_protection:{latest:{laser_hold:{paused:true, reason:'复核稳定回波',remaining_s:1.23}}}};
    updateHint(paused)`);
  assert.match($("#hint-t").textContent, /局部位置保持.*复核稳定回波.*1.23 s.*确认无效.*L 请求 PX4/);
  assert.doesNotMatch($("#hint-t").textContent, /y 回车|T 恢复/);
  run(`fx = (v,n)=>v.toFixed(n);
    Object.assign(paused.height_protection.latest.laser_hold,{restoring:true, target_m:1.64}); updateHint(paused)`);
  assert.match($("#hint-t").textContent, /激光恢复原高度.*目标净空 1.64 m.*确认无效.*L 请求 PX4/);
  assert.doesNotMatch($("#hint-t").textContent, /局部位置保持|y 回车|T 恢复/);
  run("updateHint({...paused,land:true})");
  assert.doesNotMatch($("#hint-t").textContent, /复核稳定回波|激光恢复原高度/);
});

test("stage overrides stay visible for global preset and survive round trip", () => {
  const {$, run} = view();
  run(`var stages = ["agl_takeoff","agl_manual","agl_patrol","agl_dock","agl_landing"];
    var names = [...stages, "agl_primary","agl_recovery","agl_wait_s","agl_reacquire_s"];
    var controls = names.map(k => Object.assign($('[data-k="'+k+'"]'), {dataset:{k},value:""}));
    document.querySelector = $;
    $$ = q => q === "#cfg-form [data-k]" ? controls : [];
    $("#cfg-adv").querySelectorAll = () => [];
    SCHEMA = {knobs:names.map(key=>({key}))};
    controls[1].value = "局部 Z"; controls[2].value = "激光定高";
    controls[5].value = "全局"; controls[6].value = "直接处置";
    applyTaskFilter()`);
  assert.ok(run(`stages.every(k=>!$('.f[data-f="'+k+'"]').hidden)`));
  assert.equal($('.f[data-f="agl_wait_s"]').hidden, true);
  assert.equal(run("readKnobs().agl_manual"), "局部 Z");
  assert.equal(run("readKnobs().agl_patrol"), "激光定高");
  assert.equal(run("readKnobs().agl_takeoff"), undefined);
  run('controls[6].value="自动续飞"; applyTaskFilter()');
  assert.equal($('.f[data-f="agl_reacquire_s"]').hidden, false);
  run(`nz = Number.isFinite; fx = String; drawTop = drawHeight = () => {};
    PREVIEWS.dash.rows = () => "";
    renderPreview({ok:true, derived:{height_protection:{agl_takeoff:"激光辅助",agl_landing:"局部 Z",
      agl_manual:"局部 Z",agl_patrol:"激光定高",agl_dock:"局部 Z",agl_surface:"短草地",agl_recovery:"自动续飞",
      agl_wait_s:3,agl_reacquire_s:.5,agl_loss:"请求 PX4 降落"}}})`);
  assert.match($("#pv-env").innerHTML, /局部 Z \/ 激光定高 \/ 局部 Z.*短草地.*3 s.*0.5 s.*自动续飞.*激光辅助 \/ 局部 Z/);
});

test("laser fault in manual suppresses patrol restart and reanchor hints", () => {
  const {$, run} = view();
  run("S.mode='ros'; isGatePhase = p => p === 'gate'; SEG = {}; PHASE = {};");
  run(`updateHint({phase:'gate',gate:{seg:'manual'},patrol:{state:'patrol_handoff'},
    mission:{stage:'patrol',state:'paused'},height_protection:{latest:{laser_hold:{fault:'断流'}}}})`);
  const text = $("#hint-t").textContent;
  assert.match(text, /断流.*局部 Z 手动.*J 正常降落.*L 请求 PX4/);
  assert.doesNotMatch(text, /T 恢复|V 重设|N 切/);
});

test("dash deferral and handoff confirmation remain distinct from touchdown", () => {
  const {$, run} = view();
  run("S.mode='ros'; isGatePhase = p => p === 'gate'; SEG = {}; PHASE = {};");
  run("updateHint({phase:'gate',gate:{seg:'dash'}})");
  assert.match($("#hint-t").textContent, /L 仅记录.*结束后才交接/);
  run("updateHint({phase:'gate',land:true,gate:{seg:'brake',land_deferred:'gate L 键'}})");
  assert.match($("#hint-t").textContent, /已收到降落请求.*结束后才交接/);
  for (const [state, expected] of [["requested", "等待 PX4 确认"], ["confirmed", "PX4 已确认 AUTO.LAND"],
                                  ["unconfirmed", "PX4 接管未确认"]]) {
    run(`updateHint({phase:'auto_land',land:true,landing_handoff:'${state}'})`);
    assert.ok($("#hint-t").textContent.includes(expected));
    assert.match($("#hint-t").textContent, /落地状态未核实/);
  }
  assert.equal($("#hint").className, "bad");
});

test("phase without request and request without reason do not invent data", () => {
  const {$, run} = view();
  run("S.mode='ros'; updateHint({phase:'auto_land',land:false})");
  assert.equal($("#hint-t").textContent, "遥测阶段：自动降落 · 落地状态未核实");
  run("updateHint({phase:'hover',land:true,land_reason:'  '})");
  assert.match($("#hint-t").textContent, /未上报请求原因/);
  assert.doesNotMatch($("#hint-t").textContent, /缓降中|已落地/);
});

test("missing telemetry replaces previous landing message without guessing a cause", () => {
  const {$, run} = view();
  run("updateHint({phase:'descend'}); S={mode:'ros',telemetry_age:7.5,pose:{age:0.1}}; updateHint(null)");
  assert.match($("#hint-t").textContent, /状态未知.*7.5 秒.*仅有位姿/);
  run("S.telemetry_age=null; S.pose=null; updateHint(null)");
  assert.match($("#hint-t").textContent, /无可用遥测时间.*无新鲜位姿/);
});

test("disconnect, abort and takeover override landing reports", () => {
  const {$, run} = view();
  run("updateHint({phase:'auto_land',land:true,takeover:'test'})");
  assert.match($("#hint-t").textContent, /接管/);
  run("updateHint({phase:'auto_land',land:true,abort:true})");
  assert.match($("#hint-t").textContent, /FATAL/);
  run("lastOkMs-=5000; updateHint({phase:'auto_land',land:true})");
  assert.match($("#hint-t").textContent, /断开/);
});

test("launcher status compares current form config_digest and preview reports ROS/YAML diff", () => {
  const {$, run} = view();
  run("renderPreview({ok:true,monitor_mode:'ros',clearance_source:'ros',clearance_diff:['control_limits_m'],config_digest:'abc123'})");
  assert.match($("#pv-verdict").textContent, /差异/);
  run("lnFetchMs=Date.now(); LN={exists:true,command:'~/fly.sh',site:'demo',gen_ts:Date.now()/1000,now:Date.now()/1000,max_age:60,conf_missing:false,conf_changed:false,script_missing:false,script_changed:false,config_digest:'abc123'}; renderLauncher()");
  assert.match($("#ln-box").innerHTML, /✓ 当前网页表单与该启动脚本配置一致/);
  assert.equal($("#ln-box").className, "ln ok");
  run("LN.config_digest='def456'; renderLauncher()");
  assert.match($("#ln-box").innerHTML, /与磁盘配置不一致/);
  assert.doesNotMatch($("#ln-box").innerHTML, /✓/);
  run("LN.config_digest='abc123'; LN.conf_changed=true; renderLauncher()");
  assert.match($("#ln-box").innerHTML, /生成之后被改过/);
  assert.doesNotMatch($("#ln-box").innerHTML, /✓/);
  run("LN.conf_changed=false; LAST_PV.ok=false; renderLauncher()");
  assert.equal($("#ln-box").className, "ln bad");
  assert.doesNotMatch($("#ln-box").innerHTML, /✓/);
  run("LAST_PV.ok=true; LAST_PV.launcher_ok=false; renderLauncher()");
  assert.equal($("#ln-box").className, "ln bad");
  run("LAST_PV.launcher_ok=true; delete LN.config_digest; renderLauncher()");
  assert.match($("#ln-box").innerHTML, /摘要不完整/);
  assert.equal($("#ln-box").className, "ln warn");
});

test("second-pass warnings and differences are visible, duplicates show both sources once", () => {
  const {$, run} = view();
  run("renderPreview({ok:true,warnings:['shared'],launcher_warnings:['shared','extra'],launcher_clearance_diff:['field']})");
  assert.match($("#pv-verdict").textContent, /存在差异/);
  const list = $("#pv-warn").innerHTML;
  assert.equal(list.match(/shared/g).length, 1);
  assert.match(list, /档案预览、启动档案：shared/);
  assert.match(list, /启动档案：extra/);
  run("renderPreview({ok:true,clearance_comparison:'equal',launcher_clearance_comparison:'unavailable'})");
  assert.match($("#pv-verdict").textContent, /无法完成/);
  assert.doesNotMatch($("#pv-verdict").textContent, /字段相同/);
});

test("hint shows patrol review default track and paused/cancelled mission states", () => {
  const {$, run} = view();
  run("S.mode='ros'; isGatePhase = p => p === 'gate'; SEG = {}; PHASE = {};");
  run("updateHint({phase:'gate',gate:{seg:'patrol_review'},patrol:{state:'patrol_review',waypoint_id:'P1',default_track_id:9,remaining_s:25}})");
  assert.match($("#hint-t").textContent, /默认轨迹 9.*25 秒.*y 确认.*y <轨迹ID>.*n 继续巡逻.*回车/);
  run("updateHint({phase:'gate',gate:{seg:'patrol_review'},patrol:{state:'patrol_review',waypoint_id:'P1',recovering:true}})");
  assert.match($("#hint-t").textContent, /P1.*确认已作废.*重新确认/);
  run("updateHint({phase:'gate',gate:{seg:'manual'},mission:{state:'paused',stage:'patrol',paused_waypoint:'P1'}})");
  assert.match($("#hint-t").textContent, /巡逻已暂停.*P1.*T = 恢复.*N = 结束巡逻/);
  run("updateHint({phase:'gate',gate:{seg:'manual'},mission:{state:'cancelled',stage:'patrol'}})");
  assert.match($("#hint-t").textContent, /任务已取消.*终端 V.*重设 A/);
  run("updateHint({phase:'gate',gate:{seg:'manual'},mission:{state:'idle',stage:'patrol',patrol_anchor:{}}})");
  assert.match($("#hint-t").textContent, /T 从新 A 开始/);
  run("updateHint({phase:'gate',gate:{seg:'manual',patrol_anchor_error:'P2 超出范围'},mission:{stage:'patrol'}})");
  assert.match($("#hint-t").textContent, /A 点未更改.*P2 超出范围.*J 正常降落.*L 请求 PX4/);
  run("updateHint({phase:'gate',gate:{seg:'manual'},mission:{stage:'dock'},patrol:{state:'patrol_handoff'}})");
  assert.match($("#hint-t").textContent, /终端 V 重设 A 后可按 T 从头巡逻/);
});

function patrolEditorHarness({width = 400, height = 280, radius = 10} = {}) {
  const state = {width, height, texts: [], changes: 0};
  const ctx2d = {
    moveTo() {}, lineTo() {}, beginPath() {}, stroke() {}, fill() {}, arc() {},
    setLineDash() {}, clearRect() {}, setTransform() {},
    fillText(t) { state.texts.push(String(t)); },
  };
  const buttons = ["out", "near", "fit", "all", "in"].map(op => {
    const b = {dataset: {patrolZoom: op}, addEventListener(_ev, fn) { b._click = fn; }};
    return b;
  });
  const canvasListeners = {};
  const winListeners = {};
  const makeEl = () => ({
    hidden: false, checked: false, disabled: false, value: "", textContent: "",
    get clientWidth() { return state.width; },
    get clientHeight() { return state.height; },
    rows: [], dataset: {},
    classList: {toggle() {}},
    addEventListener(ev, fn) { (canvasListeners[ev] ||= []).push(fn); },
    setPointerCapture() {},
    querySelector() { return makeEl(); },
    querySelectorAll() { return []; },
    replaceChildren() { this.rows = []; },
    insertRow() {
      const r = makeEl();
      r.insertCell = () => ({append() {}});
      this.rows.push(r);
      return r;
    },
    add() {},
    setAttribute() {},
    getBoundingClientRect() { return {left: 0, top: 0, width: state.width, height: state.height}; },
    getContext() { return ctx2d; },
    parentElement: {},
  });
  const canvas = makeEl();
  const root = {
    hidden: false,
    querySelector(sel) { return sel === "canvas" ? canvas : makeEl(); },
    querySelectorAll(sel) { return sel === "[data-patrol-zoom]" ? buttons : []; },
  };
  const sandbox = {
    window: {
      devicePixelRatio: 1,
      addEventListener(ev, fn) { (winListeners[ev] ||= []).push(fn); },
    },
    document: {createElement: makeEl},
    Option: function(t, v) { return {text: t, value: v}; },
    C: {grid: "#222", line2: "#444", muted: "#888", bad: "#f00", text: "#fff", sp: "#0af"},
    css: () => "sans-serif",
    clamp: (v, lo, hi) => Math.max(lo, Math.min(hi, v)),
    fx: (v, d = 1) => Number(v).toFixed(d),
    takeoffHeightText: () => "1.5m",
    takeoffTimeoutText: () => "15s",
    prep: () => { state.texts.length = 0; return {ctx: ctx2d, w: state.width, h: state.height}; },
    niceStep: x => { const p = Math.pow(10, Math.floor(Math.log10(x))); const m = x / p; return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p; },
  };
  vm.createContext(sandbox);
  vm.runInContext(fs.readFileSync(path.join(__dirname, "../vb09/web/views/patrol.js"), "utf8"), sandbox);
  const ed = sandbox.createPatrolEditor(root, {
    version: 1, target: "红点", modes: ["dock", "dash", "shadow"],
    defaults: {speed_mps: 0.6}, review_timeout_s: 30, dwell_range_s: [0.5, 5],
  }, () => { state.changes += 1; });
  ed.setContext("红点", "dock");
  ed.setFields({
    patrol_enabled: "true",
    patrol_plan: JSON.stringify({version: 1, heading_reference: "takeoff_heading", waypoints: [{id: "P1", x_m: 1.2, y_m: 0.5, z_m: 1.5}]}),
  });
  const setRadius = xy => ed.renderPreview({
    xy_soft: xy, takeoff_height: 1.5,
    patrol: {
      xy_limit_m: xy, outbound: [{id: "A", z_m: 1.5}, {id: "P1", z_m: 1.5}],
      distance_m: 1.3, max_radius_m: 1.3, transit_s: 2, observation_s: 4,
      turn_rate_deg_s: 30, dwell_s: 1, next_mode: "dock",
    },
  }, []);
  setRadius(radius);
  const fire = (ev, payload = {}) => {
    for (const fn of (canvasListeners[ev] || [])) fn({preventDefault() {}, ...payload});
  };
  const resize = (w, h) => {
    state.width = w;
    state.height = h;
    for (const fn of (winListeners.resize || [])) fn();
  };
  const hoverLabel = () => state.texts.find(t => /^X [+-]\d+\.\d+ m, Y [+-]\d+\.\d+ m$/.test(t)) || null;
  const gridStep = () => parseFloat(state.texts.find(t => t.endsWith(" m/格")));
  const clickZoom = op => buttons.find(b => b.dataset.patrolZoom === op)._click();
  return {ed, state, setRadius, fire, resize, hoverLabel, gridStep, clickZoom};
}

test("patrol map zooms down to sub-meter grid even at large xy_radius", () => {
  const h = patrolEditorHarness();
  for (const xy of [50, 200]) {
    h.setRadius(xy);
    h.clickZoom("near");
    assert.ok(h.gridStep() <= 2, `xy=${xy} near step too large: ${h.gridStep()}`);

    h.clickZoom("fit");
    assert.ok(h.gridStep() <= 1, `xy=${xy} fit step too large: ${h.gridStep()}`);

    for (let i = 0; i < 12; i++) h.clickZoom("in");
    assert.ok(h.gridStep() <= 0.5, `xy=${xy} max zoom step too large: ${h.gridStep()}`);
  }
});

test("patrol map leaves wheel scrolling to the page and preserves click coordinates", () => {
  const h = patrolEditorHarness({width: 400, height: 280, radius: 10});
  const pos = {pointerId: 1, button: 0, clientX: 259, clientY: 81};
  h.fire("pointermove", pos);
  const before = h.hoverLabel();
  for (const deltaY of [-120, 120, 2]) {
    h.fire("wheel", {clientX: 100, clientY: 140, deltaY,
      preventDefault() { assert.fail("wheel scrolling was blocked"); }});
    h.fire("pointermove", pos);
    assert.equal(h.hoverLabel(), before);
  }
  assert.equal(h.state.changes, 0);
  h.fire("pointerdown", pos);
  h.fire("pointerup", pos);
  assert.equal(h.state.changes, 1);
  assert.deepEqual(JSON.parse(h.ed.readFields().patrol_plan).waypoints[1],
    {id: "P2", x_m: 5, y_m: 5, z_m: 1.5});
});

test("patrol map hover coordinates stay synced across pan, release, button zoom, cancel drag, resize and touch", () => {
  const h = patrolEditorHarness({width: 400, height: 280, radius: 10});

  // 1) 平移后保持鼠标静止 + 平移后直接释放鼠标：读数应与新视图一致且无滞后跳变，且不误加航点
  h.fire("pointermove", {pointerId: 1, clientX: 100, clientY: 140});
  const grabLabel = h.hoverLabel();
  assert.ok(grabLabel, "initial hover label should exist");
  h.fire("pointerdown", {pointerId: 1, button: 0, pointerType: "mouse", clientX: 100, clientY: 140});
  h.fire("pointermove", {pointerId: 1, pointerType: "mouse", clientX: 150, clientY: 140});
  const afterPanStill = h.hoverLabel();
  // 拖动画布平移时，光标正下方的世界坐标应始终跟手（保持抓住时的世界坐标），不能滞后跳变
  assert.equal(afterPanStill, grabLabel);
  h.fire("pointerup", {pointerId: 1, pointerType: "mouse", clientX: 150, clientY: 140});
  const afterRelease = h.hoverLabel();
  assert.equal(afterRelease, grabLabel);
  // 同一像素再次触发 pointermove，坐标不能跳变
  h.fire("pointermove", {pointerId: 1, pointerType: "mouse", clientX: 150, clientY: 140});
  assert.equal(h.hoverLabel(), afterRelease);
  assert.equal(JSON.parse(h.ed.readFields().patrol_plan).waypoints.length, 1);

  // 2) 按钮以视图中心缩放，放大再缩小后读数恢复，不改动航线
  h.fire("pointermove", {pointerId: 1, clientX: 260, clientY: 100});
  const beforeZoom = h.hoverLabel();
  h.clickZoom("in");
  assert.notEqual(h.hoverLabel(), beforeZoom);
  h.clickZoom("out");
  assert.equal(h.hoverLabel(), beforeZoom);
  assert.equal(h.state.changes, 0);
  // 连续放大到上限后，悬浮读数仍与后续同位 pointermove 一致
  for (let i = 0; i < 25; i++) h.clickZoom("in");
  const atMaxZoom = h.hoverLabel();
  h.fire("pointermove", {pointerId: 1, clientX: 260, clientY: 100});
  assert.equal(h.hoverLabel(), atMaxZoom);

  // 3) 取消拖动后坐标恢复到拖动前视图下的当前光标位置
  h.clickZoom("all");
  h.fire("pointermove", {pointerId: 2, clientX: 180, clientY: 140});
  const expectedAt180 = h.hoverLabel();
  h.fire("pointerdown", {pointerId: 2, button: 0, pointerType: "mouse", clientX: 120, clientY: 140});
  h.fire("pointermove", {pointerId: 2, pointerType: "mouse", clientX: 180, clientY: 140});
  h.fire("pointercancel", {pointerId: 2, pointerType: "mouse", clientX: 180, clientY: 140});
  assert.equal(h.hoverLabel(), expectedAt180);
  h.fire("pointermove", {pointerId: 2, clientX: 180, clientY: 140});
  assert.equal(h.hoverLabel(), expectedAt180);

  // 4) 改变窗口大小后坐标按新画布尺寸重算，且光标落到画布外时隐藏
  h.fire("pointermove", {pointerId: 2, clientX: 250, clientY: 100});
  const beforeResize = h.hoverLabel();
  h.resize(300, 200);
  const afterResize = h.hoverLabel();
  assert.notEqual(afterResize, beforeResize);
  h.fire("pointermove", {pointerId: 2, clientX: 250, clientY: 100});
  assert.equal(h.hoverLabel(), afterResize);
  h.resize(200, 150);
  assert.equal(h.hoverLabel(), null);

  // 5) 触摸结束后清除悬浮提示（含正常松手与取消拖动）
  h.resize(400, 280);
  h.fire("pointerdown", {pointerId: 9, button: 0, pointerType: "touch", clientX: 120, clientY: 140});
  h.fire("pointermove", {pointerId: 9, pointerType: "touch", clientX: 160, clientY: 140});
  assert.ok(h.hoverLabel());
  h.fire("pointerup", {pointerId: 9, pointerType: "touch", clientX: 160, clientY: 140});
  assert.equal(h.hoverLabel(), null);

  h.fire("pointerdown", {pointerId: 10, button: 0, pointerType: "touch", clientX: 120, clientY: 140});
  h.fire("pointermove", {pointerId: 10, pointerType: "touch", clientX: 160, clientY: 140});
  h.fire("pointercancel", {pointerId: 10, pointerType: "touch", clientX: 160, clientY: 140});
  assert.equal(h.hoverLabel(), null);
});

test("legacy return states are explicitly marked as historical without dropping compatibility", () => {
  const elements = new Map();
  const $ = id => {
    if (!elements.has(id)) elements.set(id, {hidden: true, textContent: ""});
    return elements.get(id);
  };
  const sandbox = vm.createContext({
    document: {querySelector: $, querySelectorAll: () => [], documentElement: {}},
    getComputedStyle: () => ({getPropertyValue: () => ""}),
    localStorage: {getItem: () => null, setItem() {}},
    $, $$: () => [],
  });
  for (const file of ["core.js", "views/monitor.js"]) {
    const filename = path.join(__dirname, "../vb09/web", file);
    vm.runInContext(fs.readFileSync(filename, "utf8"), sandbox, {filename});
  }
  assert.match(vm.runInContext("PHASE.return_home", sandbox), /历史/);
  assert.match(vm.runInContext("PHASE_HINT.return_home", sandbox), /历史任务/);
  vm.runInContext("renderPatrol({state:'patrol_return', waypoint_id:'P1'})", sandbox);
  assert.equal($("#patrol-status").hidden, false);
  assert.match($("#patrol-status").textContent, /原路回收（旧版状态）/);
  assert.match($("#patrol-status").textContent, /P1/);
  vm.runInContext("renderPatrol({state:'patrol_scan'}, {position:[13,23,11.5],yaw_deg:90}, [10,20,10,0])", sandbox);
  assert.match($("#patrol-status").textContent, /新 A 相对起飞点 .*3.00, 3.00, 1.50.*90.0°/);
});
