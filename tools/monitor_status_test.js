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
  assert.match($("#hint-t").textContent, /默认轨迹 9.*25 秒/);
  run("updateHint({phase:'gate',gate:{seg:'manual'},mission:{state:'paused',stage:'patrol',paused_waypoint:'P1'}})");
  assert.match($("#hint-t").textContent, /巡逻已暂停.*P1.*T = 恢复.*N = 结束巡逻/);
  run("updateHint({phase:'gate',gate:{seg:'manual'},mission:{state:'cancelled',stage:'patrol'}})");
  assert.match($("#hint-t").textContent, /任务已取消/);
});

test("patrol map zooms down to sub-meter grid even at large xy_radius", () => {
  const texts = [];
  const ctx2d = {
    moveTo() {}, lineTo() {}, beginPath() {}, stroke() {}, fill() {}, arc() {},
    setLineDash() {}, clearRect() {}, setTransform() {},
    fillText(t) { texts.push(t); },
  };
  const buttons = ["out", "near", "fit", "all", "in"].map(op => {
    const b = {dataset: {patrolZoom: op}, addEventListener(_ev, fn) { b._click = fn; }};
    return b;
  });
  const makeEl = () => ({
    hidden: false, checked: false, disabled: false, value: "", textContent: "",
    clientWidth: 400, clientHeight: 280, rows: [], dataset: {},
    classList: {toggle() {}},
    addEventListener() {},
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
    getBoundingClientRect() { return {left: 0, top: 0, width: 400, height: 280}; },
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
    window: {devicePixelRatio: 1, addEventListener() {}},
    document: {createElement: makeEl},
    Option: function(t, v) { return {text: t, value: v}; },
    C: {grid: "#222", line2: "#444", muted: "#888", bad: "#f00", text: "#fff", sp: "#0af"},
    css: () => "sans-serif",
    clamp: (v, lo, hi) => Math.max(lo, Math.min(hi, v)),
    fx: (v, d = 1) => Number(v).toFixed(d),
    takeoffHeightText: () => "1.5m",
    takeoffTimeoutText: () => "15s",
    prep: () => ({ctx: ctx2d, w: 400, h: 280}),
    niceStep: x => { const p = Math.pow(10, Math.floor(Math.log10(x))); const m = x / p; return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p; },
  };
  vm.createContext(sandbox);
  vm.runInContext(fs.readFileSync(path.join(__dirname, "../vb09/web/views/patrol.js"), "utf8"), sandbox);
  const ed = sandbox.createPatrolEditor(root, {
    version: 1, target: "红点", modes: ["dock", "dash", "shadow"],
    defaults: {speed_mps: 0.6}, review_timeout_s: 30, dwell_range_s: [0.5, 5],
  }, () => {});
  ed.setContext("红点", "dock");
  ed.setFields({
    patrol_enabled: "true",
    patrol_plan: JSON.stringify({version: 1, heading_reference: "takeoff_heading", waypoints: [{id: "P1", x_m: 1.2, y_m: 0.5, z_m: 1.5}]}),
  });
  for (const xy of [50, 200]) {
    ed.renderPreview({
      xy_soft: xy, takeoff_height: 1.5,
      patrol: {
        xy_limit_m: xy, outbound: [{id: "A", z_m: 1.5}, {id: "P1", z_m: 1.5}],
        distance_m: 1.3, max_radius_m: 1.3, transit_s: 2, observation_s: 4,
        turn_rate_deg_s: 30, dwell_s: 1, next_mode: "dock",
      },
    }, []);
    texts.length = 0;
    buttons.find(b => b.dataset.patrolZoom === "near")._click();
    const nearStep = parseFloat(texts.find(t => t.endsWith(" m/格")));
    assert.ok(nearStep <= 2, `xy=${xy} near step too large: ${nearStep}`);

    texts.length = 0;
    buttons.find(b => b.dataset.patrolZoom === "fit")._click();
    const fitStep = parseFloat(texts.find(t => t.endsWith(" m/格")));
    assert.ok(fitStep <= 1, `xy=${xy} fit step too large: ${fitStep}`);

    const zoomIn = buttons.find(b => b.dataset.patrolZoom === "in");
    for (let i = 0; i < 12; i++) { texts.length = 0; zoomIn._click(); }
    const maxStep = parseFloat(texts.find(t => t.endsWith(" m/格")));
    assert.ok(maxStep <= 0.5, `xy=${xy} max zoom step too large: ${maxStep}`);
  }
});
