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
  run("lnFetchMs=Date.now(); LN={exists:true,command:'~/fly.sh',site:'demo',gen_ts:Date.now()/1000,now:Date.now()/1000,max_age:60,config_digest:'abc123'}; renderLauncher()");
  assert.match($("#ln-box").innerHTML, /一致/);
  run("LN.config_digest='def456'; renderLauncher()");
  assert.match($("#ln-box").innerHTML, /不一致/);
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
