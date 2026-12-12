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
