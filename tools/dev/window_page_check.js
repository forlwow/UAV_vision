"use strict";
// node tools/dev/window_page_check.js --dry-run [截图路径]，使用本地 Playwright 和模拟监控。
const {chromium} = require("playwright");
const {spawn, execFileSync} = require("node:child_process");
const assert = require("node:assert/strict");
const fs = require("node:fs"), os = require("node:os"), path = require("node:path"), net = require("node:net");
const {setTimeout: wait} = require("node:timers/promises");
const cwd = path.resolve(__dirname, "../..");

async function check() {
  assert.equal(process.argv[2], "--dry-run");
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "window-monitor-"));
  const out = path.resolve(process.argv[3] || root);
  fs.mkdirSync(out, {recursive:true});
  const log = path.join(root, "run.zip");
  execFileSync("python3", ["-c", "import sys,zipfile; zipfile.ZipFile(sys.argv[1], 'w').close()", log]);
  const socket = net.createServer();
  await new Promise(resolve => socket.listen(0, "127.0.0.1", resolve));
  const port = socket.address().port, url = "http://127.0.0.1:" + port;
  await new Promise(resolve => socket.close(resolve));
  const monitor = spawn("python3", ["-B", "flight_monitor.py", "--fake", "--fake-kind", "reddot",
    "--window-log", log, "--port", String(port), "--nice", "0"], {cwd, env:{...process.env, HOME:root}});
  monitor.stderr.pipe(process.stderr);
  let browser;
  try {
    for (let i=0; i<50 && monitor.exitCode === null; i++) {
      if (await fetch(url).then(r => r.ok, () => false)) break;
      await wait(100);
    }
    assert.equal(monitor.exitCode, null);
    browser = await chromium.launch({executablePath:process.env.CHROME_PATH});
    const page = await browser.newPage({viewport:{width:1366, height:768}});
    page.setDefaultTimeout(6000);
    const errors = [], posts = [];
    page.on("pageerror", e => errors.push(e.message));
    page.on("request", req => {if (req.method() === "POST") posts.push(new URL(req.url()).pathname);});
    const $ = sel => page.locator(sel);
    const valid = () => $("#win-settings .verdict.ok").waitFor();
    const open = async () => {
      await $('[data-tab="cfg"]').click();
      await $("[data-window-settings]").click();
      await valid();
    };
    await page.goto(url);
    await open();
    const target = await $('[data-k="target"]').inputValue();
    // A stale click left over from the red-dot pane must not submit a selection.
    await page.evaluate(async () => {
      S.gate = {kind:"reddot"};
      await dotPost({mode:"none"});
    });
    assert.equal(await $("#win-form label").count(), 49);
    assert.equal(await $("#win-form label:visible").count(), 6);
    assert.equal(await $("#win-form details").count(), 7);
    assert.equal(await $("#win-form details[open]").count(), 0);
    assert.equal(await $("#win-form label small:not(:empty)").count(), 49);
    const recovery = $("#win-form summary").filter({hasText:"刹停与复核"});
    await recovery.click();
    assert.equal(await $("#win-brake_recovery_s").inputValue(), "1.8");
    assert.match(await $("#win-recheck_sigma_deg-help").textContent(), /不能改写窗面/);
    await $("#win-recheck_sigma_deg").fill("1.9");
    await $("#win-status.bad").waitFor();
    assert.equal(await $("#win-save").isDisabled(), true);
    await $("#win-recheck_sigma_deg").fill("1.7");
    await valid();
    assert.equal(await $("#win-far_review_s").inputValue(), "3");
    await $("#win-far_review_s").fill("2.6");
    await valid();
    await recovery.click();
    const protection = $("#win-form summary").filter({hasText:"引导与保护"});
    await protection.click();
    assert.equal(await $("#win-confirm_timeout_s").inputValue(), "4");
    await $("#win-confirm_timeout_s").fill("1.05");
    await valid();
    await protection.click();
    assert.equal(await $("#win-max_speed_mps").inputValue(), "0.8");
    await $("#win-max_speed_mps").fill("1.2");
    await $("#win-status.bad").waitFor();
    assert.equal(await $("#win-save").isDisabled(), true);
    await $("#win-max_speed_mps").fill("0.8");
    await valid();
    assert.equal(await $("#win-settings #sv-go").count(), 0);
    await page.screenshot({path:path.join(out, "window-settings.png")});
    const hover = $("#win-form summary").filter({hasText:"到位悬停"});
    await hover.click();
    await $("#win-hover_yaw_dps").scrollIntoViewIfNeeded();
    await page.screenshot({path:path.join(out, "window-hover.png")});
    await $("#win-hover_speed_mps").fill("0.07");
    await valid();
    await hover.click();
    await $("#win-target_m").fill("3.9");
    await $("#win-status.bad").waitFor();
    assert.equal(await $("#win-save").isDisabled(), true);
    await $("#win-target_m").fill("4.5");
    await valid();
    await $("#win-form summary").filter({hasText:"多帧定窗"}).click();
    assert.match(await $("#win-min_fit_span_s-help").textContent(), /100 ms/);
    await $("#win-min_fit_span_s").fill("0.6");
    await valid();
    assert.match(await $("#win-min_fit_span_s-help").textContent(), /150 ms/);
    await $("#win-min_fit_span_s").fill("0.4");
    await valid();
    await $("#win-fit_frames").fill("4");
    await $("#win-status.bad").waitFor();
    assert.match(await $("#win-status").textContent(), /拟合缓存/);
    await $("#win-fit_frames").fill("16");
    await valid();
    await $("#win-changes summary").click();
    await $(".window-fields").evaluate(d => { d.scrollTop = d.scrollHeight; });
    await page.screenshot({path:path.join(out, "window-advanced.png")});
    const download = async (selector, name) => {
      const [item] = await Promise.all([page.waitForEvent("download"), $(selector).click()]);
      const dest = path.join(out, name || item.suggestedFilename());
      await item.saveAs(dest);
      return dest;
    };
    const filename = await download("#win-save");
    const data = JSON.parse(fs.readFileSync(filename));
    assert.equal(data.target_m, 4.5);
    assert.equal(data.fit_frames, 16);
    assert.equal(data.mode, "visual");
    assert.equal(Object.keys(data).length, 49);
    assert.equal(data.coarse_spread_m, .75);
    assert.equal(data.recheck_sigma_deg, 1.7);
    assert.equal(data.hover_speed_mps, .07);
    assert.equal(data.confirm_timeout_s, 1.05);
    assert.equal(data.far_review_s, 2.6);
    assert.equal(data.arrival_tol_m, .02);
    execFileSync("python3", ["-B", "-c", "import sys; from vb09.perception.window.settings import WindowSettings; assert WindowSettings.load(sys.argv[1]).fit_frames == 16", filename], {cwd});
    assert.deepEqual(fs.readFileSync(await download("#win-log")), fs.readFileSync(log));
    assert.equal((await fetch(url + "/api/window/log.zip?path=other.zip")).status, 404);
    await $("#win-reset").click();
    await valid();
    assert.equal(await $("#win-fit_frames").inputValue(), "12");
    const original = await download("#win-save", "window-default.json");
    assert.equal(JSON.parse(fs.readFileSync(original)).target_m, 4);
    await $("#win-file").setInputFiles(filename);
    await valid();
    assert.equal(await $("#win-fit_frames").inputValue(), "16");
    assert.equal(await $("#win-hover_speed_mps").inputValue(), "0.07");
    assert.equal(await $("#win-recheck_sigma_deg").inputValue(), "1.7");
    await $("#win-file").setInputFiles({name:"bad.json",mimeType:"application/json",
      buffer: Buffer.from('{"target_m":1, "mode":"blind"}')});
    await $("#win-message").filter({hasText:"载入失败"}).waitFor();
    assert.equal(await $("#win-target_m").inputValue(), "4.5");
    await $("#win-mode").selectOption("observe");
    await valid();
    assert.match(await $("#win-status").textContent(), /仅观测/);
    await page.setViewportSize({width:736,height:900});
    assert.equal(await $("#win-settings").evaluate(d => d.scrollWidth <= d.clientWidth), true);
    await $("#win-close").click();
    assert.equal(await $('[data-k="target"]').inputValue(), target);
    await page.evaluate(async () => {
      S.gate = {kind:"window"};
      await dotPost({mode:"track", trk_id:1});
    });
    assert.ok(posts.every(p => ["/api/preview", "/api/window/preview"].includes(p)), JSON.stringify(posts));
    await page.reload();
    await open();
    assert.equal(await $("#win-mode").inputValue(), "observe");
    assert.equal(await $("#win-target_m").inputValue(), "4.5");
    await $("#win-close").click();
    fs.unlinkSync(log);
    await open();
    assert.equal(await $("#win-log").isDisabled(), true);
    assert.equal((await fetch(url + "/api/window/log.zip")).status, 404);
    await $("#win-close").click();
    await $('[data-pick="target"][data-v="窗户"]').click();
    await $('[data-localization="micovio"]').click();
    await $("#pv-verdict.ok").filter({hasText:"MicoVIO · 窗户 check"}).waitFor();
    assert.match(await $("#pv-verdict").textContent(), /无法独立确认原始视觉流/);
    assert.match(await $("#pv-env").textContent(), /仅 MAV_ODOM_LP=1 时监测原始视觉断供/);
    // 同步渲染模拟的飞行遥测。旧遥测、预检中及 LP=0 都不能显示原始流有效。
    const states = await page.evaluate(() => {
      const prev = S;
      function read(change, alive=true) {
        const loc = {source:"micovio", valid:true, px4_valid:true, visual_valid:false,
                     preflight_checked:true, mav_odom_lp:0, ...change};
        S = {...prev, mode:"ros", startup_localization:"micovio", script_alive:alive,
             telemetry:{...prev.telemetry, localization:loc}};
        onState();
        renderSafety(tel());
        return {source:$("#cfg-live-source").textContent, chip:$("#c-z").title,
                cls:chipCls("#c-z"), safety:$("#saf-rows").textContent};
      }
      try {
        return {pending:read({preflight_checked:undefined}), stale:read({}, false),
                fused:read({}), fault:read({valid:false, fault:"融合定位故障"}),
                raw:read({mav_odom_lp:1, visual_valid:true})};
      } finally { S = prev; onState(); }
    });
    assert.match(states.pending.source, /来源预检未核实/);
    assert.match(states.stale.source, /等待任务预检/);
    assert.match(states.fused.chip, /仅 MAVROS 融合定位.*无法独立确认原始视觉流/);
    assert.match(states.fused.source, /无法独立确认原始视觉流/);
    assert.match(states.fused.safety, /无法独立确认原始流/);
    for (const state of [states.pending, states.stale, states.fused]) {
      assert.notEqual(state.cls, "ok");
      assert.doesNotMatch(state.safety, /视觉断供/);
    }
    assert.equal(states.fault.cls, "bad");
    assert.match(states.fault.source, /融合定位故障/);
    assert.match(states.raw.chip, /原始视觉回传有效/);
    assert.match(states.raw.safety, /视觉断供/);
    assert.equal(await $('[data-k="dock_dist"]').inputValue(), "4");
    await $('[data-window-live="drive"]').click();
    await $("#pv-verdict.ok").filter({hasText:"窗户 drive"}).waitFor();
    await page.reload();
    await $('[data-tab="cfg"]').click();
    await $("#pv-verdict.ok").filter({hasText:"MicoVIO · 窗户 check"}).waitFor();
    await $('[data-tab="help"]').click();
    await $("#hp-c-start").filter({hasText:"--target window --localization micovio -y"}).waitFor();
    assert.doesNotMatch(await $("#hp-c-start").textContent(), /source|_common/);
    assert.equal(await $("#hp-c-fly2 code").textContent(), "~/fly.sh");
    assert.equal(await $("#hp-c-start code").evaluate(el => el.scrollWidth <= el.clientWidth), true);
    assert.match(await $("#hp-c-tunnel").textContent(), /8080.*5568/);
    assert.match(await $("#hp-c-bridge").textContent(), /gcs_gate.py --target window --mode 2/);
    await $('[data-tab="cfg"]').click();
    await $('[data-pick="target"][data-v="红点"]').click();
    assert.equal(await $('[data-window-live]').count(), 0);
    assert.ok(posts.every(p => ["/api/preview", "/api/window/preview"].includes(p)), JSON.stringify(posts));
    assert.deepEqual(errors, []);
    console.log("window settings OK, no flight or selection requests", out);
  } finally {
    if (browser) await browser.close();
    monitor.kill();
  }
}
check().catch(e => { console.error(e); process.exitCode = 1; });
