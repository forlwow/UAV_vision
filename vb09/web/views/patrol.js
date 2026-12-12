"use strict";
// 巡逻航线编辑器。只读写档案字段，路线校验与里程计算来自 dry-run。
function createPatrolEditor(root, schema, onChange) {
  const get = s => root.querySelector(s);
  const toggle = get("[data-patrol-enable]");
  const fields = [...root.querySelectorAll("[data-plan]")];
  const headingReference = get("[data-patrol-heading-reference]");
  const siteHeadingFields = root.querySelectorAll("[data-patrol-site-heading]");
  const manual = get("[data-patrol-manual]");
  const canvas = get("canvas");
  const table = get("[data-patrol-points]");
  const summary = get("[data-patrol-summary]");
  const rawInput = get("[data-patrol-raw]");
  const bearingError = get("[data-patrol-bearing-error]");
  const columns = [
    ["id", "名称"], ["x_m", "X"], ["y_m", "Y"], ["z_m", "高度"],
    ["look_yaw_deg", "观察起始朝向"], ["scan_step_deg", "扫描步长"], ["dwell_s", "停留时间"],
  ];
  let flag, raw, plan = null, supported = false;
  let radius = null, takeoff = null, zoom = 1, panX = 0, panY = 0, badRows = new Set();
  let view = null, drag = null, pointer = null;

  const enabled = () => String(flag).toLowerCase() === "true";
  const blankPlan = () => ({version: schema.version, heading_reference: "takeoff_heading", waypoints: []});
  const usesTakeoffHeading = () => plan?.heading_reference === "takeoff_heading";
  const points = () => plan ? plan.waypoints : [];
  const finite = Number.isFinite;
  const round = value => Number(value.toFixed(3));
  const valueOf = input => input.value === "" ? null : Number(input.value);
  const mapSpan = () => Math.max(radius || 1, 0.1);
  // 允许任意 xy_radius（如 50 m / 200 m）下都能放大到约 ±0.6 m 视口（每格 0.2~0.5 m），方便短距离点选
  const maxZoom = () => Math.max(10, mapSpan() / 0.6);
  const baseScale = (w, h) => Math.max(1, Math.min(w, h) - 44) / (2 * mapSpan());
  function fitWaypoints() {
    const valid = points().filter(p => finite(p.x_m) && finite(p.y_m));
    if (!valid.length) { zoom = 1; panX = 0; panY = 0; return; }
    let minX = 0, maxX = 0, minY = 0, maxY = 0;
    for (const p of valid) {
      minX = Math.min(minX, p.x_m); maxX = Math.max(maxX, p.x_m);
      minY = Math.min(minY, p.y_m); maxY = Math.max(maxY, p.y_m);
    }
    const half = Math.max(1.5, (maxX - minX) / 2, (maxY - minY) / 2) * 1.25;
    panX = (minX + maxX) / 2;
    panY = (minY + maxY) / 2;
    zoom = clamp(mapSpan() / half, 0.5, maxZoom());
  }
  function decode(text) {
    const obj = JSON.parse(text);
    if (!obj || obj.version !== schema.version || !Array.isArray(obj.waypoints)
        || obj.waypoints.some(p => !p || typeof p !== "object" || Array.isArray(p))) {
      throw new Error("巡逻档案版本或航点格式错误");
    }
    return obj;
  }
  function loadDraft() {
    plan = null;
    if (!enabled()) return;
    try { plan = raw ? decode(raw) : blankPlan(); }
    catch (e) { rawInput.value = raw; }
  }
  function visibility() {
    const active = enabled();
    root.hidden = !supported && flag === undefined && raw === undefined;
    toggle.checked = active;
    toggle.disabled = !supported && !active;
    get("[data-patrol-editor]").hidden = !active || !plan;
    get("[data-patrol-repair]").hidden = !active || !!plan;
    get("[data-patrol-note]").textContent = !supported ? "适用于红点停靠 / 冲刺 / 影子档案"
      : active && !plan ? "修正档案 JSON 后载入，取消勾选即可关闭巡逻"
      : active ? "网页配置航线，确认红点后直接进入上方所选模式。取消勾选时保留航点"
      : raw !== undefined ? "巡逻已关闭，航点已保留" : "巡逻已关闭";
  }
  function showOptions() {
    if (!plan) return;
    headingReference.value = plan.heading_reference ?? "site";
    const relative = usesTakeoffHeading();
    for (const field of siteHeadingFields) field.hidden = relative;
    const direction = relative ? "起飞点静置时的机头方向" : "从起飞点指向你选的地面参考点";
    get("#patrol-axes").textContent = `航点使用起飞点局部坐标系，起飞点 A 为 (0, 0)。X 轴正方向是${direction}，面向该方向时左侧为 Y 轴正方向。`;
    for (const el of fields) {
      const key = el.dataset.plan;
      el.value = plan[key] ?? "";
      const fallback = schema.defaults[key];
      if (fallback !== undefined && el.tagName === "INPUT") el.placeholder = "默认 " + fallback;
    }
    get("[data-patrol-review-note]").textContent =
      `发现红点后原位等待终端确认（每次最长 ${schema.review_timeout_s} 秒，预演超时设置不影响此时限），确认后直接进入上方所选模式。每档停留建议 ${schema.dwell_range_s.join("–")} 秒，超出仅显示警告。`;
    manual.checked = plan.select_timeout_s === null;
    get('[data-plan="select_timeout_s"]').disabled = manual.checked;
  }
  function setField(object, key, value) {
    if (value === null && !["x_m", "y_m", "z_m", "site_yaw_enu_deg"].includes(key)) delete object[key];
    else object[key] = value;
  }
  function drawRows() {
    table.replaceChildren();
    points().forEach((point, i) => {
      const row = table.insertRow();
      const label = "航点 " + (i + 1) + " ";
      for (const [key, title] of columns) {
        let input;
        if (key === "scan_step_deg") {
          input = document.createElement("select");
          for (const [value, text] of [["", "默认"], ["45", "45°"], ["90", "90°"]]) {
            input.add(new Option(text, value));
          }
        } else {
          input = document.createElement("input");
          input.type = key === "id" ? "text" : "number";
          if (input.type === "number") input.step = "any";
          if (key === "look_yaw_deg") input.placeholder = "到达朝向";
        }
        input.setAttribute("aria-label", label + title);
        input.dataset.pointField = key;
        input.value = point[key] ?? "";
        row.insertCell().append(input);
      }
      const actions = row.insertCell();
      for (const [action, text, title, disabled] of [
        ["up", "↑", "上移", i === 0], ["down", "↓", "下移", i === points().length - 1],
        ["delete", "删除", "删除", false],
      ]) {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "btn sm";
        button.dataset.pointAction = action;
        button.textContent = text;
        button.setAttribute("aria-label", label + title);
        button.disabled = disabled;
        actions.append(button);
      }
    });
  }
  function markRows() {
    [...table.rows].forEach((row, i) => row.classList.toggle("invalid", badRows.has(i)));
  }
  function clearResult() {
    badRows = new Set();
    summary.textContent = "";
    markRows();
  }
  function commit() {
    raw = JSON.stringify(plan);
    clearResult();
    drawMap();
    onChange();
  }
  function addPoint(x, y) {
    const list = points();
    const used = new Set(list.map(p => String(p.id).trim()));
    let n = list.length + 1;
    while (used.has("P" + n)) n++;
    list.push({id: "P" + n, x_m: x, y_m: y, z_m: list[list.length - 1]?.z_m ?? takeoff});
    drawRows();
    commit();
    return table.rows[table.rows.length - 1];
  }
  function drawMap() {
    if (!enabled() || !plan || root.hidden || !canvas.clientWidth) return;
    const {ctx, w, h} = prep(canvas);
    zoom = clamp(zoom, 0.5, maxZoom());
    const scale = baseScale(w, h) * zoom;
    view = (drag && drag.index >= 0) ? drag.view : {x: w / 2 - panX * scale, y: h / 2 + panY * scale, scale};
    const {x, y} = view;
    const sc = view.scale;
    const sx = mx => x + mx * sc;
    const sy = my => y - my * sc;
    const step = niceStep(56 / Math.max(sc, 1e-6));
    function line(ax, ay, bx, by) {
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
    }
    ctx.lineWidth = 1;
    ctx.strokeStyle = C.grid;
    ctx.beginPath();
    const gap = step * sc;
    if (gap >= 8) {
      for (let u = ((x % gap) + gap) % gap; u < w; u += gap) line(u, 0, u, h);
      for (let v = ((y % gap) + gap) % gap; v < h; v += gap) line(0, v, w, v);
    }
    ctx.stroke();
    ctx.strokeStyle = C.line2;
    ctx.beginPath();
    if (y >= 0 && y <= h) line(0, y, w, y);
    if (x >= 0 && x <= w) line(x, 0, x, h);
    ctx.stroke();
    ctx.font = "12px " + css("--sans");
    ctx.fillStyle = C.muted;
    if (y >= 16 && y <= h - 4) ctx.fillText("X", w - 16, y - 5);
    if (x >= 0 && x <= w - 18) ctx.fillText("Y", x + 6, 15);
    ctx.beginPath();
    ctx.strokeStyle = C.muted;
    line(10, h - 10, 10 + gap, h - 10);
    ctx.stroke();
    ctx.fillText(round(step) + " m/格", 10, h - 16);
    if (pointer && pointer.cx >= 0 && pointer.cx <= w && pointer.cy >= 0 && pointer.cy <= h) {
      const hx = (pointer.cx - x) / sc;
      const hy = (y - pointer.cy) / sc;
      const label = `X ${hx >= 0 ? "+" : ""}${hx.toFixed(2)} m, Y ${hy >= 0 ? "+" : ""}${hy.toFixed(2)} m`;
      ctx.textAlign = "right";
      ctx.fillText(label, w - 10, h - 10);
      ctx.textAlign = "left";
    }
    if (radius > 0) {
      ctx.beginPath();
      ctx.strokeStyle = C.bad;
      ctx.arc(x, y, radius * sc, 0, 2 * Math.PI);
      ctx.stroke();
    }
    const a = {id: "A", x_m: 0, y_m: 0};
    const route = [a, ...points()];
    const validXY = p => finite(p.x_m) && finite(p.y_m);
    function trace(path, color, width, dash) {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.setLineDash(dash);
      ctx.beginPath();
      path.slice(1).forEach((b, i) => {
        const a = path[i];
        if (validXY(a) && validXY(b)) {
          line(sx(a.x_m), sy(a.y_m), sx(b.x_m), sy(b.y_m));
        }
      });
      ctx.stroke();
      ctx.setLineDash([]);
    }
    trace(route, C.sp, 4, []);
    route.forEach((p, i) => {
      if (!validXY(p)) return;
      const px = sx(p.x_m), py = sy(p.y_m);
      if (px < -50 || px > w + 50 || py < -50 || py > h + 50) return;
      const outside = radius > 0 && Math.hypot(p.x_m, p.y_m) > radius;
      ctx.fillStyle = i === 0 ? C.text : outside || badRows.has(i - 1) ? C.bad : C.sp;
      ctx.beginPath();
      ctx.arc(px, py, i === 0 ? 4 : 5, 0, 2 * Math.PI);
      ctx.fill();
      ctx.fillText(p.id || "航点 " + i, px + 8, py - 8);
      if (finite(p.look_yaw_deg)) {
        const angle = p.look_yaw_deg * Math.PI / 180;
        ctx.strokeStyle = ctx.fillStyle;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        line(px, py, px + 17 * Math.cos(angle), py - 17 * Math.sin(angle));
        ctx.stroke();
      }
    });
  }
  function canvasCoords(e) {
    const box = canvas.getBoundingClientRect();
    return {cx: e.clientX - box.left, cy: e.clientY - box.top, w: box.width, h: box.height};
  }
  function pointerPosition(e, transform) {
    const {cx, cy} = canvasCoords(e);
    return {x: (cx - transform.x) / transform.scale,
            y: (transform.y - cy) / transform.scale};
  }
  function dragPoint(e) {
    if (!drag || e.pointerId !== drag.id) return;
    const moved = Math.hypot(e.clientX - drag.clientX, e.clientY - drag.clientY) > 3;
    drag.moved = drag.moved || moved;
    if (!drag.moved) return;
    if (drag.index < 0) {
      panX = drag.panX - (e.clientX - drag.clientX) / drag.view.scale;
      panY = drag.panY + (e.clientY - drag.clientY) / drag.view.scale;
      drawMap();
      return;
    }
    const {x, y} = pointerPosition(e, drag.view);
    const point = points()[drag.index];
    point.x_m = round(x + drag.dx);
    point.y_m = round(y + drag.dy);
    const row = table.rows[drag.index];
    row.querySelector('[data-point-field="x_m"]').value = point.x_m;
    row.querySelector('[data-point-field="y_m"]').value = point.y_m;
    drawMap();
  }
  canvas.addEventListener("pointerdown", e => {
    if (!plan || !view || drag || e.button !== 0) return;
    const {cx, cy} = canvasCoords(e);
    pointer = {cx, cy};
    const {x, y} = pointerPosition(e, view);
    let index = -1, nearest = 13 / view.scale;
    points().forEach((p, i) => {
      if (!finite(p.x_m) || !finite(p.y_m)) return;
      const distance = Math.hypot(x - p.x_m, y - p.y_m);
      if (distance < nearest) { index = i; nearest = distance; }
    });
    const point = points()[index];
    drag = {id: e.pointerId, pointerType: e.pointerType || "mouse", index, view,
            clientX: e.clientX, clientY: e.clientY,
            dx: point ? point.x_m - x : 0, dy: point ? point.y_m - y : 0,
            panX, panY, original: point && [point.x_m, point.y_m], moved: false};
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", e => {
    if (view) {
      const {cx, cy} = canvasCoords(e);
      pointer = {cx, cy};
    }
    if (drag && e.pointerId === drag.id) dragPoint(e);
    else if (plan && view) drawMap();
  });
  canvas.addEventListener("pointerleave", () => {
    if (pointer) { pointer = null; drawMap(); }
  });
  canvas.addEventListener("pointerup", e => {
    if (!drag || e.pointerId !== drag.id) return;
    const {cx, cy} = canvasCoords(e);
    pointer = (e.pointerType || drag.pointerType) === "touch" ? null : {cx, cy};
    dragPoint(e);
    const end = drag;
    drag = null;
    if (end.index >= 0 && end.moved) commit();
    else if (end.index < 0 && !end.moved) {
      const {x, y} = pointerPosition(e, end.view);
      addPoint(round(x), round(y));
    } else {
      drawMap();
    }
  });
  function cancelDrag(e) {
    if (!drag || e.pointerId !== drag.id) return;
    if (drag.index >= 0) {
      const point = points()[drag.index];
      [point.x_m, point.y_m] = drag.original;
      drawRows();
      markRows();
    } else {
      panX = drag.panX;
      panY = drag.panY;
    }
    if ((e.pointerType || drag.pointerType) === "touch") pointer = null;
    else if (finite(e.clientX) && finite(e.clientY)) {
      const {cx, cy} = canvasCoords(e);
      pointer = {cx, cy};
    }
    drag = null;
    drawMap();
  }
  canvas.addEventListener("pointercancel", cancelDrag);
  canvas.addEventListener("lostpointercapture", cancelDrag);
  canvas.addEventListener("wheel", e => {
    if (!plan || !view || drag) return;
    e.preventDefault();
    const {cx, cy, w, h} = canvasCoords(e);
    const vw = w || canvas.clientWidth, vh = h || canvas.clientHeight;
    const wx = (cx - view.x) / view.scale;
    const wy = (view.y - cy) / view.scale;
    const factor = e.deltaY < 0 ? 1.25 : 1 / 1.25;
    zoom = clamp(zoom * factor, 0.5, maxZoom());
    const newScale = baseScale(vw, vh) * zoom;
    panX = wx - (cx - vw / 2) / newScale;
    panY = wy + (cy - vh / 2) / newScale;
    pointer = {cx, cy};
    drawMap();
  }, {passive: false});
  for (const button of root.querySelectorAll("[data-patrol-zoom]")) button.addEventListener("click", () => {
    const op = button.dataset.patrolZoom;
    if (op === "all") { zoom = 1; panX = 0; panY = 0; }
    else if (op === "near") { panX = 0; panY = 0; zoom = clamp(mapSpan() / Math.min(5, mapSpan()), 0.5, maxZoom()); }
    else if (op === "fit") fitWaypoints();
    else zoom = clamp(zoom * (op === "in" ? 1.5 : 1 / 1.5), 0.5, maxZoom());
    drawMap();
  });
  for (const input of fields) input.addEventListener("input", () => {
    setField(plan, input.dataset.plan, valueOf(input));
    commit();
  });
  headingReference.addEventListener("change", () => {
    plan.heading_reference = headingReference.value;
    showOptions();
    commit();
  });
  manual.addEventListener("change", () => {
    if (manual.checked) plan.select_timeout_s = null;
    else delete plan.select_timeout_s;
    showOptions();
    commit();
  });
  get("[data-patrol-bearing]").addEventListener("click", () => {
    const east = valueOf(get("[data-patrol-east]")), north = valueOf(get("[data-patrol-north]"));
    if (!finite(east) || !finite(north) || Math.hypot(east, north) === 0) {
      bearingError.textContent = "填写地面参考点相对起飞点的东、北偏移，参考点须与起飞点分开";
      return;
    }
    bearingError.textContent = "";
    plan.site_yaw_enu_deg = round((Math.atan2(north, east) * 180 / Math.PI + 360) % 360);
    showOptions();
    commit();
  });
  table.addEventListener("input", e => {
    const input = e.target;
    const row = input.closest("tr");
    const key = input.dataset.pointField;
    if (!row || !key) return;
    setField(points()[row.sectionRowIndex], key, key === "id" ? input.value : valueOf(input));
    commit();
  });
  table.addEventListener("click", e => {
    const button = e.target.closest("[data-point-action]");
    if (!button || button.disabled) return;
    const i = button.closest("tr").sectionRowIndex;
    const action = button.dataset.pointAction;
    const list = points();
    if (action === "delete") list.splice(i, 1);
    else {
      const j = i + (action === "up" ? -1 : 1);
      [list[i], list[j]] = [list[j], list[i]];
    }
    drawRows();
    commit();
  });
  get("[data-patrol-add]").addEventListener("click", () => addPoint(0, 0).querySelector('[data-point-field="x_m"]').focus());
  get("[data-patrol-apply]").addEventListener("click", () => {
    try { plan = decode(rawInput.value); }
    catch (e) { get("[data-patrol-note]").textContent = "计划需要当前版本和航点列表"; return; }
    visibility();
    showOptions();
    drawRows();
    commit();
  });
  toggle.addEventListener("change", () => {
    flag = String(toggle.checked);
    loadDraft();
    visibility();
    showOptions();
    drawRows();
    if (enabled() && plan && raw === undefined) commit();
    else {
      clearResult();
      drawMap();
      onChange();
    }
  });
  if (window.ResizeObserver) new ResizeObserver(drawMap).observe(canvas.parentElement);
  else window.addEventListener("resize", drawMap);
  return {
    enabled,
    readFields() {
      const out = {};
      if (flag !== undefined) out.patrol_enabled = flag;
      if (raw !== undefined) out.patrol_plan = raw;
      return out;
    },
    setFields(knobs) {
      flag = knobs.patrol_enabled;
      raw = knobs.patrol_plan;
      drag = null;
      pointer = null;
      zoom = 1;
      panX = 0;
      panY = 0;
      get("[data-patrol-east]").value = get("[data-patrol-north]").value = "";
      bearingError.textContent = "";
      loadDraft();
      visibility();
      showOptions();
      drawRows();
      clearResult();
      drawMap();
    },
    setContext(target, mode) {
      const modes = Array.isArray(schema.modes) ? schema.modes : [schema.mode];
      supported = target === schema.target && modes.includes(mode);
      visibility();
      drawMap();
    },
    renderPreview(derived, errors) {
      const route = derived?.patrol;
      radius = route?.xy_limit_m ?? derived?.xy_soft ?? radius;
      takeoff = route?.outbound[0]?.z_m ?? derived?.takeoff_height ?? takeoff;
      badRows = new Set(errors.map(e => /waypoints\[(\d+)\]/.exec(e)).filter(Boolean).map(m => Number(m[1]) - 1));
      markRows();
      const modeNames = {dock: "停靠", dash: "冲刺", shadow: "影子"};
      const nextLabel = modeNames[route?.next_mode] || route?.next_mode || "停靠";
      summary.textContent = route
        ? "去程 " + route.outbound.map(p => p.id).join(" → ") +
          "　·　终点原地降落（返航功能暂缓）\n" +
          "单程航程 " + fx(route.distance_m) + " m · 最大半径 " + fx(route.max_radius_m) +
          " m · 巡航约 " + fx(route.transit_s, 1) + " s · 观察约 " + fx(route.observation_s, 1) + " s" +
          "\n理论用时未计入稳定等待、逐次人工确认及暂停恢复。" +
          "\n搜索转速 " + fx(route.turn_rate_deg_s, 1) + " °/s · 默认档位停留 " + fx(route.dwell_s, 1) +
          " s · 确认后结束巡逻并进入 " + nextLabel + " 模式" +
          "\n起飞高度 " + takeoffHeightText(derived) + " · " + takeoffTimeoutText(derived) +
          (route.terrain_clearance_checked === false ? "\n航点高度以起飞点为基准，离地净空待评估" : "")
        : "";
      drawMap();
    },
  };
}
