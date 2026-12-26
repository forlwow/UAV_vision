"use strict";
// 独立离线档案。表单不写入起飞配置，也不向选点和任务接口发送请求。
(() => {
  const dialog = $("#win-settings"), form = $("#win-form"), status = $("#win-status");
  const save = $("#win-save"), file = $("#win-file"), message = $("#win-message");
  const draftKey = "fm_window_draft_v1";
  let fields, approved, timer, revision = 0;

  function showStatus(kind, text) {
    status.className = "verdict " + kind;
    status.textContent = text;
  }
  function field(f) {
    const range = f.min == null ? "" : `<em class="window-range">${f.min}–${f.max}</em>`;
    const unit = f.unit ? ` <em>${esc(f.unit)}</em>` : "";
    const id = `win-${f.key}`;
    const attrs = `id="${id}" aria-describedby="${id}-help"`;
    let control;
    if (f.choices) {
      control = `<select ${attrs}>` + Object.entries(f.choices).map(([v, label]) =>
        `<option value="${esc(v)}">${esc(label)}</option>`).join("") + '</select>';
    } else if (f.type === "str") {
      control = `<input ${attrs} type="text" maxlength="4096" spellcheck="false" placeholder="沿用插件设置">`;
    } else {
      control = `<input ${attrs} type="number" step="${f.type === "int" ? 1 : "any"}" min="${f.min}" max="${f.max}" required>`;
    }
    return `<label class="window-item" title="${esc(f.key)}">
      <span>${esc(f.label)}${unit}${range}</span>${control}
      <small id="${id}-help">${esc(f.help)}</small></label>`;
  }
  function build() {
    const groups = new Map();
    for (const f of fields) {
      if (!groups.has(f.group)) groups.set(f.group, []);
      groups.get(f.group).push(f);
    }
    form.innerHTML = [...groups].map(([title, items], i) => {
      const body = `<div class="window-grid">${items.map(field).join("")}</div>`;
      return i === 0 ? body : `<details><summary>${esc(title)}<span>${items.length} 项</span></summary>${body}</details>`;
    }).join("");
    $("#win-load").disabled = $("#win-reset").disabled = false;
  }
  function fill(data) {
    for (const f of fields) $("#win-" + f.key).value = data[f.key] ?? f.default;
  }
  function read() {
    return Object.fromEntries(fields.map(f => {
      const el = $("#win-" + f.key);
      const value = el.type === "number" ? el.valueAsNumber : el.value;
      el.closest("label").classList.toggle("changed", value !== f.default);
      return [f.key, value];
    }));
  }
  function invalidate() {
    clearTimeout(timer);
    save.disabled = true;
    approved = null;
    for (const el of form.querySelectorAll("[aria-invalid]")) el.removeAttribute("aria-invalid");
    if (fields) $("#win-min_fit_span_s-help").textContent = fields.find(f => f.key === "min_fit_span_s").help;
    $("#win-changes").hidden = true;
    showStatus("busy", "检查中…");
    return ++revision;
  }
  function preview(data) {
    return getJSON("/api/window/preview", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify(data)});
  }
  function present(data) {
    approved = data;
    save.disabled = false;
    store(draftKey, JSON.stringify(data));
    const phase = data.mode === "observe" ? "仅观测，不推进" :
      `终端确认后从 ${data.handoff_min_m}–${data.handoff_max_m} m 抵近至 ${data.target_m} m`;
    showStatus("ok", "参数通过 · " + phase);
    const spacing = Number((1000 * data.min_fit_span_s / (data.min_hits - 1)).toFixed(2));
    $("#win-min_fit_span_s-help").textContent += ` 当前选帧间隔约 ${spacing} ms，以实际观测为准。`;
    const changed = fields.filter(f => data[f.key] !== f.default);
    const panel = $("#win-changes");
    panel.hidden = !changed.length;
    panel.querySelector("summary").textContent = `与默认值不同的 ${changed.length} 项`;
    panel.querySelector("div").textContent = changed.map(f => {
      const fmt = v => f.choices ? f.choices[v] : (v === "" ? "留空" : v);
      return `${f.label}  ${fmt(f.default)} → ${fmt(data[f.key])} ${f.unit}`;
    }).join("\n");
  }
  function check(delay = 0) {
    const token = invalidate(), data = read();
    timer = setTimeout(async () => {
      try {
        const res = await preview(data);
        if (token !== revision) return;
        if (res.ok) present(res.settings);
        else {
          showStatus("bad", res.error || "档案校验失败");
          for (const f of fields) {
            if (res.error?.includes(f.key)) $("#win-" + f.key).setAttribute("aria-invalid", "true");
          }
        }
      } catch {
        if (token === revision) showStatus("bad", "无法预检，请检查监控服务后重新打开。");
      }
    }, delay);
  }
  async function open() {
    if (dialog.open) return;
    dialog.showModal();
    const token = invalidate();
    $("#win-log").disabled = true;
    try {
      const spec = await getJSON("/api/window/schema");
      if (token !== revision || !dialog.open) return;
      $("#win-log").disabled = !spec.log;
      $("#win-log-hint").hidden = spec.log;
      if (!fields) {
        fields = spec.fields;
        build();
        let draft;
        try { draft = JSON.parse(store(draftKey)); } catch { /* 旧草稿损坏 */ }
        fill(draft || {});
      }
      check();
    } catch {
      if (token === revision) showStatus("bad", "无法载入参数，请检查监控服务后重新打开。");
    }
  }
  document.addEventListener("click", e => {
    if (e.target.closest("[data-window-settings]")) open();
  });
  dialog.addEventListener("keydown", e => e.stopPropagation());
  $("#win-close").onclick = () => dialog.close();
  $("#win-reset").onclick = () => { fill({}); message.textContent = ""; check(); };
  form.addEventListener("input", () => { message.textContent = ""; check(180); });
  $("#win-load").onclick = () => file.click();
  file.onchange = async () => {
    const selected = file.files[0];
    if (!selected) return;
    file.value = "";
    const token = invalidate();
    try {
      if (selected.size > 65536) throw new Error("档案不得超过 64 KiB");
      const res = await preview(JSON.parse(await selected.text()));
      if (token !== revision) return;
      if (!res.ok) throw new Error(res.error || "档案校验失败");
      fill(res.settings);
      read();
      present(res.settings);
      message.textContent = "已载入 " + selected.name;
    } catch (error) {
      if (token !== revision) return;
      message.textContent = "载入失败，已保留原表单。" + error.message;
      check();
    }
  };
  function download(url, name) {
    const link = document.createElement("a");
    link.href = url;
    link.download = name;
    link.click();
  }
  save.onclick = () => {
    if (!approved) return;
    const url = URL.createObjectURL(new Blob([JSON.stringify(approved, null, 2) + "\n"], {type: "application/json"}));
    download(url, "window.json");
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  $("#win-log").onclick = () => download("/api/window/log.zip", "window-log.zip");
})();
