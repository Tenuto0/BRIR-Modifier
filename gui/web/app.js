"use strict";

(() => {
  const $ = (id) => document.getElementById(id);
  const CUSTOM = "__custom__";
  const SLIDERS = [
    { key: "early_db", name: "초기 반사", help: "20~50 ms 반사음의 양", step: 0.1, digits: 1, unit: "dB" },
    { key: "late_db", name: "후기 잔향", help: "50 ms 이후 울림의 양", step: 0.1, digits: 1, unit: "dB" },
    { key: "low_rel_db", name: "저역 잔향", help: "중역 대비 저역 울림", step: 0.1, digits: 1, unit: "dB" },
    { key: "plateau_ms", name: "평탄 구간", help: "잔향이 유지되는 시간", step: 1, digits: 0, unit: "ms" },
    { key: "decay_t", name: "감쇠 시간", help: "클수록 천천히 사라짐", step: 0.01, digits: 2, unit: "s" },
  ];
  const STAGES = ["분석", "잔향 합성", "초기 반사", "음색 보정", "검증"];
  const VERDICTS = {
    pass: ["합격", "pass"],
    target_miss: ["일부 목표 미달", "warn"],
    unusable: ["사용하지 마세요", "err"],
  };

  // ---------------------------------------------------------------- 토큰과 API
  if (location.hash.length > 1) sessionStorage.setItem("brir-token", location.hash.slice(1));
  history.replaceState(null, "", location.pathname + location.search);
  const token = sessionStorage.getItem("brir-token") || "";
  const windowId = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;

  async function api(path, { method = "GET", body, signal } = {}) {
    const headers = { "X-BRIR-Token": token };
    if (method === "POST") headers["Content-Type"] = "application/json";
    const response = await fetch(path, {
      method, headers, signal, body: method === "POST" ? JSON.stringify(body || {}) : undefined,
    });
    const data = await response.json();
    if (!response.ok) {
      const error = new Error(data.message || `요청 실패 (${response.status})`);
      error.code = data.code;
      error.status = response.status;
      throw error;
    }
    return data;
  }

  const app = {
    boot: null,
    config: null,
    inspect: { id: null, signature: null, error: null, pending: false },
    server: { status: "idle", inspect: null },
    logIndex: 0,
    runId: null,
    resultKey: "",
    outputManual: false,
    polarityOk: false,
    preview: null,
    previewError: null,
    runError: "",
    submitting: false,
    dialogOpen: false,
  };

  const busy = () => app.server.status === "running" || app.server.status === "committing";
  const stripQuotes = (value) => value.trim().replace(/^"(.*)"$/, "$1");
  const inputPath = () => stripQuotes($("input-path").value);
  const outputPath = () => stripQuotes($("output-path").value);
  const layoutArg = () => ($("layout").value === CUSTOM ? stripQuotes($("layout-path").value) : $("layout").value);
  const signature = () => JSON.stringify([inputPath(), layoutArg(), $("early-mode").value, app.config.early_db]);

  function element(tag, props = {}, ...children) {
    const node = document.createElement(tag);
    Object.assign(node, props);
    node.append(...children);
    return node;
  }

  function showNotice(message) {
    $("notice").textContent = message;
    $("notice").hidden = !message;
  }

  // ---------------------------------------------------------------- 진단
  let inspectTimer = null;
  let inspectSeq = 0;
  let inspectChain = Promise.resolve();

  function scheduleInspect(delay = 400) {
    clearTimeout(inspectTimer);
    app.runError = "";
    if (!app.config) return;
    if (!inputPath() || !layoutArg()) {
      inspectSeq += 1;
      app.inspect = { id: null, signature: null, error: null, pending: false };
    } else {
      inspectTimer = setTimeout(sendInspect, delay);
    }
    render();
  }

  function sendInspect() {
    const seq = ++inspectSeq;
    const sig = signature();
    const body = {
      input_path: inputPath(), layout: layoutArg(), early_mode: $("early-mode").value, config: { ...app.config },
    };
    app.inspect = { id: null, signature: sig, error: null, pending: true };
    render();
    inspectChain = inspectChain.then(async () => {
      if (seq !== inspectSeq) return;
      try {
        const reply = await api("/api/inspect", { method: "POST", body });
        if (seq === inspectSeq) app.inspect = { id: reply.inspect_id, signature: sig, error: null, pending: false };
      } catch (error) {
        if (seq === inspectSeq) app.inspect = { id: null, signature: sig, error: error.message, pending: false };
      }
      render();
      pollNow();
    });
  }

  function currentInspect() {
    const server = app.server.inspect;
    if (!app.config || !server || !app.inspect.id || server.id !== app.inspect.id) return null;
    return signature() === app.inspect.signature ? server : null;
  }

  function summaryRows(list, rows) {
    list.replaceChildren(...rows.flatMap(([term, text]) => [
      element("dt", { textContent: term }), element("dd", { textContent: text }),
    ]));
  }

  function renderAlternatives(names) {
    const box = $("swap-alternatives");
    box.hidden = !names.length;
    // 상태 조회 때마다 버튼을 다시 만들면 초점과 클릭이 사라지므로 목록이 바뀔 때만 만든다
    const key = names.join(",");
    if (box.dataset.key === key) return;
    box.dataset.key = key;
    box.replaceChildren(...(names.length ? [
      element("span", { textContent: "트랙 수로만 추정한 배치입니다. 다른 배치일 수 있습니다." }),
      ...names.map((name) => {
        const button = element("button", { type: "button", textContent: `${name}(으)로 전환` });
        button.addEventListener("click", () => {
          $("layout").value = name;
          layoutChanged();
        });
        return button;
      }),
    ] : []));
  }

  function renderInspect() {
    const current = currentInspect();
    const done = current && current.status === "done";
    let status = "";
    if (inputPath()) {
      if (app.inspect.error) status = `진단 실패: ${app.inspect.error}`;
      else if (current && current.status === "failed") status = `진단 실패: ${current.error}`;
      else if (done) status = "진단 완료";
      else if (app.inspect.pending || app.inspect.id) status = "진단 중…";
    }
    $("inspect-status").textContent = status;

    const candidates = current && current.status === "failed" ? current.layout_candidates : [];
    $("layout-hint").hidden = !candidates.length;
    $("layout-hint").textContent = candidates.length
      ? `이 트랙 수에 맞는 레이아웃을 직접 선택하세요: ${candidates.join(", ")}` : "";
    for (const option of $("layout").options) {
      const info = app.boot && app.boot.layouts.find((item) => item.name === option.value);
      if (!info) continue;
      const mark = candidates.includes(info.name) ? "● 후보: " : "";
      const text = `${mark}${info.name} (${info.n_channels}ch)`;
      if (option.textContent !== text) option.textContent = text;
    }

    $("inspect-summary").hidden = !done;
    const violations = done ? current.result.track_swap_violations : [];
    $("swap-banner").hidden = !violations.length;
    $("swap-list").replaceChildren(...violations.map((v) =>
      element("li", { textContent: `${v.channel} (${v.reasons.join(", ")})` })));
    renderAlternatives(violations.length ? current.result.alternative_layouts || [] : []);
    const notes = (done && current.result.notes) || [];
    $("inspect-notes").hidden = !notes.length;
    $("inspect-notes").replaceChildren(...notes.map((note) => element("p", { textContent: note })));
    if (!done) return;

    const result = current.result;
    const byMode = {};
    for (const [channel, mode] of Object.entries(result.early.modes)) (byMode[mode] ||= []).push(channel);
    const early = ["shift", "ceil", "synthetic"].filter((mode) => byMode[mode])
      .map((mode) => `${mode} ${byMode[mode].length}개 (${byMode[mode].join(", ")})`).join(" · ");
    summaryRows($("inspect-summary"), [
      ["샘플레이트", `${result.sample_rate} Hz`],
      ["길이", `${result.duration_s.toFixed(3)} s`],
      ["레이아웃", `${result.layout.name} (${result.layout.n_channels}ch)`],
      ["활성 채널", `${result.active.length}개: ${result.active.join(", ")}`],
      ["LFE 모드", result.lfe.lfe_mode],
      ["초기 반사", early],
    ]);
  }

  // ---------------------------------------------------------------- 실행과 진행
  function blockReason() {
    if (!app.config) return "초기화 중입니다.";
    if (!inputPath()) return "입력을 선택하세요.";
    if (!layoutArg()) return "레이아웃 JSON 파일을 선택하세요.";
    if (app.previewError) return "소리 조절 설정에 오류가 있습니다.";
    if (app.inspect.error) return "진단 요청에 실패했습니다.";
    const current = currentInspect();
    if (!current) return app.inspect.pending || app.inspect.id ? "입력을 진단하는 중입니다." : "입력 진단이 필요합니다.";
    if (current.status === "running") return "입력을 진단하는 중입니다.";
    if (current.status === "failed") return "진단에 실패했습니다. 입력 카드를 확인하세요.";
    if (current.result.track_swap_violations.length && !app.polarityOk) return "트랙 배치를 확인하고 체크하세요.";
    if (!outputPath()) return "출력 경로를 입력하세요.";
    return "";
  }

  function renderRun() {
    const running = busy();
    const reason = blockReason();
    $("run").hidden = running;
    $("run").disabled = Boolean(reason) || app.submitting;
    $("cancel").hidden = !running;
    $("cancel").disabled = app.server.status !== "running";
    $("run-reason").textContent = running
      ? (app.server.status === "committing" ? "결과를 저장하는 중입니다." : "")
      : app.runError || reason;

    const { status, stage, elapsed_s: elapsed } = app.server;
    $("progress").hidden = status === "idle";
    const active = STAGES.indexOf(stage);
    [...$("stages").children].forEach((item, index) => {
      const isDone = status === "done" || index < active;
      item.className = isDone ? "done" : index === active ? "active" : "";
      if (running && index === active) item.setAttribute("aria-current", "step");
      else item.removeAttribute("aria-current");
    });
    $("elapsed").textContent = elapsed == null ? "" : `경과 ${Math.floor(elapsed)}초`;
  }

  function renderResult() {
    const server = app.server;
    const key = `${server.run_id}:${server.status}`;
    if (key === app.resultKey) return;
    app.resultKey = key;

    const finished = ["done", "failed", "cancelled"].includes(server.status);
    $("result-empty").hidden = finished;
    $("result-empty").textContent = busy() ? "변환 중입니다." : "아직 결과가 없습니다.";
    $("result-badge").hidden = !finished;
    $("result-error").hidden = server.status !== "failed";
    $("result-body").hidden = server.status !== "done";
    if (!finished) return;

    const [label, tone] = server.status === "done" ? VERDICTS[server.result.verdict]
      : server.status === "failed" ? ["실행 실패", "err"] : ["취소됨", ""];
    $("result-badge").textContent = label;
    $("result-badge").className = `badge ${tone}`;
    $("result-error").textContent = server.error || "";
    if (server.status !== "done") return;

    const result = server.result;
    const gain = result.gain_db;
    $("gain").textContent = gain == null ? "계산 불가" : `${gain >= 0 ? "+" : ""}${gain.toFixed(2)} dB`;
    $("copy-gain").hidden = gain == null;
    $("copy-gain").textContent = "복사";
    $("result-path").textContent = [server.output_path, server.report_path, server.sidecar_path]
      .filter(Boolean).join("\n");
    const names = (list) => (list.length ? list.join(", ") : "모두 통과");
    summaryRows($("result-checks"), [
      ["invariant", names(result.failed.invariant)],
      ["target", names(result.failed.target)],
      ["advisory", names(result.failed.advisory)],
      ...(result.notes.length ? [["참고", result.notes.join(" / ")]] : []),
    ]);
    $("result-synthetic").hidden = !result.synthetic_channels.length;
    $("result-synthetic").textContent = `synthetic 폴백 채널: ${result.synthetic_channels.join(", ")}`;
  }

  function render() {
    if (!app.config) return;
    renderInspect();
    renderRun();
    renderResult();
    for (const button of document.querySelectorAll(".dialog-button")) {
      button.disabled = app.dialogOpen;
    }
  }

  function applyState(state) {
    if (state.run_id !== app.runId) {
      app.runId = state.run_id;
      $("log").replaceChildren();
    }
    if (state.logs.length) {
      const log = $("log");
      const follow = log.scrollTop + log.clientHeight >= log.scrollHeight - 8;
      log.append(...state.logs.map((line) => document.createTextNode(`${line}\n`)));
      while (log.childNodes.length > 5000) log.firstChild.remove();
      if (follow) log.scrollTop = log.scrollHeight;
    }
    app.logIndex = state.last_log_index;
    app.server = state;
    const current = currentInspect();
    if (current && current.default_output && !app.outputManual && !busy()) {
      $("output-path").value = current.default_output;
    }
    render();
  }

  let pollTimer = null;
  let polling = false;
  let disconnected = false;

  async function poll() {
    clearTimeout(pollTimer);
    polling = true;
    try {
      applyState(await api(`/api/state?since=${app.logIndex}`));
      if (disconnected) showNotice("");
      disconnected = false;
    } catch (error) {
      disconnected = true;
      showNotice(error.status ? error.message : "서버에 연결할 수 없습니다. 프로그램이 종료되었을 수 있습니다.");
    } finally {
      polling = false;
      const inspecting = app.server.inspect && app.server.inspect.status === "running";
      pollTimer = setTimeout(poll, busy() || inspecting ? 500 : 1500);
    }
  }

  function pollNow() {
    if (!polling) poll();
  }

  async function run() {
    if (blockReason() || app.submitting) return;
    app.submitting = true;
    app.runError = "";
    render();
    try {
      await api("/api/run", {
        method: "POST",
        body: {
          input_path: inputPath(), output_path: outputPath(), layout: layoutArg(),
          early_mode: $("early-mode").value, head: $("head").value, config: app.config,
          inspect_id: app.inspect.id, ignore_polarity_check: app.polarityOk,
        },
      });
    } catch (error) {
      if (error.code === "stale_inspect") scheduleInspect(0);
      app.runError = error.message;
    } finally {
      app.submitting = false;
      render();
      pollNow();
    }
  }

  async function post(path) {
    try {
      await api(path, { method: "POST" });
    } catch (error) {
      app.runError = error.message;
      render();
    }
    pollNow();
  }

  // ---------------------------------------------------------------- 설정 컨트롤
  const controls = {};

  function setConfig(key, value) {
    app.config[key] = value;
    syncControls();
    if (key !== "workers" && key !== "seed_pool") schedulePreview();
    checkInspectStale();
    render();
  }

  function checkInspectStale() {
    if (inputPath() && signature() !== app.inspect.signature) scheduleInspect(500);
    else clearTimeout(inspectTimer);
  }

  function buildSliders() {
    for (const item of SLIDERS) {
      const [low, high] = app.boot.ranges[item.key];
      const id = `value-${item.key}`;
      const range = element("input", { type: "range", min: low, max: high, step: item.step });
      range.setAttribute("aria-label", `${item.name} (${item.unit})`);
      const number = element("input", { type: "number", id, min: low, max: high, step: item.step });
      const restore = element("button", { type: "button", className: "text", textContent: "복원", hidden: true });
      restore.setAttribute("aria-label", `${item.name} 복원`);
      range.addEventListener("input", () => setConfig(item.key, Number(Number(range.value).toFixed(item.digits))));
      number.addEventListener("change", () => {
        const raw = Number(number.value);
        if (number.value === "" || !Number.isFinite(raw)) return syncControls();
        setConfig(item.key, Number(Math.min(high, Math.max(low, raw)).toFixed(item.digits)));
      });
      restore.addEventListener("click", () => {
        setConfig(item.key, app.boot.defaults[item.key]);
        number.focus();
      });
      $("sliders").append(element("div", { className: "slider" },
        element("div", { className: "slider-head" },
          element("div", {}, element("label", { htmlFor: id, textContent: item.name }),
            element("p", { className: "caption", textContent: item.help })),
          element("div", { className: "slider-value" }, restore, number, element("span", { textContent: item.unit }))),
        range));
      controls[item.key] = { range, number, restore };
    }
  }

  function syncControls() {
    const { defaults, preset_seed_pool: presets } = app.boot;
    for (const [key, { range, number, restore }] of Object.entries(controls)) {
      range.value = app.config[key];
      number.value = app.config[key];
      restore.hidden = app.config[key] === defaults[key];
    }
    $("reset-all").disabled = Object.keys(defaults).every((key) => app.config[key] === defaults[key]);
    $("profile").value = SLIDERS.every(({ key }) => app.config[key] === defaults[key]) ? "default" : "custom";
    const preset = Object.keys(presets).find((name) => presets[name] === app.config.seed_pool);
    $("seed-preset").value = preset || "custom";
    $("workers").value = app.config.workers;
    const hidden = ["base_seed", "early_ap_seed_pool", "early_control_count", "seed_pool"]
      .filter((key) => app.config[key] !== defaults[key] && !(key === "seed_pool" && preset));
    $("hidden-info").hidden = !hidden.length;
    $("hidden-info").textContent = hidden.length
      ? `불러온 설정의 숨은 값(읽기 전용): ${hidden.map((key) => `${key}=${app.config[key]}`).join(", ")}` : "";
  }

  function replaceConfig(config) {
    app.config = { ...config };
    syncControls();
    schedulePreview();
    checkInspectStale();
    render();
  }

  async function loadConfig(file) {
    try {
      const data = JSON.parse(await file.text());
      if (!data || typeof data !== "object" || Array.isArray(data)) throw new Error("설정 JSON은 객체여야 합니다");
      const reply = await api("/api/preview", { method: "POST", body: { config: data } });
      showNotice("");
      const config = reply.normalized_config;
      if (!Object.hasOwn(data, "workers")) config.workers = app.boot.recommended_workers;
      replaceConfig(config);
    } catch (error) {
      showNotice(`설정을 불러오지 못했습니다: ${error.message}`);
    }
  }

  function saveConfig() {
    const url = URL.createObjectURL(new Blob([JSON.stringify(app.config, null, 2)], { type: "application/json" }));
    const link = element("a", { href: url, download: "shape_config.json" });
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  // ---------------------------------------------------------------- 그래프
  let previewTimer = null;
  let previewAbort = null;
  let previewSeq = 0;

  function schedulePreview() {
    clearTimeout(previewTimer);
    previewTimer = setTimeout(requestPreview, 80);
  }

  async function requestPreview() {
    const seq = ++previewSeq;
    if (previewAbort) previewAbort.abort();
    previewAbort = new AbortController();
    try {
      const reply = await api("/api/preview", {
        method: "POST", body: { config: app.config }, signal: previewAbort.signal,
      });
      if (seq !== previewSeq) return;
      app.preview = reply;
      app.previewError = null;
      drawGraph();
    } catch (error) {
      if (seq !== previewSeq || error.name === "AbortError") return;
      app.previewError = error.message;
    }
    $("preview-error").hidden = !app.previewError;
    $("preview-error").textContent = app.previewError || "";
    render();
  }

  function svgNode(tag, attributes, text) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function drawGraph() {
    const svg = $("graph");
    const width = svg.clientWidth || 390;
    const height = 240;
    const box = { left: 36, right: width - 16, top: 8, bottom: height - 24 };
    const x = (t) => box.left + (t / 1000) * (box.right - box.left);
    const y = (v) => box.top + (-v / 80) * (box.bottom - box.top);
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);

    const clip = svgNode("clipPath", { id: "plot" });
    clip.append(svgNode("rect", {
      x: box.left, y: box.top, width: box.right - box.left, height: box.bottom - box.top,
    }));
    const nodes = [clip, svgNode("rect", {
      class: "shade", x: x(0), y: box.top, width: x(20) - x(0), height: box.bottom - box.top,
    })];
    for (let v = 0; v >= -80; v -= 20) {
      nodes.push(svgNode("line", { class: "grid", x1: box.left, x2: box.right, y1: y(v), y2: y(v) }));
      nodes.push(svgNode("text", { x: box.left - 6, y: y(v) + 4, "text-anchor": "end" }, String(v)));
    }
    for (let t = 0; t <= 1000; t += 200) {
      const anchor = t === 1000 ? "end" : "middle";
      nodes.push(svgNode("text", { x: x(t), y: height - 6, "text-anchor": anchor }, t === 1000 ? "1000 ms" : String(t)));
    }
    nodes.push(svgNode("text", { x: x(20) + 4, y: box.bottom - 6 }, "20 ms 고정"));
    if (app.preview) {
      const { t_ms: t, current_db: current, default_db: base, low_t_ms: lowT, low_db: low } = app.preview;
      const path = (times, values) => times.map((time, i) =>
        `${i ? "L" : "M"}${x(time).toFixed(1)},${y(Math.max(values[i], -100)).toFixed(1)}`).join("");
      for (const [name, times, values] of [["default", t, base], ["current", t, current], ["low", lowT, low]]) {
        nodes.push(svgNode("path", { class: `curve ${name}`, d: path(times, values), "clip-path": "url(#plot)" }));
      }
    }
    svg.replaceChildren(...nodes);
  }

  // ---------------------------------------------------------------- 파일 선택
  const dirName = (path) => path.replace(/[\\/][^\\/]*$/, "");
  const baseName = (path) => path.replace(/^.*[\\/]/, "");

  async function browse(mode, current, apply) {
    if (app.dialogOpen) return;
    app.dialogOpen = true;
    render();
    try {
      const reply = await api("/api/dialog", {
        method: "POST",
        body: { mode, initial_dir: current ? dirName(current) : "", initial_file: current ? baseName(current) : "" },
      });
      if (reply.path) apply(reply.path);
    } catch (error) {
      showNotice(error.message);
    } finally {
      app.dialogOpen = false;
      render();
    }
  }

  // ---------------------------------------------------------------- 이벤트
  function inputChanged() {
    app.polarityOk = false;
    $("swap-ok").checked = false;
    app.outputManual = false;
    $("output-path").value = "";
    scheduleInspect();
  }

  function layoutChanged() {
    app.polarityOk = false;
    $("swap-ok").checked = false;
    $("layout-custom").hidden = $("layout").value !== CUSTOM;
    scheduleInspect();
  }

  function onEnter(id, handler) {
    $(id).addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.isComposing) handler();
    });
  }

  function setTheme(choice) {
    if (choice === "system") delete document.documentElement.dataset.theme;
    else document.documentElement.dataset.theme = choice;
    localStorage.setItem("brir-theme", choice);
    for (const button of document.querySelectorAll("[data-theme-choice]")) {
      button.setAttribute("aria-pressed", String(button.dataset.themeChoice === choice));
    }
  }

  function bindEvents() {
    $("input-path").addEventListener("input", inputChanged);
    onEnter("input-path", () => scheduleInspect(0));
    $("pick-file").addEventListener("click", () => browse("input_file", inputPath(), (path) => {
      $("input-path").value = path;
      inputChanged();
    }));
    $("pick-dir").addEventListener("click", () => browse("input_dir", inputPath(), (path) => {
      $("input-path").value = path;
      inputChanged();
    }));
    $("reinspect").addEventListener("click", () => scheduleInspect(0));
    $("layout").addEventListener("change", layoutChanged);
    $("layout-path").addEventListener("input", layoutChanged);
    $("pick-layout").addEventListener("click", () => browse("layout_json", $("layout-path").value, (path) => {
      $("layout-path").value = path;
      layoutChanged();
    }));
    $("swap-ok").addEventListener("change", () => {
      app.polarityOk = $("swap-ok").checked;
      render();
    });

    $("output-path").addEventListener("input", () => {
      app.outputManual = Boolean(outputPath());
      app.runError = "";
      render();
    });
    $("pick-output").addEventListener("click", () => browse("output_wav", outputPath(), (path) => {
      $("output-path").value = path;
      app.outputManual = true;
      app.runError = "";
    }));
    $("run").addEventListener("click", run);
    $("cancel").addEventListener("click", () => post("/api/cancel"));
    $("reveal").addEventListener("click", () => post("/api/reveal"));
    $("copy-gain").addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(app.server.result.gain_db.toFixed(2));
        $("copy-gain").textContent = "복사됨";
      } catch {
        $("copy-gain").textContent = "복사 실패";
      }
    });

    $("reset-all").addEventListener("click", () => replaceConfig(app.boot.defaults));
    $("profile").addEventListener("change", () => {
      if ($("profile").value !== "default") return;
      const restored = Object.fromEntries(SLIDERS.map(({ key }) => [key, app.boot.defaults[key]]));
      replaceConfig({ ...app.config, ...restored });
    });
    $("seed-preset").addEventListener("change", () =>
      setConfig("seed_pool", app.boot.preset_seed_pool[$("seed-preset").value]));
    $("workers").addEventListener("change", () => {
      const raw = Math.round(Number($("workers").value));
      if (!Number.isFinite(raw) || raw < 1) return syncControls();
      setConfig("workers", Math.min(raw, app.boot.cpu_count));
    });
    $("early-mode").addEventListener("change", () => {
      checkInspectStale();
      render();
    });
    $("config-load").addEventListener("click", () => $("config-file").click());
    $("config-file").addEventListener("change", () => {
      const file = $("config-file").files[0];
      if (file) loadConfig(file);
      $("config-file").value = "";
    });
    $("config-save").addEventListener("click", saveConfig);
  }

  // ---------------------------------------------------------------- 창 수명
  function hello() {
    api("/api/hello", { method: "POST", body: { window_id: windowId } }).catch(() => {});
  }

  window.addEventListener("pagehide", () => {
    fetch("/api/bye", {
      method: "POST", keepalive: true,
      headers: { "Content-Type": "application/json", "X-BRIR-Token": token },
      body: JSON.stringify({ window_id: windowId }),
    }).catch(() => {});
  });
  window.addEventListener("pageshow", (event) => {
    if (event.persisted) hello();
  });
  window.addEventListener("beforeunload", (event) => {
    if (!busy()) return;
    event.preventDefault();
    event.returnValue = "";
  });

  // ---------------------------------------------------------------- 시작
  async function start() {
    setTheme(localStorage.getItem("brir-theme") || "system");
    for (const button of document.querySelectorAll("[data-theme-choice]")) {
      button.addEventListener("click", () => setTheme(button.dataset.themeChoice));
    }
    try {
      app.boot = await api("/api/bootstrap");
    } catch (error) {
      showNotice(`시작하지 못했습니다: ${error.message}`);
      return;
    }
    hello();
    if (app.boot.version) {
      $("app-version").textContent = `v${app.boot.version}`;
      $("app-version").hidden = false;
      document.title = `BRIR Modifier v${app.boot.version}`;
    }
    // workers는 소리 설정이 아니다. GUI의 기본값(초기값, 전체 기본값)만 권장 프로세스 수로 둔다
    app.boot.defaults = { ...app.boot.defaults, workers: app.boot.recommended_workers };
    app.config = { ...app.boot.defaults };
    for (const item of app.boot.layouts) {
      $("layout").append(element("option", { value: item.name, textContent: `${item.name} (${item.n_channels}ch)` }));
    }
    $("layout").append(element("option", { value: CUSTOM, textContent: "커스텀 JSON 파일" }));
    if (!app.boot.dialog_available) {
      for (const button of document.querySelectorAll(".dialog-button")) button.hidden = true;
    }
    $("workers").max = app.boot.cpu_count;
    buildSliders();
    bindEvents();
    syncControls();
    drawGraph();
    new ResizeObserver(drawGraph).observe($("graph"));
    schedulePreview();
    render();
    poll();
  }

  start();
})();
