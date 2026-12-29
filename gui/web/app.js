"use strict";

(() => {
  const $ = (id) => document.getElementById(id);
  const CUSTOM = "__custom__";
  // good: 추천 범위. 슬라이더 홈에 밝게 표시한다
  const SLIDERS = [
    { key: "early_db", group: "level", name: "초기 반사", help: (c) => `${c.itdg_ms}~${c.early_end_ms} ms 반사음의 양`, good: [-7, -3], step: 0.1, digits: 1, unit: "dB" },
    { key: "late_db", group: "level", name: "후기 잔향", help: (c) => `${c.early_end_ms} ms 이후 울림의 양`, good: [-10, -4], step: 0.1, digits: 1, unit: "dB" },
    { key: "low_rel_db", group: "level", name: "저역 잔향", help: "중역 대비 저역 울림", step: 0.1, digits: 1, unit: "dB" },
    { key: "plateau_ms", group: "time", name: "평탄 구간", help: "잔향이 유지되는 시간", good: [100, 250], step: 1, digits: 0, unit: "ms" },
    { key: "decay_t", group: "time", name: "감쇠 시간", help: "클수록 천천히 사라짐", good: [0.5, 1], step: 0.01, digits: 2, unit: "s" },
    { key: "freq_decay", group: "time", name: "고역 감쇠", help: "공기 흡수 기반 고역 자연 감쇠 (0=평탄, 1=자동)", step: 0.05, digits: 2, unit: "" },
    { key: "itdg_ms", group: "window", name: "초기 지연", help: "직접음과 첫 반사 사이의 간격(ITDG)", step: 0.5, digits: 1, unit: "ms" },
    { key: "early_end_ms", group: "window", name: "초기 끝", help: "초기 반사 구간의 끝", step: 0.5, digits: 1, unit: "ms" },
    { key: "buildup_end_ms", group: "window", name: "빌드업", help: "반사가 서서히 커지는 구간의 끝(끄면 없음)", step: 0.5, digits: 1, unit: "ms", toggle: true },
    { key: "air_max_db", group: "air", name: "공기 흡수", help: "초기 반사의 16 kHz 최대 감쇠", step: 0.1, digits: 1, unit: "dB" },
    { key: "early_peak_rel_db", group: "air", name: "정점 한계", help: "초기 반사 정점 한계(초기 반사 대비)", step: 0.1, digits: 1, unit: "dB" },
    { key: "side_comp", group: "air", name: "측면 거리 보정", help: "측면/후방 채널의 가까운 귀 반사를 늘려 거리감 보정 (0=끔)", step: 0.05, digits: 2, unit: "" },
    { key: "front_comp", group: "air", name: "전면 거리 보정", help: "전면 좌우 채널의 가까운 귀 반사를 늘려 거리감 보정 (0=끔)", step: 0.05, digits: 2, unit: "" },
  ];
  // 공간 패널: 입력 id와 값 이름
  const ROOM_FIELDS = [
    ["room-width", "width_m", 1], ["room-depth", "depth_m", 1], ["room-height", "height_m", 1],
    ["room-distance", "distance_m", 1], ["room-reverb", "reverb_s", 2],
  ];
  const DIMENSIONS = ["width_m", "depth_m", "height_m"];
  const THEME_COLORS = { dark: "#131416", light: "#f6f7f8" };
  const STAGES = ["분석", "잔향 합성", "초기 반사", "음색 보정", "검증"];
  const VERDICTS = {
    pass: ["합격", "pass"],
    target_miss: ["일부 목표 미달", "warn"],
    unusable: ["필수 검사 실패: 사용하지 마세요", "err"],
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
    page: "input",
    span: 1000,
    speakersKey: "",
    updateFound: null,
    updateChecking: false,
    updateLatest: false,
    updateError: "",
    room: null,          // 공간 패널의 입력값
    roomLinked: true,    // 거짓이면 직접 조정됨
    designPending: false,
  };

  const busy = () => app.server.status === "running" || app.server.status === "committing";
  const stripQuotes = (value) => value.trim().replace(/^"(.*)"$/, "$1");
  const inputPath = () => stripQuotes($("input-path").value);
  const outputPath = () => stripQuotes($("output-path").value);
  const layoutArg = () => ($("layout").value === CUSTOM ? stripQuotes($("layout-path").value) : $("layout").value);
  const signature = () => JSON.stringify([inputPath(), layoutArg(), $("early-mode").value, app.config.early_db,
    app.config.itdg_ms, app.config.early_end_ms, app.config.buildup_end_ms]);
  // 음향 설정 필드. 부트스트랩 뒤에 채운다
  let SHAPE_KEYS = [];
  let ROOM_KEYS = [];
  const soundKeys = () => [...SHAPE_KEYS, ...ROOM_KEYS];
  const isDefaultSound = () => soundKeys().every((key) => app.config[key] === app.boot.defaults[key]);
  const clamp = (value, [low, high]) => Math.min(high, Math.max(low, value));

  function element(tag, props = {}, ...children) {
    const node = document.createElement(tag);
    Object.assign(node, props);
    node.append(...children);
    return node;
  }

  function showNotice(message) {
    $("notice-text").textContent = message;
    $("notice").hidden = !message;
  }

  const dirName = (path) => path.replace(/[\\/][^\\/]*$/, "");
  const baseName = (path) => path.replace(/[\\/]+$/, "").replace(/^.*[\\/]/, "");
  const minus = (text) => text.replace("-", "\u2212");
  const signed = (value, digits, unit = "dB") => {
    const text = value.toFixed(digits);
    if (Number(text) === 0) return `${(0).toFixed(digits)} ${unit}`;
    return `${value > 0 ? "+" : ""}${minus(text)} ${unit}`;
  };

  // ---------------------------------------------------------------- 페이지와 레일
  function go(page) {
    app.page = page;
    for (const section of document.querySelectorAll("[data-page]")) section.hidden = section.dataset.page !== page;
    for (const node of document.querySelectorAll("[data-node]")) {
      const active = node.dataset.node === page;
      node.classList.toggle("is-active", active);
      if (active) node.setAttribute("aria-current", "page");
      else node.removeAttribute("aria-current");
    }
    $("main").scrollTop = 0;
    if (page === "shape") drawGraph();
    if (page === "output") $("log").scrollTop = $("log").scrollHeight;
  }

  function setNode(name, detail, tone) {
    const node = document.querySelector(`.node[data-node="${name}"]`);
    $(`rail-${name}`).textContent = detail;
    for (const item of ["on", "warn", "err"]) node.classList.toggle(`is-${item}`, item === tone);
  }

  function setEnd(id, path, empty) {
    $(id).textContent = path ? baseName(path) : empty;
    $(id).parentElement.title = path;
    $(id).parentElement.classList.toggle("is-on", Boolean(path));
  }

  function renderRail() {
    const current = currentInspect();
    const failed = app.inspect.error || (current && current.status === "failed");
    const result = current && current.status === "done" ? current.result : null;
    setEnd("rail-in", inputPath(), "파일 없음");
    setEnd("rail-out", outputPath(), "경로 없음");
    if (!inputPath()) setNode("input", "파일을 선택하세요", "");
    else if (failed) setNode("input", "진단 실패", "err");
    else if (!result) setNode("input", "진단 중", "");
    else if (result.track_swap_violations.length && !app.polarityOk) setNode("input", "트랙 배치 확인 필요", "warn");
    else setNode("input", `스피커 ${result.active.length}개`, "on");
    const onsets = result ? Object.values(result.t0_ms) : [];
    $("rail-input-ms").textContent = onsets.length ? `${Math.min(...onsets).toFixed(1)} ms` : "";

    if (app.previewError) setNode("shape", "설정 오류", "err");
    else setNode("shape", isDefaultSound() ? "기본값" : "사용자 지정", "on");
    $("rail-shape-ms").textContent = `${app.config.decay_t.toFixed(2)} s`;

    const { status, result: output } = app.server;
    if (busy()) setNode("output", "변환 중", "on");
    else if (status === "done") {
      const [label, tone] = VERDICTS[output.verdict];
      setNode("output", output.verdict === "unusable" ? "필수 검사 실패" : label, tone === "pass" ? "on" : tone);
    } else if (status === "failed") setNode("output", "실행 실패", "err");
    else setNode("output", status === "cancelled" ? "취소됨" : "아직 변환하지 않음", "");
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

  function renderAlternatives(names) {
    const box = $("swap-alternatives");
    box.hidden = !names.length;
    // 상태 조회 때마다 버튼을 다시 만들면 초점과 클릭이 사라지므로 목록이 바뀔 때만 만든다
    const key = names.join(",");
    if (box.dataset.key === key) return;
    box.dataset.key = key;
    box.replaceChildren(...(names.length ? [
      element("span", { textContent: "트랙 수로만 추정한 배치입니다. 다른 배치:" }),
      ...names.map(layoutButton),
    ] : []));
  }

  function layoutButton(name) {
    const button = element("button", { type: "button", className: "btn small", textContent: name });
    button.addEventListener("click", () => {
      $("layout").value = name;
      layoutChanged();
    });
    return button;
  }

  function renderCandidates(names) {
    const box = $("layout-hint");
    box.hidden = !names.length;
    const key = names.join(",");
    if (box.dataset.key === key) return;
    box.dataset.key = key;
    box.replaceChildren(element("span", { className: "faint", textContent: "트랙 수가 맞는 레이아웃:" }),
      ...names.map(layoutButton));
  }

  function angleText({ role, az, el }) {
    if (role === "lfe") return "서브우퍼";
    const side = az === 0 ? "0°" : Math.abs(az) === 180 ? "180°" : `${Math.abs(az)}° ${az < 0 ? "L" : "R"}`;
    return el ? `${side} · ${minus(String(el))}° ${el > 0 ? "위" : "아래"}` : side;
  }

  function renderSpeakers(id, result) {
    if (app.speakersKey === id) return;
    app.speakersKey = id;
    $("speakers").replaceChildren(...result.layout.speakers.map((speaker) => {
      const active = result.active.includes(speaker.name);
      const mode = result.early.modes[speaker.name];
      const onset = result.t0_ms[speaker.name];
      const idle = speaker.role === "lfe" ? `LFE: ${result.lfe.lfe_mode}` : "신호 없음";
      return element("tr", { className: active ? "" : "is-off" },
        element("td", { textContent: speaker.name }),
        element("td", { textContent: angleText(speaker) }),
        element("td", { textContent: `${speaker.left + 1}, ${speaker.right + 1}` }),
        element("td", { textContent: onset == null ? "" : `${onset.toFixed(2)} ms` }),
        element("td", { className: mode === "synthetic" ? "warn" : "", textContent: mode || (active ? "" : idle) }));
    }));
  }

  function renderInspect() {
    const current = currentInspect();
    const done = current && current.status === "done";
    let status = "";
    if (inputPath()) {
      if (app.inspect.error) status = `진단 실패: ${app.inspect.error}`;
      else if (current && current.status === "failed") status = `진단 실패: ${current.error}`;
      else if (done) status = "";
      else if (app.inspect.pending || app.inspect.id) status = "진단 중…";
    }
    else status = "WAV 파일이나 폴더를 선택하면 트랙 배치와 스피커별 직접음 위치를 자동으로 진단합니다.";
    $("inspect-status").textContent = status;
    $("inspect-status").classList.toggle("err", status.startsWith("진단 실패"));
    $("reinspect").disabled = !inputPath();

    const candidates = current && current.status === "failed" ? current.layout_candidates : [];
    renderCandidates(candidates);
    $("inspect-body").hidden = !done;
    const violations = done ? current.result.track_swap_violations : [];
    $("swap-banner").hidden = !violations.length;
    $("swap-list").textContent = violations.map((v) => `${v.channel} (${v.reasons.join(", ")})`).join(", ");
    renderAlternatives(violations.length ? current.result.alternative_layouts || [] : []);
    const notes = (done && current.result.notes) || [];
    $("inspect-notes").hidden = !notes.length;
    $("inspect-notes").replaceChildren(...notes.map((note) => element("p", { textContent: note })));
    if (!done) return;

    const result = current.result;
    const rate = `${Number((result.sample_rate / 1000).toFixed(1))} kHz`;
    $("inspect-summary").textContent = [
      `${result.layout.name} (${result.layout.n_channels}ch)`, `스피커 ${result.active.length}개`, rate,
      `${result.duration_s.toFixed(2)} s`,
    ].join(" · ");
    renderSpeakers(current.id, result);
  }

  // ---------------------------------------------------------------- 실행과 진행
  /** 변환할 수 없는 이유와 고칠 수 있는 페이지. 변환할 수 있으면 null */
  function blockReason() {
    if (!app.config) return ["초기화 중입니다.", null];
    if (!inputPath()) return ["입력을 선택하세요.", "input"];
    if (!layoutArg()) return ["레이아웃 JSON 파일을 선택하세요.", "input"];
    if (app.designPending) return ["공간 설정을 계산하는 중입니다.", "shape"];
    if (app.previewError) return ["잔향 설정에 오류가 있습니다.", "shape"];
    if (app.inspect.error) return ["진단 요청에 실패했습니다.", "input"];
    const current = currentInspect();
    if (!current) {
      return [app.inspect.pending || app.inspect.id ? "입력을 진단하는 중입니다." : "입력 진단이 필요합니다.", "input"];
    }
    if (current.status === "running") return ["입력을 진단하는 중입니다.", "input"];
    if (current.status === "failed") return ["진단에 실패했습니다. 입력을 확인하세요.", "input"];
    if (current.result.track_swap_violations.length && !app.polarityOk) return ["트랙 배치를 확인하고 체크하세요.", "input"];
    if (!outputPath()) return ["출력 경로를 입력하세요.", "output"];
    return null;
  }

  function runStatus(reason) {
    const { status, stage, result } = app.server;
    if (status === "committing") return ["결과를 저장하는 중입니다.", "output", ""];
    if (status === "running") return [`${stage} 중`, "output", ""];
    if (app.runError) return [app.runError, "output", "err"];
    if (reason) return [...reason, ""];
    if (status === "done") {
      const [label, tone] = VERDICTS[result.verdict];
      return [label, "output", tone === "pass" ? "" : tone];
    }
    if (status === "failed") return ["변환에 실패했습니다. 출력에서 이유를 확인하세요.", "output", "err"];
    if (status === "cancelled") return ["취소했습니다.", null, ""];
    return ["변환할 준비가 됐습니다.", null, ""];
  }

  function renderRun() {
    const running = busy();
    const reason = blockReason();
    $("run").hidden = running;
    $("run").disabled = Boolean(reason) || app.submitting;
    $("cancel").hidden = !running;
    $("cancel").disabled = app.server.status !== "running";

    const [text, page, tone] = runStatus(reason);
    const line = $("run-status");
    if (line.textContent !== text) line.textContent = text;
    line.className = `run-status ${tone}`;
    line.disabled = !page;
    line.dataset.target = page || "";

    const { status, stage, elapsed_s: elapsed } = app.server;
    const active = STAGES.indexOf(stage);
    [...$("stages").children].forEach((item, index) => {
      const isDone = status === "done" || status === "committing" || (running && index < active);
      item.className = isDone ? "done" : running && index === active ? "active" : "";
      if (running && index === active) item.setAttribute("aria-current", "step");
      else item.removeAttribute("aria-current");
    });
    const seconds = Math.floor(elapsed || 0);
    $("elapsed").textContent = elapsed == null ? ""
      : `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
  }

  function renderResult() {
    const server = app.server;
    const key = `${server.run_id}:${server.status}`;
    if (key === app.resultKey) return;
    app.resultKey = key;

    const done = server.status === "done";
    const [label, tone] = done ? VERDICTS[server.result.verdict]
      : server.status === "failed" ? ["실행 실패", "err"]
        : server.status === "cancelled" ? ["취소됨", ""]
          : [busy() ? "변환 중입니다." : "변환하면 검증 결과가 여기에 나옵니다.", ""];
    $("result-verdict").textContent = label;
    $("result-verdict").className = `verdict ${tone}`;
    $("result-error").hidden = server.status !== "failed";
    $("result-error").textContent = server.error || "";
    $("result-body").hidden = !done;
    $("reveal").hidden = !done;
    $("gain-box").hidden = !done;
    if (!done) return;

    const result = server.result;
    const gain = result.gain_db;
    $("gain").textContent = gain == null ? "계산 불가" : signed(gain, 2);
    $("copy-gain").hidden = gain == null;
    $("copy-gain").textContent = "복사";
    const checks = (list, bad) => (list.length ? [list.join(", "), bad] : ["모두 통과", ""]);
    const rows = [
      ["필수 검사", ...checks(result.failed.invariant, "err")],
      ["목표 검사", ...checks(result.failed.target, "warn")],
      ["참고 검사", ...checks(result.failed.advisory, "")],
      ...(result.synthetic_channels.length
        ? [["synthetic 폴백 채널", result.synthetic_channels.join(", "), "warn"]] : []),
      ["출력", server.output_path, ""],
      ["리포트", server.report_path, ""],
      ...(server.sidecar_path ? [["채널 목록", server.sidecar_path, ""]] : []),
    ];
    $("result-checks").replaceChildren(...rows.map(([term, text, className]) => element("div", {},
      element("dt", { textContent: term }), element("dd", { textContent: text, className }))));
    $("result-notes").hidden = !result.notes.length;
    $("result-notes").replaceChildren(...result.notes.map((note) => element("p", { textContent: note })));
    $("log").scrollTop = $("log").scrollHeight;  // 결과가 나오며 로그 높이가 줄어도 끝을 보여 준다
  }

  function render() {
    if (!app.config) return;
    renderInspect();
    renderRun();
    renderResult();
    renderRail();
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
      $("h-log").hidden = log.hidden = false;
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
      go("output");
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

  /** 다른 값에 따라 달라지는 허용 범위 */
  function bounds(key) {
    const { ranges } = app.boot;
    const { itdg_ms: start, early_end_ms: end } = app.config;
    const up = (value) => Math.ceil(value * 2) / 2;
    const down = (value) => Math.floor(value * 2) / 2;
    if (key === "early_end_ms") {
      return [up(Math.max(ranges[key][0], start + 20)), down(Math.min(ranges[key][1], start + 55))];
    }
    if (key === "buildup_end_ms") return [up(start + 10), down(end - 10)];
    if (key === "plateau_ms") return [Math.max(ranges[key][0], Math.ceil(end + 20)), ranges[key][1]];
    return ranges[key];
  }

  /** 초기 창을 바꾸면 딸린 값을 허용 범위 안으로 옮긴다 */
  function constrainWindow() {
    const { config } = app;
    for (const key of ["early_end_ms", "buildup_end_ms", "plateau_ms"]) {
      if (key === "buildup_end_ms" && config[key] === 0) continue;
      config[key] = clamp(config[key], bounds(key));
    }
  }

  function setConfig(key, value) {
    app.config[key] = value;
    const sound = key !== "workers" && key !== "seed_pool";
    if (key === "itdg_ms" || key === "early_end_ms") constrainWindow();
    if (sound) {
      app.roomLinked = false;
      showRoomNotes();
      renderRoomState();
    }
    syncControls();
    if (sound) schedulePreview();
    checkInspectStale();
    render();
  }

  function checkInspectStale() {
    if (inputPath() && signature() !== app.inspect.signature) scheduleInspect(500);
    else clearTimeout(inspectTimer);
  }

  function buildSliders() {
    for (const item of SLIDERS) {
      const id = `value-${item.key}`;
      const range = element("input", { type: "range", step: item.step });
      range.setAttribute("aria-label", item.unit ? `${item.name} (${item.unit})` : item.name);
      const slot = element("div", { className: "sl" }, element("i"), range);
      const number = element("input", { type: "number", id, step: item.step });
      const reset = () => {
        if (item.toggle && app.config[item.key] === 0) return;
        setConfig(item.key, clamp(app.boot.defaults[item.key], bounds(item.key)));
      };
      range.addEventListener("input", () => setConfig(item.key, Number(Number(range.value).toFixed(item.digits))));
      range.addEventListener("dblclick", reset);
      number.addEventListener("change", () => {
        const raw = Number(number.value);
        if (number.value === "" || !Number.isFinite(raw)) return syncControls();
        setConfig(item.key, Number(clamp(raw, bounds(item.key)).toFixed(item.digits)));
      });
      const label = element("label", { htmlFor: id, textContent: item.name });
      let toggle = null;
      if (item.toggle) {
        toggle = element("input", { type: "checkbox" });
        toggle.setAttribute("aria-label", `${item.name} 사용`);
        toggle.addEventListener("change", () => setConfig(item.key,
          toggle.checked ? clamp(app.boot.defaults[item.key], bounds(item.key)) : 0));
        label.htmlFor = "";
        label.replaceChildren(toggle, item.name);
      }
      const row = element("div", { className: "ctl" }, label, slot,
        element("span", { className: "cap" }, number, element("span", { textContent: item.unit })));
      $(`sliders-${item.group}`).append(row);
      controls[item.key] = { range, number, slot, row, item, toggle, digits: item.digits };
    }
    windowRow = element("div", { className: "ctl" }, element("span", { textContent: "초기 지연" }),
      element("span", { className: "faint window" }), element("span", { className: "fixed" }));
    $("sliders-time").append(windowRow);
    lowIldToggle = element("input", { type: "checkbox", id: "toggle-low-ild" });
    lowIldToggle.addEventListener("change", () => setConfig("low_ild", lowIldToggle.checked));
    lowIldRow = element("div", { className: "ctl" }, element("label", {}, lowIldToggle, "저역 ILD"),
      element("span", { className: "faint window" }), element("span", { className: "fixed" }));
    lowIldRow.dataset.tip = "150~400 Hz 직접음 ILD를 음원 거리의 강체 구 모델로 보정 (끄면 원본 ILD 보존)";
    $("sliders-air").append(lowIldRow);
  }

  let windowRow = null;
  let lowIldRow = null;
  let lowIldToggle = null;

  /** 저역 ILD 토글 행과 세부 설정 제목을 현재 설정에 맞춘다 */
  function syncLowIld() {
    const on = Boolean(app.config.low_ild);
    const [, status, value] = lowIldRow.children;
    lowIldToggle.checked = on;
    status.textContent = on ? "강체 구 모델 보정" : "원본 유지";
    value.textContent = on ? "켬" : "끔";
    $("advanced-summary").textContent = on ? "초기 창 · 공기 흡수 · 저역 ILD · 보정 켬" : "초기 창 · 공기 흡수 · 저역 ILD";
  }

  /** 슬라이더 설명과 초기 창 요약 행을 현재 설정에 맞춘다 */
  function syncWindowText() {
    for (const { row, item } of Object.values(controls)) {
      row.dataset.tip = (typeof item.help === "function" ? item.help(app.config) : item.help)
        + (item.good ? ` · 추천 ${minus(String(item.good[0]))} ~ ${minus(String(item.good[1]))} ${item.unit}` : "");
    }
    const { itdg_ms: start, early_end_ms: end, buildup_end_ms: build, air_start_hz: airHz, air_max_db: airDb } = app.config;
    const parts = [`반사 ${start}~${end} ms`];
    if (build > 0) parts.push(`빌드업 ~${build} ms`);
    if (airDb < 0) parts.push("공기 흡수");
    const [, summary, value] = windowRow.children;
    summary.textContent = parts.join(" · ");
    value.textContent = `${start} ms`;
    windowRow.dataset.tip = `직접음과 첫 반사음 사이의 간격(ITDG) · ${parts.join(" · ")}`
      + (airDb < 0 ? ` (${airHz / 1000} kHz부터, 최대 ${minus(String(airDb))} dB)` : "");
  }

  function syncControls() {
    const { defaults, preset_seed_pool: presets } = app.boot;
    for (const [key, { range, number, slot, item, toggle, digits }] of Object.entries(controls)) {
      const [low, high] = bounds(key);
      const ratio = (value) => clamp(high > low ? (value - low) / (high - low) : 0, [0, 1]);
      // 범위를 먼저 정해야 값이 이전 범위에 잘리지 않는다
      range.min = number.min = low;
      range.max = number.max = high;
      range.value = app.config[key];
      number.value = app.config[key].toFixed(digits);
      slot.style.setProperty("--p", ratio(app.config[key]));
      slot.style.setProperty("--d", ratio(defaults[key]));
      if (item.good) {
        slot.style.setProperty("--a", ratio(item.good[0]));
        slot.style.setProperty("--b", ratio(item.good[1]));
      }
      if (toggle) {
        toggle.checked = app.config[key] > 0;
        range.disabled = number.disabled = !toggle.checked;
      }
    }
    syncWindowText();
    syncLowIld();
    $("reset-shape").disabled = isDefaultSound();
    $("reset-all").disabled = Object.keys(defaults).every((key) => app.config[key] === defaults[key]);
    const preset = Object.keys(presets).find((name) => presets[name] === app.config.seed_pool);
    $("seed-preset").value = preset || "custom";
    $("workers").value = app.config.workers;
    const hidden = ["base_seed", "early_ap_seed_pool", "early_control_count", "seed_pool"]
      .filter((key) => app.config[key] !== defaults[key] && !(key === "seed_pool" && preset));
    $("hidden-info").hidden = !hidden.length;
    $("hidden-info").textContent = hidden.length
      ? `불러온 설정에만 있는 값(읽기 전용): ${hidden.map((key) => `${key}=${app.config[key]}`).join(", ")}` : "";
  }

  // ---------------------------------------------------------------- 공간 설정
  const ratioIn = (value, [low, high]) => clamp((value - low) / (high - low), [0, 1]);

  function syncRoomPanel() {
    const { room_ranges: ranges, default_room: defaults } = app.boot;
    for (const [id, key, digits] of ROOM_FIELDS) {
      const number = $(id);
      [number.min, number.max] = ranges[key];
      number.value = app.room[key].toFixed(digits);
      const range = $(`${id}-range`);
      if (!range) continue;
      [range.min, range.max] = ranges[key];
      range.value = app.room[key];
      range.parentElement.style.setProperty("--p", ratioIn(app.room[key], ranges[key]));
      range.parentElement.style.setProperty("--d", ratioIn(defaults[key], ranges[key]));
    }
  }

  function renderRoomState() {
    const badge = $("room-state");
    badge.textContent = app.roomLinked ? "공간 연동" : "직접 조정됨";
    badge.classList.toggle("manual", !app.roomLinked);
    $("room-state-hint").hidden = app.roomLinked;
  }

  function showRoomNotes(parts = [], error = false) {
    const line = $("room-notes");
    line.hidden = !parts.length;
    line.classList.toggle("err", error);
    line.replaceChildren(...parts);
  }

  function setRoom(key, raw, digits) {
    const { room_ranges: ranges } = app.boot;
    const old = app.room[key];
    const value = Number(clamp(raw, ranges[key]).toFixed(digits));
    if (DIMENSIONS.includes(key) && $("room-lock-ratio").checked) {
      // 세 치수가 모두 범위 안에 남는 배율로 제한한다
      const factor = clamp(raw / old, [
        Math.max(...DIMENSIONS.map((name) => ranges[name][0] / app.room[name])),
        Math.min(...DIMENSIONS.map((name) => ranges[name][1] / app.room[name])),
      ]);
      for (const name of DIMENSIONS) {
        app.room[name] = Number(clamp(app.room[name] * factor, ranges[name]).toFixed(digits));
      }
    } else {
      app.room[key] = value;
    }
    syncRoomPanel();
    scheduleDesign();
  }

  function bindRoom() {
    for (const [id, key, digits] of ROOM_FIELDS) {
      $(id).addEventListener("change", () => {
        const raw = Number($(id).value);
        if ($(id).value === "" || !Number.isFinite(raw)) return syncRoomPanel();
        setRoom(key, raw, digits);
      });
      const range = $(`${id}-range`);
      if (range) range.addEventListener("input", () => setRoom(key, Number(range.value), digits));
    }
  }

  /** 불러오거나 되돌린 설정에 공간 패널과 상태 표시를 맞춘다 */
  function adoptRoom(metrics) {
    app.roomLinked = isDefaultSound();
    if (app.roomLinked) {
      app.room = { ...app.boot.default_room };
    } else if (metrics) {
      const source = { ...metrics, reverb_s: app.config.decay_t };
      for (const [, key, digits] of ROOM_FIELDS) {
        app.room[key] = Number(clamp(source[key], app.boot.room_ranges[key]).toFixed(digits));
      }
    }
    syncRoomPanel();
    renderRoomState();
    showRoomNotes();
  }

  function replaceConfig(config, metrics) {
    app.config = { ...config };
    adoptRoom(metrics);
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
      replaceConfig(config, reply.room_metrics);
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

  /** 미리보기와 공간 설계가 순번과 AbortController를 함께 쓴다. 새 요청은 이전 것을 즉시 버린다 */
  function queueRequest(send, design) {
    clearTimeout(previewTimer);
    previewSeq += 1;
    if (previewAbort) previewAbort.abort();
    app.designPending = design;
    previewTimer = setTimeout(send, 80);
  }

  function schedulePreview() {
    queueRequest(requestPreview, false);
  }

  function scheduleDesign() {
    queueRequest(requestDesign, true);
    render();
  }

  function showPreviewError() {
    $("preview-error").hidden = !app.previewError;
    $("preview-error").textContent = app.previewError || "";
  }

  async function requestDesign() {
    const seq = previewSeq;
    previewAbort = new AbortController();
    const room = { ...app.room };
    try {
      const reply = await api("/api/design-room", {
        method: "POST", body: { room, config: app.config }, signal: previewAbort.signal,
      });
      if (seq !== previewSeq) return;
      // 계산 설정(workers, 시드)은 요청 뒤에 바뀌었을 수 있어 소리 설정만 받는다
      for (const key of soundKeys()) app.config[key] = reply.config[key];
      app.preview = reply.preview;
      app.previewError = null;
      app.designPending = false;
      app.roomLinked = true;
      // 포화 안내(첫 항목)는 아래의 강조 문구로 대신한다
      const notes = reply.notes.slice(reply.saturated ? 1 : 0).join(" · ");
      showRoomNotes([
        ...(reply.saturated ? [element("strong", {
          textContent: `요청 거리 ${room.distance_m.toFixed(1)} m → 도달 ${reply.achieved_distance_m.toFixed(1)} m(DSP 잔향 범위 제한) `,
        })] : []),
        ...(notes ? [notes] : []),
      ]);
      renderRoomState();
      syncControls();
      renderRoomMetrics();
      drawGraph();
      showPreviewError();
      checkInspectStale();
      render();
    } catch (error) {
      if (seq !== previewSeq || error.name === "AbortError") return;
      showRoomNotes([`공간 설정을 적용하지 못했습니다: ${error.message}`], true);
      schedulePreview();  // 설계 때문에 취소된 미리보기를 현재 설정으로 다시 받는다
      render();
    }
  }

  async function requestPreview() {
    const seq = previewSeq;
    previewAbort = new AbortController();
    try {
      const reply = await api("/api/preview", {
        method: "POST", body: { config: app.config }, signal: previewAbort.signal,
      });
      if (seq !== previewSeq) return;
      app.preview = reply;
      app.previewError = null;
      renderRoomMetrics();
      drawGraph();
    } catch (error) {
      if (seq !== previewSeq || error.name === "AbortError") return;
      app.previewError = error.message;
    }
    showPreviewError();
    render();
  }

  function renderRoomMetrics() {
    const room = app.preview.room_metrics;
    const num = (value, digits) => (value == null ? "–" : value.toFixed(digits));
    const set = (id, value, sub, tip) => {
      const node = $(id);
      const [main, detail] = node.querySelectorAll("dd");
      main.textContent = value;
      detail.textContent = sub;
      node.dataset.tip = tip;
    };
    set("kpi-room", `약 ${num(room.width_m, 0)} × ${num(room.depth_m, 0)} × ${num(room.height_m, 0)} m`, "",
      `부피 ${num(room.volume_m3, 0)} m³ · 등가 흡음률 ᾱ ${num(room.alpha_bar, 2)} · ${room.aspect_ratio} ${
        room.room_explicit ? "지정 공간" : "형상 가정"}`);
    set("kpi-distance", `약 ${num(room.distance_m, 1)} m`, `임계 거리 d_c ${num(room.dc_m, 1)} m`,
      `지향 계수 Q=${room.q_assumed} 가정 추정치 · 천장 1차 반사 예측 ITDG ${num(room.ceiling_itdg_ms, 1)} ms`);
    set("kpi-ratio", `${num(room.r_over_dc, 2)}×`,
      `${room.dc_label} · DRR ${room.drr_db == null ? "–" : signed(room.drr_db, 1)}`,
      "음원 거리 / 임계 거리");
    set("kpi-decay", room.t30_eff_s == null ? `T ${num(room.decay_by_hz["1000"], 2)} s` : `T30 ${num(room.t30_eff_s, 2)} s`,
      room.ir_duration_s > 2.1 ? `IR ${num(room.ir_duration_s, 2)} s (자동 연장)` : "IR 2.0 s",
      `감쇠 시간 · ${Object.entries(room.decay_by_hz)
        .map(([hz, value]) => `${Number(hz) / 1000} kHz ${num(value, 2)} s`).join(" / ")}`);
  }

  function svgNode(tag, attributes, text) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
    if (text !== undefined) node.textContent = text;
    return node;
  }

  let plot = null;

  function drawGraph() {
    const svg = $("graph");
    const { clientWidth: width, clientHeight: height } = svg;
    if (!width || !height) return;  // 다른 페이지가 열려 있다
    const span = app.span;
    const box = { left: 52, right: width - 16, top: 6, bottom: height - 28 };
    const x = (t) => box.left + (t / span) * (box.right - box.left);
    const y = (v) => box.top + (-v / 80) * (box.bottom - box.top);
    plot = { box, x, y, span };
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);

    const clip = svgNode("clipPath", { id: "plot" });
    clip.append(svgNode("rect", {
      x: box.left, y: box.top, width: box.right - box.left, height: box.bottom - box.top,
    }));
    const nodes = [clip];
    for (let v = 0; v >= -80; v -= 20) {
      nodes.push(svgNode("line", { class: "grid", x1: box.left, x2: box.right, y1: y(v), y2: y(v) }));
      nodes.push(svgNode("text", { x: box.left - 9, y: y(v) + 4, "text-anchor": "end" }, v ? minus(String(v)) : "0 dB"));
    }
    for (let i = 0; i <= 5; i += 1) {
      const t = (span / 5) * i;
      nodes.push(svgNode("line", { class: "grid time", x1: x(t), x2: x(t), y1: box.top, y2: box.bottom }));
      nodes.push(svgNode("text", { x: x(t), y: height - 9, "text-anchor": i === 5 ? "end" : "middle" }, `${t} ms`));
    }
    $("key-hf").hidden = !(app.preview?.hf_8k_db && app.preview.normalized_config.freq_decay > 0);
    if (app.preview) {
      const { t_ms: t, current_db: current, default_db: base, low_t_ms: lowT, low_db: low } = app.preview;
      const path = (times, values) => times.map((time, i) =>
        `${i ? "L" : "M"}${x(time).toFixed(1)},${y(Math.max(values[i], -100)).toFixed(1)}`).join("");
      const line = path(t, current);
      nodes.push(svgNode("path", {
        class: "area", d: `${line}L${x(t[t.length - 1])},${y(-100)}L${x(t[0])},${y(-100)}Z`, "clip-path": "url(#plot)",
      }));
      for (const [name, d] of [["default", path(t, base)], ["low", path(lowT, low)], ["current", line]]) {
        nodes.push(svgNode("path", { class: `curve ${name}`, d, "clip-path": "url(#plot)" }));
      }
      if (app.preview.hf_8k_db) {
        nodes.push(svgNode("path", { class: "curve hf", d: path(t, app.preview.hf_8k_db), "clip-path": "url(#plot)" }));
      }
    }
    // 곡선과 같은 설정의 창을 그린다
    const shape = app.preview?.normalized_config ?? app.config;
    const { itdg_ms: start, buildup_end_ms: build } = shape;
    nodes.push(svgNode("rect", {
      class: "shade", x: x(0), y: box.top, width: x(start) - x(0), height: box.bottom - box.top,
    }));
    if (build > 0) {
      nodes.push(svgNode("rect", {
        class: "buildup", x: x(start), y: box.top, width: x(build) - x(start), height: box.bottom - box.top,
      }));
    }
    nodes.push(svgNode("line", { class: "fixed", x1: x(start), x2: x(start), y1: box.top, y2: box.bottom }));
    nodes.push(svgNode("text", { class: "fixed-label", x: x(start) + 6, y: box.top + 13 },
      build > 0 ? `${start} ms · 빌드업 ~${build} ms` : `${start} ms`));
    nodes.push(svgNode("g", { id: "cursor" }));
    svg.replaceChildren(...nodes);
  }

  function interpolate(times, values, t) {
    const last = times.length - 1;
    if (t < times[0] || t > times[last]) return null;
    const i = Math.min(last - 1, Math.max(0, times.findIndex((time) => time >= t) - 1));
    return values[i] + ((values[i + 1] - values[i]) * (t - times[i])) / (times[i + 1] - times[i]);
  }

  function drawCursor(event) {
    const cursor = document.getElementById("cursor");
    if (!cursor || !plot) return;
    const { box, span } = plot;
    const px = event ? event.clientX - $("graph").getBoundingClientRect().left : -1;
    if (!app.preview || px < box.left || px > box.right) return cursor.replaceChildren();
    const t = ((px - box.left) / (box.right - box.left)) * span;
    const { t_ms: times, current_db: current, low_t_ms: lowTimes, low_db: low } = app.preview;
    const level = interpolate(times, current, t);
    const lowLevel = interpolate(lowTimes, low, t);
    const parts = [`${t.toFixed(1)} ms`];
    if (level != null && level > -100) parts.push(signed(level, 1));
    if (lowLevel != null && lowLevel > -100) parts.push(`저역 ${signed(lowLevel, 1)}`);
    const hfLevel = app.preview.hf_8k_db ? interpolate(times, app.preview.hf_8k_db, t) : null;
    if (hfLevel != null && hfLevel > -100) parts.push(`8 kHz ${signed(hfLevel, 1)}`);
    const text = svgNode("text", { y: box.top + 21 }, parts.join(" · "));
    const frame = svgNode("rect", { y: box.top + 5, height: 24, rx: 6 });
    cursor.replaceChildren(svgNode("line", { class: "cursor", x1: px, x2: px, y1: box.top, y2: box.bottom }),
      svgNode("g", { class: "readout" }));
    cursor.lastChild.append(frame, text);
    const width = text.getComputedTextLength() + 20;
    const left = px + 10 + width > box.right ? px - 10 - width : px + 10;
    frame.setAttribute("x", left);
    frame.setAttribute("width", width);
    text.setAttribute("x", left + 10);
  }

  function setSpan(span) {
    app.span = span;
    for (const button of document.querySelectorAll("[data-span]")) {
      button.setAttribute("aria-pressed", String(Number(button.dataset.span) === span));
    }
    drawGraph();
  }

  // ---------------------------------------------------------------- 파일 선택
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

  // ---------------------------------------------------------------- 저장과 테마
  // 실행할 때마다 포트가 바뀌므로 localStorage 대신 쿠키에 저장한다. 토큰은 넣지 않는다
  function setCookie(name, value) {
    document.cookie = `${name}=${value}; Max-Age=31536000; Path=/; SameSite=Strict`;
  }

  function getCookie(name) {
    const found = document.cookie.split("; ").find((item) => item.startsWith(`${name}=`));
    return found ? found.slice(name.length + 1) : null;
  }

  const systemLight = matchMedia("(prefers-color-scheme: light)");

  function applyTheme() {
    // localStorage는 이전 버전에서 저장한 값을 위한 폴백이다
    const saved = getCookie("brir_theme") || localStorage.getItem("brir-theme");
    const choice = ["dark", "light", "system"].includes(saved) ? saved : "dark";
    const theme = choice === "system" ? (systemLight.matches ? "light" : "dark") : choice;
    document.documentElement.dataset.theme = theme;
    document.querySelector('meta[name="theme-color"]').content = THEME_COLORS[theme];
    for (const button of document.querySelectorAll("[data-theme-choice]")) {
      button.setAttribute("aria-pressed", String(button.dataset.themeChoice === choice));
    }
  }

  function bindTips() {
    const tip = $("tip");
    const show = (event) => {
      const target = event.target.closest("[data-tip]");
      tip.hidden = !target;
      if (!target) return;
      tip.textContent = target.dataset.tip;
      const anchor = target.getBoundingClientRect();
      const box = tip.getBoundingClientRect();
      const above = anchor.top - box.height - 4;
      tip.style.left = `${Math.max(8, Math.min(anchor.left, innerWidth - box.width - 8))}px`;
      tip.style.top = `${above < 8 ? anchor.bottom + 4 : above}px`;
    };
    document.addEventListener("pointerover", show);
    document.addEventListener("focusin", show);
    document.documentElement.addEventListener("pointerleave", () => { tip.hidden = true; });
  }

  function bindEvents() {
    for (const button of document.querySelectorAll("[data-go]")) {
      button.addEventListener("click", () => go(button.dataset.go));
    }
    $("run-status").addEventListener("click", () => go($("run-status").dataset.target));
    $("notice-close").addEventListener("click", () => showNotice(""));
    for (const button of document.querySelectorAll("[data-span]")) {
      button.addEventListener("click", () => setSpan(Number(button.dataset.span)));
    }
    $("graph").addEventListener("pointermove", drawCursor);
    $("graph").addEventListener("pointerleave", () => drawCursor(null));
    bindTips();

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
    $("reset-shape").addEventListener("click", () => {
      const restored = Object.fromEntries(soundKeys().map((key) => [key, app.boot.defaults[key]]));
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

  // ---------------------------------------------------------------- 업데이트 알림
  function renderUpdate() {
    const found = app.updateFound;
    const parts = [`현재 v${app.boot.version}`];
    if (found) parts.push(`새 버전 v${found.version}가 있습니다`);
    else if (app.updateLatest) parts.push("최신 버전입니다");
    if (app.updateChecking) parts.push("확인 중…");
    else if (app.updateError) parts.push(app.updateError);
    $("update-status").textContent = parts.join(" · ");
    $("update-check").disabled = app.updateChecking;

    $("update-release").hidden = !found;
    $("update-banner").hidden = !found
      || getCookie("brir_update_dismissed") === encodeURIComponent(found.version);
    const settings = document.querySelector('[data-node="settings"]');
    settings.classList.toggle("has-update", Boolean(found));
    if (!found) {
      settings.removeAttribute("aria-label");
      return;
    }
    settings.setAttribute("aria-label", `설정 (새 버전 v${found.version} 있음)`);
    $("update-text").textContent = `새 버전 v${found.version}가 있습니다`;
    $("update-release").href = $("update-link").href = found.url;
  }

  async function checkUpdate(force) {
    if (app.updateChecking) return;
    app.updateChecking = true;
    renderUpdate();
    try {
      const res = await api("/api/update", { method: "POST", body: { force } });
      if (res.status === "error") {
        app.updateError = res.error;  // 이미 찾은 새 버전은 유지한다
      } else {
        app.updateFound = res.status === "available"
          ? { version: res.latest_version, url: res.release_url } : null;
        app.updateLatest = res.status === "up_to_date";
        app.updateError = "";
      }
    } catch {
      app.updateError = "업데이트를 확인할 수 없습니다";
    } finally {
      app.updateChecking = false;
      renderUpdate();
    }
  }

  function bindUpdate() {
    $("update-check").addEventListener("click", () => checkUpdate(true));
    $("update-auto").checked = getCookie("brir_update_auto") !== "0";
    $("update-auto").addEventListener("change", () =>
      setCookie("brir_update_auto", $("update-auto").checked ? "1" : "0"));
    $("update-close").addEventListener("click", () => {
      setCookie("brir_update_dismissed", encodeURIComponent(app.updateFound.version));
      $("update-banner").hidden = true;
    });
    renderUpdate();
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
    applyTheme();
    systemLight.addEventListener("change", applyTheme);
    for (const button of document.querySelectorAll("[data-theme-choice]")) {
      button.addEventListener("click", () => {
        setCookie("brir_theme", button.dataset.themeChoice);
        applyTheme();
      });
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
    SHAPE_KEYS = app.boot.shape_keys;
    ROOM_KEYS = app.boot.room_keys;
    app.room = { ...app.boot.default_room };  // 표시만 채운다. 설계는 사용자가 조작할 때만 요청한다
    for (const item of app.boot.layouts) {
      $("layout").append(element("option", { value: item.name, textContent: `${item.name} (${item.n_channels}ch)` }));
    }
    $("layout").append(element("option", { value: CUSTOM, textContent: "커스텀 JSON 파일" }));
    if (!app.boot.dialog_available) {
      for (const button of document.querySelectorAll(".dialog-button")) button.hidden = true;
    }
    $("workers").max = app.boot.cpu_count;
    $("workers-hint").textContent = `추천 ${app.boot.recommended_workers}개, 최대 ${app.boot.cpu_count}개`;
    buildSliders();
    bindEvents();
    bindRoom();
    syncRoomPanel();
    syncControls();
    go("input");
    new ResizeObserver(drawGraph).observe($("graph"));
    schedulePreview();
    render();
    bindUpdate();
    poll();
    if (getCookie("brir_update_auto") !== "0") checkUpdate(false);
  }

  start();
})();
