(() => {
  const $ = (id) => document.getElementById(id);

  let lastChatLen = 0;
  let lastPcSeq = -1;
  let currentPlanId = null;
  let sendingChat = false;
  let toastTimer = null;

  function showToast(msg, isError = false) {
    const el = $("toastBox");
    if (!el) return;
    el.textContent = String(msg || "");
    el.classList.toggle("error", Boolean(isError));
    el.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add("hidden"), isError ? 5000 : 2800);
  }

  function askInPageConfirm(title, bodyText) {
    return new Promise((resolve) => {
      const modal = $("confirmModal");
      $("confirmTitle").textContent = title;
      $("confirmBody").innerHTML = escapeHtml(bodyText);
      modal.classList.remove("hidden");
      const cleanup = (ans) => {
        modal.classList.add("hidden");
        $("btnConfirmOk").onclick = null;
        $("btnConfirmCancel").onclick = null;
        resolve(ans);
      };
      $("btnConfirmOk").onclick = () => cleanup(true);
      $("btnConfirmCancel").onclick = () => cleanup(false);
    });
  }

  async function postJson(url, payload = {}) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }
    return data;
  }

  function escapeHtml(text) {
    return String(text || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/\n/g, "<br/>");
  }

  function fmtPose(p) {
    if (!p) return "—";
    const sx = p.x >= 0 ? `+${p.x.toFixed(3)}` : p.x.toFixed(3);
    const sy = p.y >= 0 ? `+${p.y.toFixed(3)}` : p.y.toFixed(3);
    const sz = p.z >= 0 ? `+${p.z.toFixed(3)}` : p.z.toFixed(3);
    return `xyz=(${sx}, ${sy}, ${sz}) rpy=(${p.roll_deg}°, ${p.pitch_deg}°, ${p.yaw_deg}°)`;
  }

  function renderChat(history) {
    if (!Array.isArray(history) || history.length === lastChatLen) return;
    lastChatLen = history.length;
    const container = $("chatMessages");
    if (history.length === 0) {
      container.innerHTML = `
        <div class="msg msg-assistant">
          <div class="msg-meta">VLM 助手 · 已清空</div>
          <div class="msg-body">对话已重置，请直接告诉我你想观察、抓取或放置什么物体。</div>
        </div>`;
      return;
    }

    container.innerHTML = history
      .map((m) => {
        const cls = m.role === "user" ? "msg-user" : "msg-assistant";
        const who = m.role === "user" ? "你" : "VLM 助手";
        const extras = [];
        if (m.ts) extras.push(m.ts);
        if (m.latency_s) extras.push(`${m.latency_s}s`);
        if (m.action && m.action !== "chat") extras.push(m.action.toUpperCase());
        if (m.preset) extras.push(`preset:${m.preset}`);
        return `
          <div class="msg ${cls}">
            <div class="msg-meta">${who}${extras.length ? " · " + extras.join(" · ") : ""}</div>
            <div class="msg-body">${escapeHtml(m.content)}</div>
          </div>`;
      })
      .join("");
    container.scrollTop = container.scrollHeight;
  }

  function renderApprovalCard(pending, busy) {
    const card = $("approvalCard");
    if (!pending || pending.status !== "pending") {
      card.classList.add("hidden");
      currentPlanId = null;
      return;
    }
    currentPlanId = pending.plan_id;
    card.classList.remove("hidden");
    $("apActionBadge").textContent = String(pending.action || "ACTION").toUpperCase();
    $("apTitle").textContent = pending.target_name
      ? `目标：${pending.target_name}${pending.place_target ? " → " + pending.place_target : ""}`
      : `执行指令：${pending.action}`;

    const rows = [];
    if (pending.preset) {
      const modeTag = pending.stepless_auto ? " (AUTO 无极探针 + 先验融合)" : "";
      rows.push(
        `触觉档位：<b>${pending.preset}${modeTag}</b>（目标力 ${Math.round(pending.target_force || 0)}，峰值 ≤ ${Math.round(
          pending.max_peak_taxel || 0
        )}）`
      );
    }
    if (pending.strategy) {
      rows.push(
        `抓取策略：<b>${pending.strategy}</b> · 规划器：<b>${pending.chosen_planner || "—"}</b> · 试抬防滑：<b>${
          pending.test_lift ? "开启" : "关闭"
        }</b>`
      );
    }
    if (pending.material) {
      rows.push(
        `物性推断：${pending.material} · 脆度 ${pending.fragility_score}/5${
          pending.memory_applied ? " · 已融合历史触觉记忆" : ""
        }`
      );
    }
    if (pending.place_target) {
      rows.push(`放置目标：<b>${pending.place_target}</b>`);
    }
    if (pending.error) {
      rows.push(`<span style="color:#f87171">错误：${escapeHtml(pending.error)}</span>`);
    }
    $("apDetails").innerHTML = rows.join("<br/>") || escapeHtml(pending.reply);
    $("btnApprovePlan").disabled = Boolean(busy || pending.error);
  }

  function renderSparkline(hist) {
    const poly = $("forceLine");
    if (!poly || !Array.isArray(hist) || hist.length < 2) return;
    const maxF = Math.max(400, ...hist.map((p) => Number(p.f || 0)));
    const w = 260;
    const h = 36;
    const pts = hist.map((p, i) => {
      const x = (i / (hist.length - 1)) * w;
      const y = h - 3 - (Number(p.f || 0) / maxF) * (h - 6);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    poly.setAttribute("points", pts.join(" "));
  }

  function renderState(s) {
    $("connDot").style.background = "#22c55e";
    $("modeBadge").textContent = s.mock_hardware ? "MOCK SIM" : "REAL HARDWARE";
    const statusEl = $("statusBadge");
    statusEl.textContent = String(s.status || "ready").toUpperCase();
    statusEl.classList.toggle("busy", Boolean(s.busy));
    $("fpsBadge").textContent = `${Number(s.fps || 0).toFixed(1)} FPS`;
    const vlmBadge = $("vlmHealthBadge");
    if (vlmBadge && s.backend) {
      const online = Boolean(s.backend.online);
      vlmBadge.textContent = online ? `VLM 在线 (${s.backend.active})` : `VLM 未连接 (${s.backend.active})`;
      vlmBadge.title = s.backend.detail || "";
      vlmBadge.classList.toggle("pill-online", online);
      vlmBadge.classList.toggle("pill-offline", !online);
      vlmBadge.classList.remove("pill-dim");
    }
    $("modelLabel").textContent = `Backend: ${s.backend.active} · ${s.backend.model}`;
    $("memCount").textContent = String(s.memory_count || 0);

    const sel = $("backendSelect");
    if (document.activeElement !== sel && sel.value !== s.backend.active) {
      sel.value = s.backend.active;
    }
    $("dryRunToggle").checked = Boolean(s.dry_run);
    $("confirmToggle").checked = Boolean(s.require_confirmation);

    // Detections
    const dets = s.detections || [];
    $("detCount").textContent = `${dets.length} 个目标`;
    const chips = $("detChips");
    if (dets.length === 0) {
      chips.innerHTML = `<span class="muted">当前视野无检测目标</span>`;
    } else {
      chips.innerHTML = dets
        .map(
          (d) =>
            `<button class="det-chip" data-label="${escapeHtml(d.label)}">#${d.id} ${escapeHtml(d.label)} (${Math.round(
              d.conf * 100
            )}%)</button>`
        )
        .join("");
    }

    // Tactile KPIs + hardware adapter badge + preset pills
    const tac = s.tactile || {};
    $("kpiTotalF").textContent = Math.round(tac.total_force || 0);
    $("kpiPeakF").textContent = Math.round(tac.peak_taxel || 0);
    $("kpiBalance").textContent = Number(tac.balance || 0).toFixed(2);
    const hwBadge = $("tactileHwBadge");
    if (hwBadge && tac.hardware) {
      const hw = tac.hardware;
      hwBadge.textContent = hw.adapter_summary || "USB-TTL";
      const l = hw.left || {};
      const r = hw.right || {};
      const lTip = `L: ${l.configured_port || "—"}${l.resolved_device && l.resolved_device !== l.configured_port ? " -> " + l.resolved_device : ""}${l.serial_number ? " (SN=" + l.serial_number + ")" : ""}`;
      const rTip = `R: ${r.configured_port || "—"}${r.resolved_device && r.resolved_device !== r.configured_port ? " -> " + r.resolved_device : ""}${r.serial_number ? " (SN=" + r.serial_number + ")" : ""}`;
      hwBadge.title = `${lTip} | ${rTip}`;
    }
    document.querySelectorAll("#presetBar button").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.preset === tac.preset);
    });
    renderSparkline(s.force_history);

    // TCP Pose
    const tcp = s.tcp_pose || {};
    const fmtM = (v) => (Number(v || 0) >= 0 ? `+${Number(v || 0).toFixed(3)}` : Number(v || 0).toFixed(3));
    $("tcpX").textContent = fmtM(tcp.x);
    $("tcpY").textContent = fmtM(tcp.y);
    $("tcpZ").textContent = fmtM(tcp.z);
    $("tcpR").textContent = `${Number(tcp.roll_deg || 0).toFixed(1)}°`;
    $("tcpP").textContent = `${Number(tcp.pitch_deg || 0).toFixed(1)}°`;
    $("tcpYaw").textContent = `${Number(tcp.yaw_deg || 0).toFixed(1)}°`;

    // Gripper
    const g = s.gripper || {};
    const mm = Number(g.position_mm || 0);
    $("gripMm").textContent = mm.toFixed(1);
    $("gripRad").textContent = Number(g.angle_rad || 0).toFixed(2);
    $("gripTq").textContent = Number(g.torque_nm || 0).toFixed(2);
    $("heldObj").textContent = g.held_object || (g.holding ? "已夹持" : "无");
    $("jawBar").style.width = `${Math.max(4, Math.min(100, (mm / 90.0) * 100))}%`;
    const holdEl = $("holdBadge");
    holdEl.textContent = g.holding ? "HOLDING OBJECT" : "OPEN / IDLE";
    holdEl.classList.toggle("holding", Boolean(g.holding));

    // Joints
    const jDeg = s.joints_deg || [];
    const jStrip = $("jointsStrip");
    if (jDeg.length > 0) {
      jStrip.innerHTML = jDeg
        .map((deg, idx) => `<div class="joint-pill"><span>J${idx + 1}</span><b class="mono">${deg.toFixed(1)}°</b></div>`)
        .join("");
    }

    // Planned poses
    const pp = s.planned_poses || {};
    const keys = ["pregrasp", "grasp", "retreat", "pre_place", "place"].filter((k) => pp[k]);
    const ppEl = $("plannedPosesList");
    if (keys.length === 0) {
      ppEl.innerHTML = `<span class="muted">等待大模型生成抓取/放置规划…</span>`;
      $("plannerTag").textContent = "Planner: —";
    } else {
      ppEl.innerHTML = keys.map((k) => `<div><b>${k}:</b> ${fmtPose(pp[k])}</div>`).join("");
      if (s.pending_plan && s.pending_plan.chosen_planner) {
        $("plannerTag").textContent = `Planner: ${s.pending_plan.chosen_planner}`;
      }
    }

    // 3D Point Cloud metadata (image itself streams live via /stream/pointcloud MJPEG!)
    const pcMeta = s.pointcloud_meta || {};
    if ($("liveAnygraspToggle") && typeof pcMeta.live_anygrasp === "boolean") {
      $("liveAnygraspToggle").checked = pcMeta.live_anygrasp;
    }
    if ($("pcMetaBadge")) {
      const tgt = pcMeta.target ? ` · ${pcMeta.target}` : "";
      $("pcMetaBadge").textContent = `${pcMeta.planner || "AnyGrasp"}${tgt} (${pcMeta.points || 0} pts, ${pcMeta.grippers || 0} 夹爪)`;
    }
    if ($("pcTimeBadge")) {
      $("pcTimeBadge").textContent = pcMeta.updated_at ? `LIVE ${pcMeta.updated_at}` : "—";
    }

    renderChat(s.chat_history || []);
    renderApprovalCard(s.pending_plan, s.busy);

    // Logs
    const logs = s.activity_log || [];
    $("activityLog").innerHTML = logs
      .slice(-20)
      .reverse()
      .map((l) => `<div>[${l.ts}] <b>${l.level.toUpperCase()}</b> ${escapeHtml(l.msg)}</div>`)
      .join("");

    $("btnMoveReady").disabled = Boolean(s.busy);
    $("btnRelease").disabled = Boolean(s.busy);
  }

  async function pollState() {
    try {
      const res = await fetch("/api/state", { cache: "no-store" });
      if (res.ok) {
        const s = await res.json();
        renderState(s);
      }
    } catch (_) {
      $("connDot").style.background = "#ef4444";
    }
  }

  async function sendMessage(text) {
    const msg = String(text || "").trim();
    if (!msg || sendingChat) return;
    sendingChat = true;
    $("btnSend").disabled = true;
    $("btnSend").textContent = "思考中…";
    try {
      const res = await postJson("/api/chat", { message: msg });
      $("chatInput").value = "";
      if (res.state) renderState(res.state);
    } catch (err) {
      const errMsg = String(err.message || err);
      showToast(`对话失败：${errMsg}`, true);
      const container = $("chatMessages");
      const hint = errMsg.includes("Connection refused")
        ? "本地 8000 端口 Qwen3-VL-32B (vLLM) 尚未启动。请在另一个终端运行：\nconda activate vllm-vlm && bash scripts/start_local_qwen3_vl_32b.sh vllm\n（或在顶部 VLM 后端下拉框切换为 dashscope / gemini / mock）"
        : errMsg;
      container.insertAdjacentHTML(
        "beforeend",
        `<div class="msg msg-assistant"><div class="msg-meta">系统提示 · 连接异常</div><div class="msg-body">${escapeHtml(hint)}</div></div>`
      );
      container.scrollTop = container.scrollHeight;
    } finally {
      sendingChat = false;
      $("btnSend").disabled = false;
      $("btnSend").textContent = "发送";
    }
  }

  // Event bindings
  $("chatForm").addEventListener("submit", (e) => {
    e.preventDefault();
    sendMessage($("chatInput").value);
  });

  $("chatInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage($("chatInput").value);
    }
  });

  document.querySelectorAll(".quick-btn").forEach((btn) => {
    btn.addEventListener("click", () => sendMessage(btn.dataset.msg));
  });

  $("detChips").addEventListener("click", (e) => {
    const chip = e.target.closest(".det-chip");
    if (!chip) return;
    const inp = $("chatInput");
    inp.value = `${inp.value ? inp.value + " " : ""}抓取 ${chip.dataset.label}`;
    inp.focus();
  });

  $("btnApprovePlan").addEventListener("click", async () => {
    if (!currentPlanId) return;
    try {
      await postJson("/api/plan/approve", { plan_id: currentPlanId });
      showToast("已开始执行规划动作…");
      pollState();
    } catch (err) {
      showToast(`无法执行：${err.message}`, true);
    }
  });

  $("btnCancelPlan").addEventListener("click", async () => {
    await postJson("/api/plan/cancel");
    showToast("已取消当前动作计划");
    pollState();
  });

  $("btnMoveReady").addEventListener("click", async () => {
    try {
      await postJson("/api/robot/action", { action: "move_ready" });
      showToast("正在回到观察准备位…");
      pollState();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  $("btnRelease").addEventListener("click", async () => {
    const ok = await askInPageConfirm("松开夹爪", "确认在当前位置张开夹爪？请确认下方无易碎品坠落风险。");
    if (!ok) return;
    try {
      await postJson("/api/robot/action", { action: "release" });
      showToast("正在张开夹爪…");
      pollState();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  $("btnSafeHome").addEventListener("click", async () => {
    const ok = await askInPageConfirm("安全归位 (Safe-Home)", "确认立即平滑回到安全归零位？（服务保持运行，稍后可点“回准备位”继续）");
    if (!ok) return;
    try {
      await postJson("/api/robot/action", { action: "safe_home" });
      showToast("正在执行平滑安全归零 (safe_home)…");
      pollState();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  $("btnShutdown").addEventListener("click", async () => {
    const ok = await askInPageConfirm(
      "安全停机并退出服务",
      "机械臂将平滑回到安全归零位、关闭电机使能、触觉传感器与相机，并停止本网页服务。确认退出？"
    );
    if (!ok) return;
    try {
      const res = await postJson("/api/system/shutdown");
      showToast(res.message || "正在安全归零并关闭服务…");
    } catch (err) {
      showToast(err.message, true);
    }
  });

  $("backendSelect").addEventListener("change", async (e) => {
    try {
      const res = await postJson("/api/backend", { backend: e.target.value });
      showToast(res.ok ? `已切换 VLM 后端：${res.backend}` : `后端未就绪：${res.detail}`, !res.ok);
      pollState();
    } catch (err) {
      showToast(`切换后端失败：${err.message}`, true);
    }
  });

  $("dryRunToggle").addEventListener("change", async (e) => {
    await postJson("/api/settings", { dry_run: e.target.checked });
    showToast(e.target.checked ? "已开启 Dry-Run（不动真机）" : "已关闭 Dry-Run（真机可执行）");
    pollState();
  });

  $("confirmToggle").addEventListener("change", async (e) => {
    await postJson("/api/settings", { require_confirmation: e.target.checked });
    showToast(e.target.checked ? "已开启：动作前需手动确认" : "已关闭确认：大模型规划后自动执行");
    pollState();
  });

  $("presetBar").addEventListener("click", async (e) => {
    const btn = e.target.closest("button[data-preset]");
    if (!btn) return;
    await postJson("/api/settings", { preset: btn.dataset.preset });
    showToast(`触觉预设切换为：${btn.dataset.preset}`);
    pollState();
  });

  $("btnClearChat").addEventListener("click", async () => {
    await postJson("/api/chat/clear");
    lastChatLen = -1;
    showToast("对话历史已清空");
    pollState();
  });

  if ($("liveAnygraspToggle")) {
    $("liveAnygraspToggle").addEventListener("change", async (e) => {
      await postJson("/api/pointcloud/view", { live_anygrasp: e.target.checked });
      showToast(e.target.checked ? "已开启实时 AnyGrasp 候选夹爪推理" : "已关闭实时 AnyGrasp（仅显示点云）");
    });
  }
  if ($("btnPcLeft")) {
    $("btnPcLeft").addEventListener("click", () => postJson("/api/pointcloud/view", { yaw_delta_deg: -20 }));
  }
  if ($("btnPcRight")) {
    $("btnPcRight").addEventListener("click", () => postJson("/api/pointcloud/view", { yaw_delta_deg: +20 }));
  }
  if ($("btnPcTop")) {
    $("btnPcTop").addEventListener("click", () => postJson("/api/pointcloud/view", { yaw_deg: 0, pitch_deg: 80 }));
  }
  if ($("btnPcReset")) {
    $("btnPcReset").addEventListener("click", () => postJson("/api/pointcloud/view", { yaw_deg: -24, pitch_deg: 22 }));
  }

  async function openMemoryModal() {
    const res = await fetch("/api/memory");
    const data = await res.json();
    const list = $("memoryList");
    const entries = data.entries || [];
    if (entries.length === 0) {
      list.innerHTML = `<div class="muted">暂无历史触觉抓取经验记录。</div>`;
    } else {
      list.innerHTML = entries
        .map(
          (m) => `
          <div class="mem-item">
            <div><b>${escapeHtml(m.target_name)}</b> (${escapeHtml(m.material)}) · <span class="mono">${m.timestamp}</span></div>
            <div class="mono small" style="margin-top:4px;color:#93c5fd">
              ${m.initial_preset} → ${m.final_preset} | ok=${m.success} | F=${Math.round(m.final_force)} | peak=${Math.round(
            m.peak_taxel
          )} | stiff=${m.measured_stiffness_class}${
            m.measured_weight_n ? ` | W=${Number(m.measured_weight_n).toFixed(2)}N` : ""
          }${m.buckling_detected ? " | buckled" : ""} | slipped=${m.slipped} | esc=${m.escalations}
            </div>
          </div>`
        )
        .join("");
    }
    $("memoryModal").classList.remove("hidden");
  }

  $("btnMemory").addEventListener("click", openMemoryModal);
  $("btnCloseMemory").addEventListener("click", () => $("memoryModal").classList.add("hidden"));
  $("btnClearMemory").addEventListener("click", async () => {
    const ok = await askInPageConfirm("清空经验记忆", "确认清空全部历史触觉抓取经验记录？");
    if (!ok) return;
    await postJson("/api/memory/clear");
    showToast("经验记忆已清空");
    openMemoryModal();
    pollState();
  });

  // Start fast lightweight telemetry polling (5 Hz)
  pollState();
  setInterval(pollState, 250);
})();
