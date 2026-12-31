(() => {
  const $ = (id) => document.getElementById(id);

  // Views & header
  const statusbar = $("statusbar");
  const taskNameEl = $("task-name");
  const toggleQaBtn = $("toggle-qa-btn");
  const userNameEl = $("user-name");
  const logoutBtn = $("logout-btn");

  const loginView = $("login-view");
  const loginForm = $("login-form");
  const loginError = $("login-error");

  const searchView = $("search-view");
  const searchForm = $("search-form");
  const queryInput = $("query-input");
  const kSelect = $("k-select");
  const historyBar = $("query-history");
  const searchMeta = $("search-meta");
  const resultsGrid = $("results-grid");

  // QA floating panel
  const qaView = $("qa-view");
  const closeQaBtn = $("close-qa-btn");
  const qaForm = $("qa-form");
  const qaAnswer = $("qa-answer");
  const qaSubmitBtn = $("qa-submit-btn");
  const qaSubmitResult = $("qa-submit-result");

  // Lightbox & confirm dialog
  const lightbox = $("lightbox");
  const lightboxImg = $("lightbox-img");
  const lightboxId = $("lightbox-id");
  const lightboxMeta = $("lightbox-meta");
  const submitBtn = $("submit-btn");
  const neighborsBtn = $("neighbors-btn");
  const similarBtn = $("similar-btn");
  const closeLightboxBtn = $("close-lightbox-btn");
  const submitResult = $("submit-result");

  const confirmDialog = $("confirm-dialog");
  const confirmYes = $("confirm-yes");
  const confirmNo = $("confirm-no");

  // State
  let currentTaskGroup = null;
  let currentTaskName = null;
  let currentImageId = null;
  let taskPollTimer = null;
  let countdownTimer = null;
  let taskDeadlineMs = null;
  let qaHiddenByUser = false;
  let queryHistory = [];

  // Search context for submission logging
  let lastQuery = "";
  let lastTranslatedQuery = "";
  let lastSourceMode = "search";
  let lastResults = [];

  const STORAGE_KEY_RESULTS = "castle5000_last_results_v1";
  const STORAGE_KEY_HISTORY = "castle5000_query_history_v1";

  function loadHistory() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY_HISTORY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) queryHistory = parsed.slice(0, 6);
      }
    } catch (_) {}
    renderHistory();
  }

  function saveHistory(q) {
    const clean = (q || "").trim();
    if (!clean) return;
    queryHistory = [clean, ...queryHistory.filter((item) => item !== clean)].slice(0, 6);
    try {
      localStorage.setItem(STORAGE_KEY_HISTORY, JSON.stringify(queryHistory));
    } catch (_) {}
    renderHistory();
  }

  function renderHistory() {
    if (!historyBar) return;
    historyBar.innerHTML = "";
    if (!queryHistory.length) {
      historyBar.hidden = true;
      return;
    }
    historyBar.hidden = false;
    const label = document.createElement("span");
    label.className = "history-label";
    label.textContent = "Gần đây:";
    historyBar.appendChild(label);

    queryHistory.forEach((q) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "history-chip";
      chip.textContent = q;
      chip.addEventListener("click", () => {
        queryInput.value = q;
        runSearch(q);
      });
      historyBar.appendChild(chip);
    });
  }

  function persistResultsState() {
    try {
      sessionStorage.setItem(
        STORAGE_KEY_RESULTS,
        JSON.stringify({
          query: lastQuery,
          translated_query: lastTranslatedQuery,
          source_mode: lastSourceMode,
          results: lastResults,
        })
      );
    } catch (_) {}
  }

  function restoreResultsState() {
    try {
      const raw = sessionStorage.getItem(STORAGE_KEY_RESULTS);
      if (!raw) return;
      const saved = JSON.parse(raw);
      if (saved && Array.isArray(saved.results) && saved.results.length > 0) {
        lastQuery = saved.query || "";
        lastTranslatedQuery = saved.translated_query || "";
        lastSourceMode = "restored";
        lastResults = saved.results;
        if (lastQuery) queryInput.value = lastQuery;
        renderResults(lastResults, null, lastTranslatedQuery);
      }
    } catch (_) {}
  }

  async function apiFetch(url, options = {}) {
    const res = await fetch(url, {
      credentials: "same-origin",
      headers: {
        "Content-Type": "application/json",
        ...(options.headers || {}),
      },
      ...options,
    });

    if (res.status === 401 && url !== "/api/login") {
      showLogin("Phiên đăng nhập đã hết hạn, vui lòng đăng nhập lại.");
      throw new Error("unauthorized");
    }

    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const msg = data.message || `Lỗi máy chủ (${res.status})`;
      throw new Error(msg);
    }
    return data;
  }

  function normalizeTaskGroup(task) {
    if (!task || !task.running) return null;
    const group = (task.task_group || "").toUpperCase().trim();
    const type = (task.task_type || "").toUpperCase().trim();

    if (
      group.startsWith("QA") ||
      group.includes("QA") ||
      type.includes("QA") ||
      type.includes("QUESTION")
    ) {
      return "QA";
    }
    if (
      group.startsWith("KIS") ||
      group.includes("KIS") ||
      type.includes("KNOWN-ITEM") ||
      type.includes("KNOWN_ITEM") ||
      type.includes("KNOWN ITEM") ||
      type === "VISUAL"
    ) {
      return "KIS";
    }
    return group || "KIS";
  }

  function updateTaskUI(task) {
    const newGroup = normalizeTaskGroup(task);
    const newName = task && task.running ? task.name || "Task đang chạy" : null;

    if (newName !== currentTaskName || newGroup !== currentTaskGroup) {
      currentTaskName = newName;
      currentTaskGroup = newGroup;
      qaHiddenByUser = false;
      qaSubmitResult.textContent = "";
      if (task && task.running && typeof task.duration_s === "number") {
        taskDeadlineMs = Date.now() + task.duration_s * 1000;
      } else {
        taskDeadlineMs = null;
      }
    }

    if (!task || !task.running) {
      taskNameEl.textContent = "Chưa có task đang chạy";
      if (toggleQaBtn) toggleQaBtn.hidden = true;
      if (qaView) qaView.hidden = true;
      if (submitBtn) submitBtn.disabled = true;
      return;
    }

    const timeText = formatRemainingTime();
    taskNameEl.textContent = `${currentTaskName} (${currentTaskGroup})${timeText}`;

    const isQA = currentTaskGroup === "QA";
    const isKIS = currentTaskGroup === "KIS";

    if (toggleQaBtn) {
      toggleQaBtn.hidden = !isQA;
    }
    if (qaView) {
      qaView.hidden = !isQA || qaHiddenByUser;
    }
    if (submitBtn) {
      submitBtn.disabled = !isKIS;
      submitBtn.title = isKIS ? "" : "Chỉ nộp ảnh khi task hiện tại là KIS";
    }
  }

  function formatRemainingTime() {
    if (!taskDeadlineMs) return "";
    const remainSec = Math.max(0, Math.floor((taskDeadlineMs - Date.now()) / 1000));
    const m = Math.floor(remainSec / 60);
    const s = remainSec % 60;
    return ` • ~${m}:${String(s).padStart(2, "0")}`;
  }

  async function pollTask() {
    try {
      const task = await apiFetch("/api/task", { method: "GET" });
      updateTaskUI(task);
    } catch (_) {}
  }

  function startPolling() {
    stopPolling();
    pollTask();
    taskPollTimer = setInterval(pollTask, 4000);
    countdownTimer = setInterval(() => {
      if (currentTaskName && currentTaskGroup) {
        taskNameEl.textContent = `${currentTaskName} (${currentTaskGroup})${formatRemainingTime()}`;
      }
    }, 1000);
  }

  function stopPolling() {
    if (taskPollTimer) clearInterval(taskPollTimer);
    if (countdownTimer) clearInterval(countdownTimer);
    taskPollTimer = null;
    countdownTimer = null;
  }

  function showLogin(errorMsg = "") {
    stopPolling();
    statusbar.hidden = true;
    searchView.hidden = true;
    if (qaView) qaView.hidden = true;
    lightbox.hidden = true;
    confirmDialog.hidden = true;
    loginView.hidden = false;

    if (errorMsg) {
      loginError.textContent = errorMsg;
      loginError.hidden = false;
    } else {
      loginError.hidden = true;
    }
  }

  function showApp(user) {
    loginView.hidden = true;
    loginError.hidden = true;
    statusbar.hidden = false;
    searchView.hidden = false;
    userNameEl.textContent = user.username || "";
    loadHistory();
    restoreResultsState();
    startPolling();
  }

  function renderResults(results, tookMs = null, translatedQuery = null) {
    resultsGrid.innerHTML = "";
    const metaParts = [];
    if (translatedQuery) {
      metaParts.push(`Dịch EN: "${translatedQuery}"`);
    }
    metaParts.push(`${results.length} kết quả`);
    if (tookMs !== null) {
      metaParts.push(`${tookMs} ms`);
    }
    searchMeta.textContent = metaParts.join(" • ");

    results.forEach((item, index) => {
      const card = document.createElement("div");
      card.className = "thumb";

      const rankBadge = document.createElement("span");
      rankBadge.className = "thumb-rank";
      rankBadge.textContent = `#${index + 1}`;

      const img = document.createElement("img");
      img.src = item.thumb;
      img.alt = item.id;
      img.loading = "lazy";
      img.addEventListener("click", () => openLightbox(item.id));

      const idLabel = document.createElement("span");
      idLabel.className = "thumb-id";
      idLabel.textContent = `${item.id} (${Number(item.score).toFixed(3)})`;

      card.appendChild(rankBadge);
      card.appendChild(img);
      card.appendChild(idLabel);
      resultsGrid.appendChild(card);
    });
  }

  async function runSearch(query) {
    const k = kSelect ? Number(kSelect.value) || 100 : 100;
    searchMeta.textContent = "Đang tìm kiếm...";
    try {
      const data = await apiFetch("/api/search", {
        method: "POST",
        body: JSON.stringify({ query, k }),
      });
      lastQuery = query;
      lastTranslatedQuery = data.translated_query || "";
      lastSourceMode = "search";
      lastResults = data.results || [];
      saveHistory(query);
      persistResultsState();
      renderResults(lastResults, data.took_ms, lastTranslatedQuery);
    } catch (err) {
      searchMeta.textContent = `Lỗi tìm kiếm: ${err.message}`;
    }
  }

  async function loadNeighbors(imageId) {
    closeLightbox();
    searchMeta.textContent = `Đang tải khung hình liền kề của ${imageId}...`;
    try {
      const data = await apiFetch(`/api/neighbors/${encodeURIComponent(imageId)}?radius=18`, {
        method: "GET",
      });
      lastSourceMode = `neighbors:${imageId}`;
      lastResults = data.results || [];
      persistResultsState();
      renderResults(lastResults, data.took_ms, data.translated_query);
    } catch (err) {
      searchMeta.textContent = `Lỗi tải khung hình liền kề: ${err.message}`;
    }
  }

  async function loadSimilar(imageId) {
    closeLightbox();
    searchMeta.textContent = `Đang tìm ảnh tương tự với ${imageId}...`;
    try {
      const data = await apiFetch(`/api/similar/${encodeURIComponent(imageId)}?k=60`, {
        method: "GET",
      });
      lastSourceMode = `similar:${imageId}`;
      lastResults = data.results || [];
      persistResultsState();
      renderResults(lastResults, data.took_ms, data.translated_query);
    } catch (err) {
      searchMeta.textContent = `Lỗi tìm ảnh tương tự: ${err.message}`;
    }
  }

  async function openLightbox(imageId) {
    currentImageId = imageId;
    submitResult.textContent = "";
    lightboxId.textContent = imageId;
    lightboxMeta.innerHTML = "<p>Đang tải thông tin ảnh...</p>";
    lightboxImg.src = `/images/${encodeURIComponent(imageId)}`;
    lightboxImg.onerror = () => {
      lightboxImg.onerror = null;
      lightboxImg.src = `/thumbs/${encodeURIComponent(imageId)}`;
    };

    const isKIS = currentTaskGroup === "KIS";
    submitBtn.disabled = !isKIS;
    submitBtn.title = isKIS ? "" : "Chỉ nộp ảnh khi task hiện tại là KIS";

    lightbox.hidden = false;

    try {
      const meta = await apiFetch(`/api/metadata/${encodeURIComponent(imageId)}`, {
        method: "GET",
      });
      const classesText =
        meta.classes && meta.classes.length ? meta.classes.join(", ") : "Không có";
      lightboxMeta.innerHTML = `
        <p><strong>Thời điểm:</strong> ${meta.day || ""} • Giờ ${meta.hour || ""} • Frame ${meta.frame || ""}</p>
        <p><strong>Lớp đối tượng:</strong> ${classesText}</p>
        <p><strong>Mô tả:</strong> ${meta.description || "Không có"}</p>
      `;
    } catch (_) {
      lightboxMeta.innerHTML = "<p>Không có metadata bổ sung cho ảnh này.</p>";
    }
  }

  function closeLightbox() {
    lightbox.hidden = true;
    confirmDialog.hidden = true;
    currentImageId = null;
  }

  // Event listeners
  loginForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    loginError.hidden = true;
    const username = $("username").value.trim();
    const password = $("password").value;

    try {
      const user = await apiFetch("/api/login", {
        method: "POST",
        body: JSON.stringify({ username, password }),
      });
      $("password").value = "";
      showApp(user);
    } catch (err) {
      loginError.textContent = err.message;
      loginError.hidden = false;
    }
  });

  logoutBtn.addEventListener("click", async () => {
    try {
      await apiFetch("/api/logout", { method: "POST" });
    } catch (_) {}
    showLogin();
  });

  searchForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const q = queryInput.value.trim();
    if (q) runSearch(q);
  });

  if (toggleQaBtn) {
    toggleQaBtn.addEventListener("click", () => {
      if (!qaView) return;
      qaHiddenByUser = !qaView.hidden;
      qaView.hidden = qaHiddenByUser;
    });
  }

  if (closeQaBtn) {
    closeQaBtn.addEventListener("click", () => {
      qaHiddenByUser = true;
      if (qaView) qaView.hidden = true;
    });
  }

  if (qaForm) {
    qaForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const text = qaAnswer.value.trim();
      if (!text) return;

      qaSubmitBtn.disabled = true;
      qaSubmitResult.textContent = "Đang gửi câu trả lời...";
      qaSubmitResult.style.color = "var(--muted)";

      const topIds = lastResults.slice(0, 10).map((r) => r.id);

      try {
        const res = await apiFetch("/api/submit-text", {
          method: "POST",
          body: JSON.stringify({
            text,
            query: lastQuery,
            translated_query: lastTranslatedQuery,
            top_ids: topIds,
          }),
        });
        const isCorrect = res.verdict === "correct";
        qaSubmitResult.textContent = isCorrect
          ? `Kết quả: ĐÚNG (${res.message})`
          : `Kết quả: ${res.verdict.toUpperCase()} (${res.message})`;
        qaSubmitResult.style.color = isCorrect ? "var(--ok)" : "var(--danger)";
      } catch (err) {
        qaSubmitResult.textContent = `Lỗi nộp bài: ${err.message}`;
        qaSubmitResult.style.color = "var(--danger)";
      } finally {
        qaSubmitBtn.disabled = false;
      }
    });
  }

  submitBtn.addEventListener("click", () => {
    if (!currentImageId || currentTaskGroup !== "KIS") return;
    confirmDialog.hidden = false;
  });

  confirmNo.addEventListener("click", () => {
    confirmDialog.hidden = true;
  });

  confirmYes.addEventListener("click", async () => {
    confirmDialog.hidden = true;
    if (!currentImageId) return;

    const targetId = currentImageId;
    submitBtn.disabled = true;
    submitResult.textContent = "Đang gửi ảnh lên DRES...";
    submitResult.style.color = "var(--muted)";

    const idx = lastResults.findIndex((r) => r.id === targetId);
    const rank = idx >= 0 ? idx + 1 : null;
    const score = idx >= 0 ? lastResults[idx].score : null;
    const topIds = lastResults.slice(0, 10).map((r) => r.id);

    try {
      const res = await apiFetch("/api/submit", {
        method: "POST",
        body: JSON.stringify({
          id: targetId,
          query: lastQuery,
          translated_query: lastTranslatedQuery,
          rank,
          score,
          source_mode: lastSourceMode,
          top_ids: topIds,
        }),
      });

      const isCorrect = res.verdict === "correct";
      const rankLabel = rank ? ` • Hạng #${rank}` : "";
      submitResult.textContent = isCorrect
        ? `Kết quả: ĐÚNG (${res.message})${rankLabel}`
        : `Kết quả: ${res.verdict.toUpperCase()} (${res.message})${rankLabel}`;
      submitResult.style.color = isCorrect ? "var(--ok)" : "var(--danger)";

      document.querySelectorAll("#results-grid img").forEach((imgEl) => {
        if (imgEl.alt === targetId) {
          imgEl.classList.add("submitted");
        }
      });
    } catch (err) {
      submitResult.textContent = `Lỗi nộp bài: ${err.message}`;
      submitResult.style.color = "var(--danger)";
    } finally {
      submitBtn.disabled = currentTaskGroup !== "KIS";
    }
  });

  if (neighborsBtn) {
    neighborsBtn.addEventListener("click", () => {
      if (currentImageId) loadNeighbors(currentImageId);
    });
  }

  if (similarBtn) {
    similarBtn.addEventListener("click", () => {
      if (currentImageId) loadSimilar(currentImageId);
    });
  }

  closeLightboxBtn.addEventListener("click", closeLightbox);

  lightbox.addEventListener("click", (e) => {
    if (e.target === lightbox) closeLightbox();
  });

  document.addEventListener("keydown", (e) => {
    if (lightbox.hidden) return;
    if (e.key === "Escape") {
      if (!confirmDialog.hidden) {
        confirmDialog.hidden = true;
      } else {
        closeLightbox();
      }
      return;
    }
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      const imgs = Array.from(document.querySelectorAll("#results-grid img"));
      const idx = imgs.findIndex((el) => el.alt === currentImageId);
      if (idx === -1) return;
      const nextIdx =
        e.key === "ArrowRight"
          ? Math.min(imgs.length - 1, idx + 1)
          : Math.max(0, idx - 1);
      if (nextIdx !== idx) {
        openLightbox(imgs[nextIdx].alt);
      }
    }
  });

  // Initial session check
  (async () => {
    try {
      const user = await apiFetch("/api/me", { method: "GET" });
      showApp(user);
    } catch (_) {
      showLogin();
    }
  })();
})();