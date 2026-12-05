(() => {
  const turnCounter = document.getElementById("turn-counter");
  const hintCounter = document.getElementById("hint-counter");
  const clarificationCounter = document.getElementById("clarification-counter");
  const arrayVisual = document.getElementById("array-visual");
  const arrayRaw = document.getElementById("array-raw");
  const targetValue = document.getElementById("target-value");
  const conceptList = document.getElementById("concept-list");

  const diagramVisual = document.getElementById("diagram-visual");
  const diagramCaption = document.getElementById("diagram-caption");
  const diagramSpan = document.getElementById("diagram-span");
  const replayDiagramBtn = document.getElementById("replay-diagram-btn");

  const chatMessages = document.getElementById("chat-messages");
  const chatForm = document.getElementById("chat-form");
  const messageInput = document.getElementById("message-input");
  const sendBtn = document.getElementById("send-btn");
  const showSolutionBtn = document.getElementById("show-solution-btn");

  const fallbackBanner = document.getElementById("fallback-banner");
  const fallbackText = document.getElementById("fallback-text");

  const summaryCard = document.getElementById("summary-card");
  const summaryBadge = document.getElementById("summary-badge");
  const summaryExplanation = document.getElementById("summary-explanation");
  const summaryNextStep = document.getElementById("summary-next-step");
  const newRunBtn = document.getElementById("new-run-btn");

  let currentState = null;
  let currentArray = [3, 8, 12, 17, 23, 31, 38, 42, 56];
  let isBusy = false;
  let animationTimers = [];
  let lastAnimateSequence = null;
  let typingNode = null;

  const ACTION_LABELS = {
    ready: "🎯 Tutor Ready",
    hint: "💡 Socratic Hint",
    clarifying_question: "❓ Clarifying Question",
    summary: "✅ Understanding Summary",
    solution_reveal: "🧩 Reference Solution",
    redirect: "⚠️ Redirect",
  };

  function clearDiagramTimers() {
    animationTimers.forEach((id) => clearTimeout(id));
    animationTimers = [];
  }

  function buildDiagramCells(problemArray) {
    diagramVisual.innerHTML = "";
    problemArray.forEach((value, idx) => {
      const box = document.createElement("div");
      box.className = "diag-cell";
      box.dataset.index = String(idx);
      box.setAttribute("role", "img");
      box.setAttribute("aria-label", `Index ${idx}, value ${value}, not currently marked`);

      const tag = document.createElement("span");
      tag.className = "diag-tag";
      tag.textContent = "";

      const val = document.createElement("span");
      val.className = "diag-val";
      val.textContent = String(value);

      const idxLabel = document.createElement("span");
      idxLabel.className = "diag-idx";
      idxLabel.textContent = String(idx);

      box.appendChild(tag);
      box.appendChild(val);
      box.appendChild(idxLabel);
      diagramVisual.appendChild(box);
    });
  }

  function applyDiagramFrame({ low, high, mid, caption }) {
    const n = currentArray.length;
    const safeLow = Math.max(0, Math.min(n - 1, Number.isInteger(low) ? low : 0));
    const safeHigh = Math.max(safeLow, Math.min(n - 1, Number.isInteger(high) ? high : n - 1));
    const safeMid = Number.isInteger(mid) && mid >= 0 && mid < n ? mid : null;

    diagramCaption.textContent = caption || `Active range: low = ${safeLow}, high = ${safeHigh}`;

    const cells = diagramVisual.querySelectorAll(".diag-cell");
    cells.forEach((cell, idx) => {
      cell.classList.remove("is-discarded", "is-in-range", "is-low", "is-high", "is-mid");
      const tag = cell.querySelector(".diag-tag");
      const tags = [];

      if (idx < safeLow || idx > safeHigh) {
        cell.classList.add("is-discarded");
      } else {
        cell.classList.add("is-in-range");
        if (idx === safeLow) {
          cell.classList.add("is-low");
          tags.push("L");
        }
        if (idx === safeHigh) {
          cell.classList.add("is-high");
          tags.push("H");
        }
      }

      if (safeMid !== null && idx === safeMid) {
        cell.classList.add("is-mid");
        tags.push("M");
      }

      if (tag) {
        tag.textContent = tags.join("·");
      }
      const roleLabel = tags.includes("M") ? "mid" : tags.includes("L") ? "low" : tags.includes("H") ? "high" : (idx < safeLow || idx > safeHigh) ? "discarded" : "in range";
      cell.setAttribute("aria-label", `Index ${idx}, value ${currentArray[idx]}, ${roleLabel}`);
    });

    const leftPct = (safeLow / n) * 100;
    const widthPct = ((safeHigh - safeLow + 1) / n) * 100;
    diagramSpan.style.left = `${leftPct}%`;
    diagramSpan.style.width = `${widthPct}%`;
  }

  function playDiagramSequence(sequence) {
    clearDiagramTimers();
    if (!Array.isArray(sequence) || sequence.length === 0) return;
    lastAnimateSequence = sequence;
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      applyDiagramFrame(sequence[sequence.length - 1]);
      replayDiagramBtn.classList.add("hidden");
      return;
    }
    replayDiagramBtn.classList.remove("hidden");

    sequence.forEach((step, idx) => {
      const timerId = setTimeout(() => {
        applyDiagramFrame(step);
      }, idx * 950);
      animationTimers.push(timerId);
    });
  }

  function updateVisualDiagram(visualState) {
    clearDiagramTimers();
    if (!visualState) {
      lastAnimateSequence = null;
      replayDiagramBtn.classList.add("hidden");
      applyDiagramFrame({
        low: 0,
        high: currentArray.length - 1,
        mid: null,
        caption: `Active range: low = 0, high = ${currentArray.length - 1}`,
      });
      return;
    }

    if (Array.isArray(visualState.animate_sequence) && visualState.animate_sequence.length > 0) {
      playDiagramSequence(visualState.animate_sequence);
    } else {
      lastAnimateSequence = null;
      replayDiagramBtn.classList.add("hidden");
      applyDiagramFrame(visualState);
    }
  }

  function renderProblemAndConcept(conceptCard, problem) {
    currentArray = problem.array.slice();
    targetValue.textContent = String(problem.target);
    arrayRaw.textContent = JSON.stringify(problem.array);

    arrayVisual.innerHTML = "";
    problem.array.forEach((value, idx) => {
      const cell = document.createElement("div");
      cell.className = "array-cell";
      cell.setAttribute("role", "img");
      cell.setAttribute("aria-label", `Index ${idx}, value ${value}`);

      const indexSpan = document.createElement("span");
      indexSpan.className = "array-index";
      indexSpan.textContent = `idx ${idx}`;

      const valSpan = document.createElement("span");
      valSpan.className = "array-val";
      valSpan.textContent = String(value);

      cell.appendChild(indexSpan);
      cell.appendChild(valSpan);
      arrayVisual.appendChild(cell);
    });

    buildDiagramCells(problem.array);
    updateVisualDiagram(null);

    conceptList.innerHTML = "";
    conceptCard.forEach((line) => {
      const li = document.createElement("li");
      li.textContent = line;
      conceptList.appendChild(li);
    });
  }

  function appendMessage(role, text, metaLabel, actionType = "") {
    const wrapper = document.createElement("div");
    const typeClass = actionType ? ` msg-type-${actionType}` : "";
    wrapper.className = `msg ${role}${typeClass}`;

    const meta = document.createElement("div");
    meta.className = "msg-meta";
    meta.textContent = metaLabel;

    const body = document.createElement("div");
    body.textContent = text;

    wrapper.appendChild(meta);
    wrapper.appendChild(body);
    chatMessages.appendChild(wrapper);
    chatMessages.scrollTop = chatMessages.scrollHeight;
  }

  function showTypingIndicator() {
    removeTypingIndicator();
    const wrapper = document.createElement("div");
    wrapper.className = "msg tutor msg-typing";
    wrapper.setAttribute("aria-label", "Tutor is thinking");

    const meta = document.createElement("div");
    meta.className = "msg-meta";
    meta.textContent = "⏳ Tutor Thinking";

    const dots = document.createElement("div");
    dots.className = "typing-dots";
    dots.innerHTML = "<span></span><span></span><span></span>";

    wrapper.appendChild(meta);
    wrapper.appendChild(dots);
    chatMessages.appendChild(wrapper);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    typingNode = wrapper;
  }

  function removeTypingIndicator() {
    if (typingNode && typingNode.parentNode) {
      typingNode.parentNode.removeChild(typingNode);
    }
    typingNode = null;
  }

  function updateCounters(state) {
    currentState = state;
    turnCounter.textContent = `Turn: ${state.turn_count} / ${state.max_turns}`;
    hintCounter.textContent = `Hints: ${state.hint_count} / ${state.max_hints}`;
    clarificationCounter.textContent = `Clarification: ${state.clarification_used ? 1 : 0} / ${state.max_clarifications}`;

    const locked = isBusy || Boolean(state.run_ended);
    messageInput.disabled = Boolean(state.run_ended);
    sendBtn.disabled = locked;
    showSolutionBtn.disabled = locked;
    sendBtn.textContent = isBusy ? "Thinking..." : "Send";
  }

  function hideFallback() {
    fallbackBanner.classList.add("hidden");
  }

  function showFallback(message) {
    fallbackText.textContent = message || "AI temporarily unavailable, try again.";
    fallbackBanner.classList.remove("hidden");
  }

  function renderSummaryIfEnded(state, tutorResponse) {
    if (!state.run_ended) {
      summaryCard.classList.add("hidden");
      return;
    }

    const label = state.understanding_label || "Getting Started";
    summaryBadge.textContent = label;
    summaryBadge.className = "understanding-badge";

    if (label === "Demonstrated Understanding") {
      summaryBadge.classList.add("badge-demonstrated");
      summaryExplanation.textContent =
        "Earned because you traced the Binary Search accurately without using any hints.";
    } else if (label === "Developing") {
      summaryBadge.classList.add("badge-developing");
      summaryExplanation.textContent =
        `Earned because you reached the correct trace after ${state.hint_count} hint(s).`;
    } else {
      summaryBadge.classList.add("badge-started");
      summaryExplanation.textContent =
        "Earned because the worked reference solution was revealed for this run.";
    }

    const nextStepText =
      (tutorResponse && tutorResponse.next_step) ||
      state.next_step ||
      "Practice tracing Binary Search step by step with low, high, and mid.";
    summaryNextStep.textContent = nextStepText;
    summaryCard.classList.remove("hidden");
  }

  function setBusy(busy) {
    isBusy = busy;
    if (currentState) {
      updateCounters(currentState);
    } else {
      sendBtn.disabled = busy;
      showSolutionBtn.disabled = busy;
      sendBtn.textContent = busy ? "Thinking..." : "Send";
    }
  }

  function resetChatUI(data) {
    clearDiagramTimers();
    removeTypingIndicator();
    renderProblemAndConcept(data.concept_card, data.practice_problem);
    chatMessages.innerHTML = "";
    hideFallback();
    summaryCard.classList.add("hidden");
    messageInput.value = "";
    updateCounters(data.state);

    appendMessage(
      "tutor",
      "Walk me through how Binary Search finds 31 in the array shown on the left. Include your mid indices, how low/high update, the final index, and how many middle elements are inspected.",
      ACTION_LABELS.ready,
      "ready"
    );
  }

  async function initSession() {
    setBusy(true);
    try {
      const res = await fetch("/api/session", { method: "POST" });
      const data = await res.json();
      resetChatUI(data);
    } catch (_err) {
      showFallback("Fallback: Could not reach backend server. Please refresh.");
    } finally {
      setBusy(false);
    }
  }

  async function submitAttempt(text) {
    if (!currentState || currentState.run_ended || isBusy) return;
    hideFallback();
    setBusy(true);
    showTypingIndicator();

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: currentState.session_id,
          message: text,
        }),
      });
      const data = await res.json();
      removeTypingIndicator();

      if (!res.ok) {
        showFallback(data.error || "Request failed.");
        return;
      }

      if (data.is_fallback) {
        showFallback(data.message);
        updateCounters(data.state);
        return;
      }

      appendMessage("learner", text.trim() ? text : "(empty submission)", "You");
      messageInput.value = "";

      const tr = data.tutor_response;
      const label = ACTION_LABELS[tr.action_type] || "Tutor";
      appendMessage("tutor", tr.message, label, tr.action_type);

      if (tr.visual_state) {
        updateVisualDiagram(tr.visual_state);
      }

      updateCounters(data.state);
      renderSummaryIfEnded(data.state, tr);
    } catch (_err) {
      removeTypingIndicator();
      showFallback("Fallback: AI temporarily unavailable, try again.");
    } finally {
      setBusy(false);
    }
  }

  async function requestSolution() {
    if (!currentState || currentState.run_ended || isBusy) return;
    hideFallback();
    setBusy(true);
    showTypingIndicator();

    try {
      const res = await fetch("/api/show-solution", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: currentState.session_id }),
      });
      const data = await res.json();
      removeTypingIndicator();

      if (!res.ok) {
        showFallback(data.error || "Request failed.");
        return;
      }

      if (data.is_fallback) {
        showFallback(data.message);
        updateCounters(data.state);
        return;
      }

      appendMessage("learner", "Show Solution", "You");
      const tr = data.tutor_response;
      appendMessage(
        "tutor",
        tr.message,
        ACTION_LABELS[tr.action_type] || "🧩 Reference Solution",
        tr.action_type
      );

      if (tr.visual_state) {
        updateVisualDiagram(tr.visual_state);
      }

      updateCounters(data.state);
      renderSummaryIfEnded(data.state, tr);
    } catch (_err) {
      removeTypingIndicator();
      showFallback("Fallback: AI temporarily unavailable, try again.");
    } finally {
      setBusy(false);
    }
  }

  async function startNewRun() {
    if (isBusy) return;
    setBusy(true);
    try {
      const res = await fetch("/api/reset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: currentState ? currentState.session_id : null,
        }),
      });
      const data = await res.json();
      resetChatUI(data);
    } catch (_err) {
      showFallback("Fallback: Could not reset run. Please refresh.");
    } finally {
      setBusy(false);
    }
  }

  chatForm.addEventListener("submit", (event) => {
    event.preventDefault();
    submitAttempt(messageInput.value);
  });

  messageInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submitAttempt(messageInput.value);
    }
  });

  showSolutionBtn.addEventListener("click", requestSolution);
  newRunBtn.addEventListener("click", startNewRun);
  replayDiagramBtn.addEventListener("click", () => {
    if (lastAnimateSequence) {
      playDiagramSequence(lastAnimateSequence);
    }
  });

  initSession();
})();
