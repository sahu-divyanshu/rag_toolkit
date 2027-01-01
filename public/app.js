"use strict";
(() => {
  const $ = (id) => document.getElementById(id);

  // ---------------------------------------------------------------- DOM helpers
  // Everything dynamic is built with textContent / text nodes, never innerHTML,
  // so text coming back from the model or the API cannot inject markup.
  function h(tag, props, ...kids) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(props || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class") el.className = v;
      // CSSOM assignment is allowed under a strict CSP; setAttribute("style", ...) is not.
      else if (k === "style") el.style.cssText = v;
      else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? "" : v);
    }
    for (const kid of kids.flat()) {
      if (kid === null || kid === undefined || kid === false) continue;
      el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
    }
    return el;
  }

  // Static icon paths only (no data flows into these strings).
  const ICONS = {
    check: '<circle cx="12" cy="12" r="10"/><path d="m8 12 3 3 5-6"/>',
    warn: '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4M12 17h.01"/>',
    error: '<circle cx="12" cy="12" r="10"/><path d="m15 9-6 6M9 9l6 6"/>',
    info: '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>',
    skip: '<circle cx="12" cy="12" r="10"/><path d="M8 12h8"/>',
    file: '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/>',
  };
  function icon(name, cls) {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "2");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    svg.setAttribute("aria-hidden", "true");
    if (cls) svg.setAttribute("class", cls);
    svg.innerHTML = ICONS[name];
    return svg;
  }

  // ---------------------------------------------------------------- visitor's own key
  // Kept in sessionStorage: survives a reload of this tab, gone when the tab closes.
  // It is only ever sent to this site's own /api/ask and /api/search, in a header.
  const KEY_STORE = "gemini_key";
  let ownKey = null;
  try { ownKey = sessionStorage.getItem(KEY_STORE) || null; } catch { /* storage blocked */ }
  function setOwnKey(value) {
    ownKey = value || null;
    try { ownKey ? sessionStorage.setItem(KEY_STORE, ownKey) : sessionStorage.removeItem(KEY_STORE); } catch { /* ignore */ }
    renderMode();
  }

  // ---------------------------------------------------------------- API
  class ApiError extends Error {
    constructor(info, status) {
      super(info.message);
      this.code = info.code;
      this.errorId = info.error_id || null;
      this.status = status;
    }
  }
  async function api(path, body) {
    let res;
    try {
      const headers = { "Content-Type": "application/json" };
      if (ownKey && body) headers["X-Gemini-Key"] = ownKey; // POST calls only: the ones that use Gemini
      res = await fetch(path, body ? { method: "POST", headers, body: JSON.stringify(body) } : undefined);
    } catch {
      throw new ApiError({ code: "network", message: "Couldn't reach the server. Check your connection and try again." }, 0);
    }
    let data = null;
    try { data = await res.json(); } catch { /* non-JSON platform error page */ }
    if (!res.ok) {
      throw new ApiError(
        (data && data.error) || { code: "http_" + res.status, message: "The server returned an unexpected error (" + res.status + ")." },
        res.status,
      );
    }
    return data;
  }

  // ---------------------------------------------------------------- theme
  const themeBtn = $("theme-toggle");
  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    themeBtn.setAttribute("aria-pressed", String(theme === "dark"));
  }
  let storedTheme = null;
  try { storedTheme = localStorage.getItem("theme"); } catch { /* storage blocked */ }
  applyTheme(storedTheme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
  themeBtn.addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    applyTheme(next);
    try { localStorage.setItem("theme", next); } catch { /* ignore */ }
  });

  // ---------------------------------------------------------------- tabs
  const tabs = [$("tab-ask"), $("tab-lab")];
  function selectTab(tab) {
    for (const t of tabs) {
      const on = t === tab;
      t.setAttribute("aria-selected", String(on));
      t.tabIndex = on ? 0 : -1;
      $(t.getAttribute("aria-controls")).hidden = !on;
    }
  }
  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => selectTab(tab));
    tab.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      const next = tabs[(i + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
      selectTab(next);
      next.focus();
    });
  });

  // ---------------------------------------------------------------- shared renderers
  let status = null;
  const STOP = new Set("a an the is are was were be been being of in on at to for with by from about what which who whom this that these those and or but if do does did how why when where can could will would should i you it my me".split(" "));

  function queryTerms(q) {
    return new Set((q.toLowerCase().match(/[a-z0-9]+/g) || []).filter((t) => !STOP.has(t)));
  }
  function highlighted(text, query) {
    const terms = queryTerms(query);
    const frag = document.createDocumentFragment();
    for (const part of text.split(/([a-z0-9]+)/gi)) {
      if (!part) continue;
      frag.append(terms.has(part.toLowerCase()) ? h("mark", {}, part) : document.createTextNode(part));
    }
    return frag;
  }
  function scoreBar(value, max) {
    const pct = max > 0 ? Math.max(0, Math.min(1, value / max)) * 100 : 0;
    return h("span", { class: "score" },
      h("span", { class: "score__track", "aria-hidden": "true" },
        h("span", { class: "score__fill", style: "width:" + pct.toFixed(0) + "%" })),
      h("span", {}, value.toFixed(3)));
  }
  function passageCard(p, query, max, rank) {
    return h("li", { class: "passage" },
      h("div", { class: "passage__head" },
        rank ? h("span", { class: "rank" }, "#" + rank) : null,
        h("span", { class: "tag tag--id" }, p.doc_id),
        h("span", { class: "tag" }, p.chunk_id),
        scoreBar(p.score, max)),
      h("p", { class: "passage__text" }, highlighted(p.text, query)));
  }

  function setBusy(box, busy) { box.setAttribute("aria-busy", String(busy)); }
  function skeleton(label) {
    return h("div", { class: "result" },
      h("p", { class: "muted" }, label),
      h("div", { class: "skeleton skeleton--block" }),
      h("div", { class: "skeleton skeleton--line", style: "width:70%" }),
      h("div", { class: "skeleton skeleton--line", style: "width:55%" }));
  }
  function emptyState(title, text) {
    return h("div", { class: "state" }, icon("file", "verdict__icon"), h("h3", {}, title), h("p", {}, text));
  }
  function errorState(err, retry, useOwnKey) {
    return h("div", { class: "verdict verdict--error", role: "alert" },
      icon("error", "verdict__icon"),
      h("div", { class: "verdict__body" },
        h("p", { class: "verdict__label" }, "That didn't work"),
        h("p", {}, err.message || "Something went wrong."),
        err.errorId ? h("p", { class: "small muted" }, "Error ID: ", h("span", { class: "mono" }, err.errorId)) : null,
        (retry || useOwnKey) ? h("div", { class: "actions" },
          useOwnKey ? h("button", { class: "btn btn--primary", type: "button", onclick: useOwnKey }, "Use my own key") : null,
          retry ? h("button", { class: "btn", type: "button", onclick: retry }, "Try again") : null) : null));
  }

  // When the shared free credits are gone, offer the visitor's own key instead of a dead end.
  const SHARED_LIMIT_CODES = new Set(["quota", "upstream_rejected"]);
  const OWN_KEY_PROBLEMS = new Set(["byo_quota", "byo_rejected", "invalid_key"]);
  function handleFailure(box, err, retry) {
    const ownKeyProblem = OWN_KEY_PROBLEMS.has(err.code);
    const offer = !!(status && status.byo_key) && ((!ownKey && SHARED_LIMIT_CODES.has(err.code)) || ownKeyProblem);
    if (offer && ownKeyProblem && err.code !== "byo_quota") setOwnKey(null); // a rejected key shouldn't be reused
    const prompt = () => openKeyDialog({
      reason: ownKeyProblem ? err.message : "This demo's free Gemini quota is used up for now. Free keys also have a per-minute limit, so it may return within a minute. You can wait and retry, or paste your own key to keep going.",
      error: ownKeyProblem ? err.message : null,
      retry,
    });
    box.replaceChildren(errorState(err, retry, offer ? prompt : null));
    if (offer) prompt();
  }

  // Runs `work` with a loading state that keeps a previous result visible (faded)
  // instead of blanking it, and always leaves the region in a consistent state.
  async function withLoading(box, button, label, work) {
    const hadResult = box.children.length > 0 && !box.querySelector(".state, .verdict--error");
    setBusy(box, true);
    button.disabled = true;
    if (hadResult) box.classList.add("is-refreshing");
    else box.replaceChildren(skeleton(label));
    try { return await work(); }
    finally { box.classList.remove("is-refreshing"); setBusy(box, false); button.disabled = false; }
  }

  // ---------------------------------------------------------------- ASK
  const REASONS = {
    low_retrieval_confidence: "None of the documents matched closely enough, so the system declined to guess.",
    no_relevant_passages: "The closest passages don't contain the answer, so the model declined to answer.",
    unverified_claim: "The draft answer contained a claim the passages don't support, so it was withheld.",
    no_documents_match_filters: "No documents match the selected filters. Try clearing them.",
  };
  const GATES = [
    { name: "Confidence gate", desc: () => "Best passage must score at least " + (status ? status.confidence_threshold : "0.4") },
    { name: "Context gate", desc: () => "The model must find the answer in the passages" },
    { name: "Claim-check gate", desc: () => "Every claim in the answer must be backed by the passages" },
  ];
  function gateStates(r) {
    if (!r.refused) return ["pass", "pass", "pass"];
    switch (r.refusal_reason) {
      case "low_retrieval_confidence": return ["fail", "skipped", "skipped"];
      case "no_relevant_passages": return ["pass", "fail", "skipped"];
      case "unverified_claim": return ["pass", "pass", "fail"];
      default: return ["skipped", "skipped", "skipped"];
    }
  }
  const GATE_WORDS = { pass: "Passed", fail: "Blocked here", skipped: "Not reached" };
  const GATE_ICONS = { pass: "check", fail: "warn", skipped: "skip" };

  function renderAsk(r) {
    const box = $("ask-result");
    const demo = status && status.mode === "demo";
    const verdict = r.refused
      ? h("div", { class: "verdict verdict--refused" },
          icon("warn", "verdict__icon"),
          h("div", { class: "verdict__body" },
            h("p", { class: "verdict__label" }, "Declined to answer"),
            h("p", { class: "verdict__text" }, REASONS[r.refusal_reason] || "The system could not produce a grounded answer."),
            r.refusal_reason === "low_retrieval_confidence" && status && /lexical/.test(status.reranker || "")
              ? h("p", { class: "small muted" }, "Tip: this demo's reranker scores shared words, not meaning, so a paraphrase can be refused. Try wording the question with terms from the documents, or compare the rankings in the Retrieval lab.")
              : null,
            r.failed_claim ? h("p", { class: "small" }, "Unsupported claim: “" + r.failed_claim + "”") : null,
            r.reasoning ? h("p", { class: "small muted" }, r.reasoning) : null))
      : h("div", { class: "verdict verdict--ok" },
          icon("check", "verdict__icon"),
          h("div", { class: "verdict__body" },
            h("p", { class: "verdict__label" }, "Answer, checked against the passages below"),
            h("p", { class: "verdict__text" }, r.answer),
            demo ? h("p", { class: "small muted" }, "Placeholder text: demo mode has no language model.") : null));

    const states = gateStates(r);
    const gates = h("ol", { class: "gates", "aria-label": "Safety gates" },
      GATES.map((g, i) => h("li", { class: "gate", "data-state": states[i] },
        h("p", { class: "gate__name" }, icon(GATE_ICONS[states[i]], "gate__mark"), g.name, " · ", GATE_WORDS[states[i]]),
        h("p", { class: "gate__desc" }, g.desc()))));

    const filterText = r.filters && Object.keys(r.filters).length
      ? " · filters: " + Object.entries(r.filters).map(([k, v]) => k + "=" + [].concat(v).join(",")).join(", ")
      : "";

    const nodes = [
      verdict,
      h("p", { class: "small muted" }, r.elapsed_ms + " ms" + filterText),
      h("div", { class: "result" }, h("h3", { class: "panel__title" }, "Safety gates"), gates),
    ];
    if (!r.refused && r.passages.length) {
      nodes.push(h("div", { class: "result" },
        h("h3", { class: "panel__title" }, "Passages the model saw"),
        h("p", { class: "small muted" }, "The top " + r.passages.length + " after reranking, best first. Highlighted words also appear in your question."),
        h("ul", { class: "list" }, r.passages.map((p, i) => passageCard(p, r.query, 1, i + 1)))));
    }
    box.replaceChildren(...nodes);
  }

  const askForm = $("ask-form");
  const askInput = $("ask-question");
  function fieldError(input, hintId, message) {
    const hint = $(hintId);
    if (!hint.dataset.original) hint.dataset.original = hint.textContent;
    if (message) {
      input.setAttribute("aria-invalid", "true");
      hint.className = "field__hint field__hint--error";
      hint.textContent = message;
    } else {
      input.removeAttribute("aria-invalid");
      hint.className = "field__hint";
      hint.textContent = hint.dataset.original;
    }
  }
  askInput.addEventListener("input", () => fieldError(askInput, "ask-hint", null));

  async function runAsk() {
    const question = askInput.value.trim();
    if (question.length < 3) { fieldError(askInput, "ask-hint", "Enter at least 3 characters."); askInput.focus(); return; }
    fieldError(askInput, "ask-hint", null);
    const box = $("ask-result");
    const body = { question, quarter: $("ask-quarter").value || null, tag: $("ask-tag").value || null };
    try {
      const result = await withLoading(box, $("ask-submit"), "Searching the documents and checking the answer…", () => api("/api/ask", body));
      renderAsk(result);
    } catch (err) {
      handleFailure(box, err, runAsk);
    }
  }
  askForm.addEventListener("submit", (e) => { e.preventDefault(); runAsk(); });

  const ASK_EXAMPLES = [
    { question: "What does error code 1099-MISC mean?" },
    { question: "How do I recover my account if I lost access?" },
    { question: "What was total revenue?", quarter: "Q1-2026" },
    { question: "Why has my consumer group's message processing rate dropped?" },
    { question: "What is the capital of France?", note: "off-topic, should be refused" },
  ];
  $("ask-examples").replaceChildren(...ASK_EXAMPLES.map((ex) => h("button", {
    class: "chip", type: "button",
    onclick: () => {
      askInput.value = ex.question;
      $("ask-quarter").value = ex.quarter || "";
      $("ask-tag").value = "";
      runAsk();
    },
  }, ex.question + (ex.quarter ? " (" + ex.quarter + ")" : "") + (ex.note ? " — " + ex.note : ""))));

  $("ask-result").replaceChildren(emptyState(
    "Ask something the documents can answer",
    "You'll see the answer, the passages it came from, and which safety gate let it through. Off-topic questions should be refused, not guessed."));

  // ---------------------------------------------------------------- RETRIEVAL LAB
  const labInput = $("lab-query");
  labInput.addEventListener("input", () => fieldError(labInput, "lab-hint", null));

  function renderLab(r) {
    const demo = status && status.mode === "demo";
    const cols = [
      { key: "dense", title: "Dense (meaning)", desc: "Finds passages that mean the same thing, even with different words.",
        note: demo ? "Demo mode: embeddings are random placeholders, so this ranking is arbitrary." : null },
      { key: "sparse", title: "Sparse (BM25)", desc: "Matches exact words, like error codes. Passages sharing no word with the query are left out." },
      { key: "fused", title: "Fused (RRF)", desc: "Merges both rankings by rank position, so the scores don't need to be comparable." },
    ];
    const grid = h("div", { class: "lab" }, cols.map((c) => {
      const rows = r[c.key];
      const max = rows.length ? Math.max(...rows.map((p) => p.score)) : 0;
      return h("section", { class: "lab__col", "aria-label": c.title },
        h("h3", {}, c.title),
        h("p", { class: "small muted" }, c.desc),
        c.note ? h("p", { class: "small" }, c.note) : null,
        rows.length
          ? h("ul", { class: "list" }, rows.map((p, i) => passageCard(p, r.query, max, i + 1)))
          : h("p", { class: "small muted" }, "No passages share a word with this query."));
    }));
    $("lab-result").replaceChildren(h("p", { class: "small muted" }, r.elapsed_ms + " ms"), grid);
  }
  async function runLab() {
    const query = labInput.value.trim();
    if (query.length < 2) { fieldError(labInput, "lab-hint", "Enter at least 2 characters."); labInput.focus(); return; }
    fieldError(labInput, "lab-hint", null);
    const box = $("lab-result");
    try {
      const result = await withLoading(box, $("lab-submit"), "Ranking passages…", () => api("/api/search", { query }));
      renderLab(result);
    } catch (err) {
      handleFailure(box, err, runLab);
    }
  }
  $("lab-form").addEventListener("submit", (e) => { e.preventDefault(); runLab(); });

  const LAB_EXAMPLES = ["error 1099-MISC", "I lost access to my login", "revenue growth", "consumer group rebalance"];
  $("lab-examples").replaceChildren(...LAB_EXAMPLES.map((q) => h("button", {
    class: "chip", type: "button", onclick: () => { labInput.value = q; runLab(); },
  }, q)));
  $("lab-result").replaceChildren(emptyState(
    "Compare how the same query ranks",
    "Try a query with an exact code, then one with no shared words. Notice which column finds each."));

  // ---------------------------------------------------------------- knowledge base
  function renderKb(corpus) {
    const items = corpus.documents.map((d) => {
      const dot = d.text.indexOf(". ");
      const title = dot > 0 ? d.text.slice(0, dot) : d.id;
      const body = dot > 0 ? d.text.slice(dot + 2) : d.text;
      const meta = d.metadata;
      return h("li", {}, h("details", {},
        h("summary", {},
          h("span", { class: "kb__title", title }, title),
          h("span", { class: "kb__meta" },
            h("span", { class: "tag tag--id" }, d.id),
            meta.quarter ? h("span", { class: "tag" }, meta.quarter) : null,
            (meta.tags || []).map((t) => h("span", { class: "tag" }, t)),
            h("span", { class: "tag" }, meta.date))),
        h("p", { class: "kb__body" }, body)));
    });
    $("kb-region").replaceChildren(h("ul", { class: "kb" }, items));
    $("kb-sub").textContent = corpus.documents.length + " documents. Everything the system is allowed to know.";

    const quarter = $("ask-quarter"), tag = $("ask-tag");
    corpus.quarters.forEach((q) => quarter.append(h("option", { value: q }, q)));
    corpus.tags.forEach((t) => tag.append(h("option", { value: t }, t)));
  }
  async function loadKb() {
    const region = $("kb-region");
    region.replaceChildren(h("div", { class: "result" },
      [1, 2, 3, 4].map(() => h("div", { class: "skeleton skeleton--block", style: "height:3.5rem" }))));
    try {
      renderKb(await api("/api/corpus"));
    } catch (err) {
      region.replaceChildren(errorState(err, loadKb));
    } finally {
      setBusy(region, false);
    }
  }

  // ---------------------------------------------------------------- own-key dialog
  const keyDialog = $("key-dialog");
  const keyInput = $("key-input");
  let pendingRetry = null;
  const KEY_SHAPE = /^[A-Za-z0-9._~-]{20,200}$/;

  function openKeyDialog({ reason, error, retry }) {
    pendingRetry = retry || null;
    $("key-reason").textContent = reason;
    keyInput.value = "";
    fieldError(keyInput, "key-hint", error);
    if (!keyDialog.open) keyDialog.showModal();
    keyInput.focus();
  }
  $("key-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const value = keyInput.value.trim();
    if (!KEY_SHAPE.test(value)) {
      fieldError(keyInput, "key-hint", "That doesn't look like a Gemini API key. Paste the whole key.");
      keyInput.focus();
      return;
    }
    setOwnKey(value);
    keyInput.value = "";
    const retry = pendingRetry;
    pendingRetry = null;
    keyDialog.close();
    if (retry) retry();
  });
  keyInput.addEventListener("input", () => fieldError(keyInput, "key-hint", null));
  $("key-cancel").addEventListener("click", () => keyDialog.close());
  // Never leave a pasted key sitting in the DOM after the dialog closes (Esc, Cancel or success).
  keyDialog.addEventListener("close", () => { keyInput.value = ""; });
  $("forget-key").addEventListener("click", () => setOwnKey(null));

  // ---------------------------------------------------------------- status + boot
  function renderMode() {
    const badge = $("mode-badge"), text = $("mode-text");
    $("forget-key").hidden = !ownKey;
    if (!status) return;
    if (ownKey && status.byo_key) {
      badge.dataset.mode = "live";
      text.textContent = "Your key \u00B7 Gemini";
    } else {
      badge.dataset.mode = status.mode;
      text.textContent = status.mode === "live" ? "Live \u00B7 Gemini" : "Demo mode";
    }
  }

  async function loadStatus() {
    const badge = $("mode-badge"), text = $("mode-text"), banner = $("banner");
    try {
      status = await api("/api/status");
      renderMode();
      if (status.mode === "demo") {
        banner.replaceChildren(h("div", { class: "banner banner--warn", role: "note" },
          icon("warn"),
          h("p", {}, "Demo mode: no Gemini key is configured on this server. Keyword search (BM25) and the reranker are real, but embeddings and model text are scripted placeholders, so meaning-based results and answers here are not meaningful.")));
      }
    } catch {
      badge.dataset.mode = "error";
      text.textContent = "Server unreachable";
    }
  }

  loadStatus();
  loadKb();
})();
