/* In-page search: progress/ETA, pagination, OJ filter, view toggles, cluster filter. */
(function () {
  "use strict";

  function $(id) { return document.getElementById(id); }
  var dataNode = $("page-data");
  if (!dataNode) return;
  var PAGE = JSON.parse(dataNode.textContent || "{}");
  var I = window.CPRET_I18N || {};
  var TOKEN_LABEL = I.token_count_label || "Token";
  var VIEW_KEYS = { mmr: 1, dedup: 1, cluster: 1 };

  var form = $("search-form");
  var box = $("query-box");
  var resultsRoot = $("search-results");
  var submitBtn = $("search-submit");
  var inMmr = $("param-mmr");
  var inDedup = $("param-dedup");
  var inCluster = $("param-cluster");
  var inMode = $("param-mode");
  var sampleIn = $("sample-input");
  var sampleOut = $("sample-output");
  var queryWrap = document.querySelector(".query-wrap");

  var searchElapsedTimer = null;
  var searchLoading = false;
  var queryId = PAGE.queryId || null;
  var committedParams = null;
  var URL_DROP = ["q", "count", "input", "output"];

  // ---------- helpers ----------
  function ojBoxes() { return Array.prototype.slice.call(document.querySelectorAll(".oj-checkbox")); }

  function currentMode() { return inMode && inMode.value === "sample" && sampleIn ? "sample" : "text"; }

  function setMode(mode) {
    if (!inMode) return;
    inMode.value = mode === "sample" ? "sample" : "text";
    if (queryWrap) queryWrap.setAttribute("data-mode", inMode.value);
    document.querySelectorAll(".mode-tab[data-mode]").forEach(function (tab) {
      tab.setAttribute("aria-selected", tab.getAttribute("data-mode") === inMode.value ? "true" : "false");
    });
  }

  function buildSearchParams(page) {
    var params = new URLSearchParams();
    var boxes = ojBoxes();
    var allChecked = boxes.length > 0 && boxes.every(function (b) { return b.checked; });
    var sample = currentMode() === "sample";
    new FormData(form).forEach(function (v, k) {
      if (VIEW_KEYS[k] && v === "") return;
      if (k === "oj" && allChecked) return; // server default = all OJs
      if (k === "mode" && !sample) return;
      if (sample ? k === "q" : (k === "input" || k === "output")) return;
      params.append(k, v);
    });
    if (boxes.length && !boxes.some(function (b) { return b.checked; })) params.set("oj", "");
    params.set("page", String(page));
    return params;
  }

  function dropQueryText(params) {
    URL_DROP.forEach(function (k) { params.delete(k); });
  }

  function syncBrowserUrl(params, push) {
    params = new URLSearchParams(params);
    dropQueryText(params);
    if (queryId) params.set("qid", queryId);
    else params.delete("qid");
    var url = PAGE.indexUrl + (params.toString() ? "?" + params.toString() : "");
    if (push) history.pushState({ cpret: 1 }, "", url);
    else history.replaceState({ cpret: 1 }, "", url);
  }

  function formatSeconds(ms) {
    if (ms === null || ms === undefined || Number.isNaN(ms)) return "--";
    return (ms / 1000).toFixed(2);
  }

  function setSearchSubmitDisabled(disabled) {
    if (!submitBtn) return;
    submitBtn.disabled = disabled;
    submitBtn.classList.toggle("is-loading", disabled);
  }

  // ---------- progress ----------
  function showSearchLoading() {
    var wrapper = $("search-progress-wrapper");
    var bar = $("search-progress-bar");
    var elapsedNode = $("search-elapsed-seconds");
    var estimatedNode = $("search-estimated-seconds");
    if (!wrapper || !bar || !elapsedNode || !estimatedNode) return;

    wrapper.classList.remove("is-hidden");
    wrapper.classList.add("is-running");
    bar.setAttribute("aria-busy", "true");
    bar.removeAttribute("aria-valuenow");
    elapsedNode.textContent = "0.00";
    estimatedNode.textContent = "--";

    var begin = Date.now();
    if (searchElapsedTimer) clearInterval(searchElapsedTimer);
    searchElapsedTimer = setInterval(function () {
      elapsedNode.textContent = ((Date.now() - begin) / 1000).toFixed(2);
    }, 100);
  }

  function finishSearchLoading(meta) {
    var wrapper = $("search-progress-wrapper");
    var bar = $("search-progress-bar");
    var elapsedNode = $("search-elapsed-seconds");
    var estimatedNode = $("search-estimated-seconds");
    var tokenNode = $("search-token-count");
    if (searchElapsedTimer) {
      clearInterval(searchElapsedTimer);
      searchElapsedTimer = null;
    }
    if (!wrapper || !bar || !elapsedNode || !estimatedNode) return;

    wrapper.classList.remove("is-running");
    bar.setAttribute("aria-busy", "false");
    bar.setAttribute("aria-valuenow", "100");

    if (meta) {
      elapsedNode.textContent = formatSeconds(meta.elapsed);
      estimatedNode.textContent = formatSeconds(meta.estimated_ms);
      if (tokenNode && meta.query_token_count !== undefined) {
        tokenNode.textContent = TOKEN_LABEL + ": " + meta.query_token_count;
      }
    }
  }

  function hideSearchProgress() {
    var wrapper = $("search-progress-wrapper");
    if (searchElapsedTimer) {
      clearInterval(searchElapsedTimer);
      searchElapsedTimer = null;
    }
    if (wrapper) wrapper.classList.add("is-hidden");
  }

  function prefetchEta(query) {
    return fetch(PAGE.etaUrl, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ q: query })
    })
      .then(function (resp) { return resp.ok ? resp.json() : null; })
      .then(function (data) {
        if (!data) return;
        var tokenNode = $("search-token-count");
        var estimatedNode = $("search-estimated-seconds");
        if (tokenNode && data.token_count !== undefined) tokenNode.textContent = TOKEN_LABEL + ": " + data.token_count;
        if (estimatedNode && searchLoading) estimatedNode.textContent = formatSeconds(data.estimated_ms);
      })
      .catch(function () { /* optional hint only */ });
  }

  // ---------- insights bridge ----------
  function problemLink(pid) {
    var base = String(PAGE.problemUrl || "/p/0").replace(/0$/, String(pid));
    var p = new URLSearchParams(committedParams || "");
    dropQueryText(p);
    p.set("lang", PAGE.lang || "zh");
    if (queryId) p.set("qid", queryId);
    return base + "?" + p.toString();
  }

  function renderInsights(ins, params) {
    if (!window.CPRetInsights) return;
    window.CPRetInsights.render(ins, params, {
      onCluster: function (cid) {
        inCluster.value = (cid === null || cid === undefined) ? "" : String(cid);
        rerun(1, { count: false, push: false });
      },
      linkFor: problemLink
    });
  }

  function applyParams(params) {
    if (!params) return;
    inMmr.value = params.mmr ? "1" : "";
    inDedup.value = params.dedup ? "" : "0";
    inCluster.value = (params.cluster === null || params.cluster === undefined) ? "" : String(params.cluster);
  }

  function showError(message) {
    var errorNode = $("search-error");
    if (!errorNode) return;
    errorNode.textContent = message;
    errorNode.classList.remove("is-hidden");
  }

  function errorMessage(status, code) {
    var en = PAGE.lang === "en";
    if (code === "sample_index_loading") return I.sample_loading || "Sample index is loading.";
    if (code === "sample_index_unavailable") return I.sample_unavailable || "Sample search is unavailable.";
    if (code === "sample_too_long") return I.sample_too_long || "Sample is too long.";
    if (status === 413) return en ? "Query is too large. Please shorten it." : "查询过大，请缩短后重试。";
    return en ? "Search failed. Your query is preserved; please retry." : "搜索失败，查询已保留，请重试。";
  }

  // ---------- main search ----------
  function runSearch(page, opts) {
    opts = opts || {};
    var count = opts.count !== false;
    var push = opts.push !== false;
    var sample = currentMode() === "sample";
    if (searchLoading) return;
    var query = "";
    if (sample) {
      var maxChars = Number(sampleIn.getAttribute("maxlength")) || 20000;
      if (!sampleIn.value.trim() && !sampleOut.value.trim()) {
        if (count) showError(I.sample_need_input || "Please enter a sample.");
        return;
      }
      if (sampleIn.value.length > maxChars || sampleOut.value.length > maxChars) {
        showError(I.sample_too_long || "Sample is too long.");
        return;
      }
    } else {
      query = (box.value || "").trim();
      if (!query) return;
    }

    var params = buildSearchParams(page);
    var reqParams = new URLSearchParams(params);
    if (!count) reqParams.set("count", "0");
    if (queryId) reqParams.set("qid", queryId);
    var body = {};
    reqParams.forEach(function (value, key) {
      if (key === "oj") {
        if (!body.oj) body.oj = [];
        body.oj.push(value);
      } else body[key] = value;
    });
    var errorNode = $("search-error");
    if (errorNode) errorNode.classList.add("is-hidden");

    searchLoading = true;
    setSearchSubmitDisabled(true);
    if (sample) {
      hideSearchProgress();
    } else {
      showSearchLoading();
      if (count) prefetchEta(query);
    }

    fetch(PAGE.searchApi, {
      method: "POST",
      headers: { "Accept": "application/json", "Content-Type": "application/json" },
      body: JSON.stringify(body)
    })
      .then(function (resp) {
        if (resp.ok) return resp.json();
        return resp.json().catch(function () { return {}; }).then(function (data) {
          var err = new Error(String(resp.status));
          err.status = resp.status;
          err.code = data && data.error;
          throw err;
        });
      })
      .then(function (data) {
        if (resultsRoot) resultsRoot.innerHTML = data.html || "";
        queryId = data.query_id;
        applyParams(data.params);
        params.set("mmr", data.params.mmr ? "1" : "0");
        params.set("dedup", data.params.dedup ? "1" : "0");
        if (data.params.cluster === null) params.delete("cluster");
        else params.set("cluster", String(data.params.cluster));
        dropQueryText(params);
        committedParams = new URLSearchParams(params);
        renderInsights(data.insights, data.params);
        if (data.mode === "sample") hideSearchProgress();
        else finishSearchLoading(data);
        syncBrowserUrl(committedParams, push);
        if (opts.scroll && resultsRoot) resultsRoot.scrollIntoView({ behavior: "smooth", block: "start" });
      })
      .catch(function (error) {
        hideSearchProgress();
        showError(errorMessage(error.status, error.code));
      })
      .finally(function () {
        searchLoading = false;
        setSearchSubmitDisabled(false);
      });
  }

  // ---------- OJ filter ----------
  function updateOjCount() {
    var node = $("oj-count");
    if (!node) return;
    var boxes = ojBoxes();
    var n = boxes.filter(function (b) { return b.checked; }).length;
    node.textContent = (I.selected_count || "{n}/{total}").replace("{n}", n).replace("{total}", boxes.length);
  }
  function setAllOJs(checked) {
    ojBoxes().forEach(function (b) { b.checked = checked; });
    updateOjCount();
  }

  // ---------- events ----------
  if (form) {
    form.addEventListener("submit", function (e) {
      e.preventDefault();
      inCluster.value = ""; // clusters change with a new query
      runSearch(1);
    });
  }

  function submitOnCtrlEnter(e) {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      if (form.requestSubmit) form.requestSubmit();
      else form.dispatchEvent(new Event("submit", { cancelable: true }));
    }
  }
  [box, sampleIn, sampleOut].forEach(function (node) {
    if (node) node.addEventListener("keydown", submitOnCtrlEnter);
  });

  document.querySelectorAll(".mode-tab[data-mode]").forEach(function (tab) {
    tab.addEventListener("click", function () {
      setMode(tab.getAttribute("data-mode"));
      var target = currentMode() === "sample" ? sampleIn : box;
      if (target) target.focus();
    });
  });

  document.querySelectorAll("[data-sample-example]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var ex = (PAGE.sampleExamples || [])[Number(btn.getAttribute("data-sample-example"))] || {};
      if (sampleIn) sampleIn.value = ex.input || "";
      if (sampleOut) sampleOut.value = ex.output || "";
      if (sampleIn) sampleIn.focus();
    });
  });

  // Paging / toggles refer to the results on screen, so go back to the mode that produced them.
  var committedMode = PAGE.hasQuery ? (PAGE.mode || "text") : null;
  function rerun(page, opts) {
    if (committedMode && committedMode !== currentMode()) setMode(committedMode);
    runSearch(page, opts);
  }

  var exampleSelect = $("example-select");
  document.querySelectorAll("[data-example]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var examples = PAGE.templates || [];
      var ex = examples[exampleSelect ? Number(exampleSelect.value) : 0] || {};
      box.value = ex[btn.getAttribute("data-example")] || "";
      box.focus();
      box.setSelectionRange(0, 0);
      box.scrollTop = 0;
    });
  });
  var allBtn = $("oj-all"), noneBtn = $("oj-none");
  if (allBtn) allBtn.addEventListener("click", function () { setAllOJs(true); });
  if (noneBtn) noneBtn.addEventListener("click", function () { setAllOJs(false); });
  ojBoxes().forEach(function (b) { b.addEventListener("change", updateOjCount); });
  updateOjCount();

  if (resultsRoot) {
    resultsRoot.addEventListener("click", function (e) {
      var clear = e.target.closest("[data-clear-cluster]");
      if (clear) {
        e.preventDefault();
        inCluster.value = "";
        rerun(1, { count: false, push: false });
        return;
      }
      var link = e.target.closest("a.page-link[data-page]");
      if (!link) return;
      var item = link.closest(".page-item");
      if (item && item.classList.contains("disabled")) return;
      e.preventDefault();
      var page = parseInt(link.getAttribute("data-page"), 10);
      if (!Number.isFinite(page) || page < 1) return;
      rerun(page, { count: false, scroll: true });
    });

    resultsRoot.addEventListener("change", function (e) {
      var t = e.target;
      if (!t || !t.matches("input[data-toggle]")) return;
      var which = t.getAttribute("data-toggle");
      if (which === "mmr") inMmr.value = t.checked ? "1" : "";
      if (which === "dedup") {
        inDedup.value = t.checked ? "" : "0";
        inCluster.value = ""; // cluster ids may change
      }
      rerun(1, { count: false, push: false });
    });
  }

  window.addEventListener("popstate", function (e) {
    if (e.state && e.state.cpret) window.location.reload();
  });

  // ---------- SSR initial state ----------
  if (PAGE.hasQuery) {
    committedParams = buildSearchParams(PAGE.page || 1);
    committedParams.delete("q");
    syncBrowserUrl(committedParams, false);
    finishSearchLoading(PAGE.meta);
    var wrapper = $("search-progress-wrapper");
    if (wrapper) wrapper.classList.remove("is-hidden");
    renderInsights(PAGE.insights, PAGE.params);
  }
  history.replaceState({ cpret: 1 }, "", window.location.href);
})();
