(function () {
  "use strict";
  function $(id) { return document.getElementById(id); }
  var node = $("page-data");
  if (!node) return;
  var PAGE = JSON.parse(node.textContent || "{}");
  if (!PAGE.ocrApi) return;
  var en = PAGE.lang === "en";
  var form = $("search-form"), wrap = document.querySelector(".query-wrap");
  var fileInput = $("ocr-file"), upload = $("ocr-upload"), submit = $("search-submit");
  var status = $("ocr-status"), review = $("ocr-review"), apply = $("ocr-apply");
  var text = $("ocr-text"), input = $("ocr-input"), output = $("ocr-output");
  var query = $("query-box"), sampleIn = $("sample-input"), sampleOut = $("sample-output");
  var busy = false, pending = null, lastTarget = "input", dragDepth = 0;
  var errors = {
    ocr_invalid_image: en ? "Please use one valid PNG, JPG or WebP screenshot." : "请选择一张有效的 PNG、JPG 或 WebP 截图。",
    ocr_image_too_large: en ? "Image too large: up to 8 MB and 12 million pixels." : "图片过大：最多 8 MB、1200 万像素，请裁剪后重试。",
    ocr_busy: en ? "OCR is busy. Please retry shortly." : "截图识别繁忙，请稍后重试。",
    ocr_timeout: en ? "OCR timed out. Please crop the image and retry." : "识别超时，请裁剪截图后重试。",
    ocr_empty: en ? "No text detected. Please try a clearer screenshot." : "未识别到文字，请换用更清晰的截图。",
    ocr_unavailable: en ? "OCR is unavailable. You can still paste text to search." : "截图识别暂不可用，仍可粘贴文字搜索。",
    ocr_forbidden: en ? "Please refresh the page and retry." : "请刷新页面后重试。",
    sample_too_long: en ? "Recognised sample is too long. Please crop the image." : "识别出的样例过长，请裁剪截图。"
  };
  function message(value, error) {
    status.textContent = value;
    status.classList.toggle("is-error", !!error);
  }
  function mode() { return $("param-mode").value === "sample" && sampleIn ? "sample" : "text"; }
  function resetReview() {
    pending = null;
    review.classList.add("is-hidden");
    text.value = "";
    if (input) input.value = "";
    if (output) output.value = "";
  }
  function recognise(file) {
    if (busy || submit.disabled) return;
    if (!file || (file.type && !/^image\/(png|jpeg|webp)$/.test(file.type))) {
      message(errors.ocr_invalid_image, true);
      return;
    }
    if (file.size > PAGE.ocrMaxBytes) {
      message(errors.ocr_image_too_large, true);
      return;
    }
    resetReview();
    var requestedMode = mode(), target = lastTarget;
    var body = new FormData();
    body.append("image", file, "screenshot");
    body.append("mode", requestedMode);
    busy = true;
    form.dataset.ocrBusy = "true";
    upload.disabled = submit.disabled = apply.disabled = true;
    wrap.setAttribute("aria-busy", "true");
    message(en ? "Reading screenshot… First use may take longer." : "正在识别截图…首次加载模型可能较慢。", false);
    var controller = new AbortController();
    var timer = setTimeout(function () { controller.abort(); }, PAGE.ocrTimeoutMs);
    fetch(PAGE.ocrApi, {
      method: "POST", headers: { "X-OCR-Token": PAGE.ocrToken, "Accept": "application/json" },
      body: body, signal: controller.signal, credentials: "same-origin"
    }).then(function (response) {
      return response.json().catch(function () { return {}; }).then(function (data) {
        if (!response.ok) {
          var error = new Error("ocr_failed");
          error.code = data.error || (response.status === 413 ? "ocr_image_too_large" : "ocr_failed");
          throw error;
        }
        return data;
      });
    }).then(function (data) {
      if (typeof data.text !== "string") throw new Error("ocr_failed");
      pending = { mode: requestedMode };
      $("ocr-text-field").classList.toggle("is-hidden", requestedMode === "sample");
      if ($("ocr-sample-fields")) $("ocr-sample-fields").classList.toggle("is-hidden", requestedMode !== "sample");
      if (requestedMode === "sample") {
        input.value = data.labelled || target !== "output" ? data.input || "" : "";
        output.value = data.labelled ? data.output || "" : (target === "output" ? data.input || "" : "");
      } else text.value = data.text;
      review.classList.remove("is-hidden");
      message(requestedMode === "sample" && !data.labelled
        ? (en ? "No I/O labels detected. Please check which side the text belongs to." : "未检测到输入／输出标签，请确认文字所属栏位。")
        : (en ? "Text is ready. Review it, then use it in the search fields." : "识别完成，请校对后填入搜索框。"), false);
      (requestedMode === "sample" ? (target === "output" ? output : input) : text).focus();
    }).catch(function (error) {
      resetReview();
      message(errors[error.name === "AbortError" ? "ocr_timeout" : error.code] ||
        (en ? "OCR failed. Your search text has not changed; please retry." : "识别失败，原查询未修改，请重试。"), true);
    }).finally(function () {
      clearTimeout(timer);
      busy = false;
      form.dataset.ocrBusy = "false";
      upload.disabled = submit.disabled = apply.disabled = false;
      wrap.setAttribute("aria-busy", "false");
    });
  }
  function guardSearch(event) {
    if (!busy) return;
    event.preventDefault();
    event.stopImmediatePropagation();
  }
  form.addEventListener("submit", guardSearch, true);
  [$("search-results"), $("insights")].forEach(function (root) {
    if (!root) return;
    root.addEventListener("click", guardSearch, true);
    root.addEventListener("change", guardSearch, true);
  });
  upload.addEventListener("click", function () { if (!busy && !submit.disabled) fileInput.click(); });
  fileInput.addEventListener("change", function () {
    var file = fileInput.files[0];
    fileInput.value = "";
    if (file) recognise(file);
  });
  if (sampleIn) sampleIn.addEventListener("focus", function () { lastTarget = "input"; });
  if (sampleOut) sampleOut.addEventListener("focus", function () { lastTarget = "output"; });
  wrap.addEventListener("paste", function (event) {
    var files = Array.prototype.filter.call(event.clipboardData ? event.clipboardData.items : [], function (item) {
      return item.kind === "file" && item.type.indexOf("image/") === 0;
    });
    if (!files.length) return;
    event.preventDefault();
    if (files.length !== 1) message(errors.ocr_invalid_image, true);
    else recognise(files[0].getAsFile());
  });
  function hasFiles(event) { return event.dataTransfer && Array.prototype.indexOf.call(event.dataTransfer.types, "Files") !== -1; }
  wrap.addEventListener("dragenter", function (event) {
    if (!hasFiles(event)) return;
    event.preventDefault();
    dragDepth++;
    wrap.classList.add("is-dragover");
  });
  wrap.addEventListener("dragover", function (event) { if (hasFiles(event)) event.preventDefault(); });
  wrap.addEventListener("dragleave", function (event) {
    if (!hasFiles(event)) return;
    dragDepth = Math.max(0, dragDepth - 1);
    if (!dragDepth) wrap.classList.remove("is-dragover");
  });
  wrap.addEventListener("drop", function (event) {
    if (!hasFiles(event)) return;
    event.preventDefault();
    dragDepth = 0;
    wrap.classList.remove("is-dragover");
    if (event.dataTransfer.files.length !== 1) message(errors.ocr_invalid_image, true);
    else recognise(event.dataTransfer.files[0]);
  });
  $("ocr-cancel").addEventListener("click", function () { resetReview(); message("", false); });
  apply.addEventListener("click", function () {
    if (!pending || busy || submit.disabled) return;
    var replacements = pending.mode === "sample" ? [[sampleIn, input.value], [sampleOut, output.value]] : [[query, text.value]];
    replacements = replacements.filter(function (pair) { return pair[1].trim(); });
    if (!replacements.length) { message(errors.ocr_empty, true); return; }
    if (replacements.some(function (pair) { return pair[0].maxLength > 0 && pair[1].length > pair[0].maxLength; })) {
      message(errors.sample_too_long, true);
      return;
    }
    if (replacements.some(function (pair) { return pair[0].value.trim() && pair[0].value !== pair[1]; }) &&
        !window.confirm(en ? "Replace the existing text in these search fields?" : "是否替换对应搜索框中已有的文字？")) return;
    var tab = document.querySelector('.mode-tab[data-mode="' + pending.mode + '"]');
    if (tab) tab.click();
    replacements.forEach(function (pair) {
      pair[0].value = pair[1];
      pair[0].dispatchEvent(new Event("input", { bubbles: true }));
    });
    replacements[0][0].focus();
    resetReview();
    message(en ? "Text filled in. Check it and click Search when ready." : "已填入搜索框，确认无误后点击搜索。", false);
  });
})();
