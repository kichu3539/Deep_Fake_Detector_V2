(() => {
  const fmtPct = (v) => (v === null || v === undefined ? "N/A" : `${(v * 100).toFixed(1)}%`);

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function uploadWithProgress(url, file, onProgress) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      const fd = new FormData();
      fd.append("file", file);

      xhr.open("POST", url, true);
      xhr.withCredentials = true;

      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable && onProgress) {
          onProgress(Math.round((e.loaded / e.total) * 100));
        }
      };

      xhr.onload = () => {
        const parsed = (() => {
          try { return JSON.parse(xhr.responseText); } catch { return {}; }
        })();
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(parsed);
        } else {
          const detail = Array.isArray(parsed.detail)
            ? parsed.detail.map((d) => d.msg).join(" | ")
            : parsed.detail;
          reject(new Error(detail || `Upload failed (${xhr.status})`));
        }
      };
      xhr.onerror = () => reject(new Error("Network error during upload."));
      xhr.send(fd);
    });
  }

  function renderResultSummary(data) {
    const panel = document.getElementById("result-panel");
    if (!panel) return;
    panel.style.display = "block";

    const riskClass = `risk-${(data.risk_level || "indeterminate").toLowerCase()}`;
    document.getElementById("res-class").textContent = (data.classification || "inconclusive")
      .replace(/_/g, " ")
      .toUpperCase();
    document.getElementById("res-risk").textContent = data.risk_level || "Indeterminate";
    document.getElementById("res-risk").className = `value ${riskClass}`;
    document.getElementById("res-ai").textContent = fmtPct(data.ai_score);
    document.getElementById("res-human").textContent = fmtPct(data.human_score);
    document.getElementById("res-conf").textContent = fmtPct(data.model_confidence);
    document.getElementById("res-model").textContent = data.primary_model_name
      ? `${data.primary_model_name} v${data.primary_model_version}`
      : "None configured";
    document.getElementById("res-hash").textContent = data.file_sha256;
    document.getElementById("res-explanation").textContent = data.explanation || "";

    const evList = document.getElementById("res-evidence");
    evList.innerHTML = "";
    (data.evidence || []).forEach((item) => {
      const li = document.createElement("li");
      li.textContent = item;
      evList.appendChild(li);
    });

    const metaEl = document.getElementById("res-metadata");
    if (metaEl) metaEl.textContent = JSON.stringify(data.metadata || {}, null, 2);
  }

  function renderImageComparisonAndArtifacts(data) {
    const artGrid = document.getElementById("artifact-grid");
    if (!artGrid) return;

    const vis = data.visualizations || {};
    const hasSaliency = Boolean(vis.saliency_heatmap_artifact);
    const overlayFile = hasSaliency ? vis.saliency_heatmap_artifact : "ela_heatmap.png";
    const overlayLabel = hasSaliency
      ? `Model Attention (${vis.saliency_method || "saliency"})`
      : "ELA Residual Map";
    const notice = vis.saliency_notice || vis.visualization_notice || "";

    const regions = vis.suspicious_regions || [];
    let regionsCardHtml = "";
    if (regions.length > 0 && vis.suspicious_regions_artifact) {
      const regionItems = regions
        .map((r) => `<li><strong>Region #${escapeHtml(r.region_index)}:</strong> ${escapeHtml(r.explanation)}</li>`)
        .join("");
      regionsCardHtml = `
        <div class="artifact-card">
          <p class="stat-label" style="margin-bottom:0.4rem;">Highlighted Suspicious Regions</p>
          <img src="/api/detect/image/${encodeURIComponent(data.id)}/artifact/${encodeURIComponent(vis.suspicious_regions_artifact)}" alt="Suspicious regions" />
          <ul class="region-notes">${regionItems}</ul>
        </div>`;
    }

    artGrid.innerHTML = `
      <div class="compare-section">
        <p class="stat-label" style="text-align:center;">
          Drag across the image or move the slider to compare <strong>${escapeHtml(overlayLabel)}</strong> vs. <strong>Original</strong>
        </p>
        <div class="compare-wrapper" id="compare-box" style="--pos: 50%;">
          <img class="compare-base" src="/api/detect/image/${encodeURIComponent(data.id)}/artifact/original" alt="Original uploaded image" />
          <img class="compare-overlay-img" src="/api/detect/image/${encodeURIComponent(data.id)}/artifact/${encodeURIComponent(overlayFile)}" alt="${escapeHtml(overlayLabel)}" />
          <span class="compare-badge compare-badge-left">${escapeHtml(overlayLabel)}</span>
          <span class="compare-badge compare-badge-right">Original</span>
          <div class="compare-divider" aria-hidden="true">
            <div class="compare-handle">&#8596;</div>
          </div>
          <input
            type="range"
            min="0"
            max="100"
            value="50"
            aria-label="Compare forensic overlay with original image"
            class="compare-overlay-input"
            id="compare-overlay-input"
          />
        </div>
        <input type="range" min="0" max="100" value="50" class="compare-range" id="compare-slider" aria-label="Comparison position" />
        <p class="compare-notice">${escapeHtml(notice)}</p>
      </div>
      <div class="artifact-card">
        <p class="stat-label" style="margin-bottom:0.4rem;">Detected Face Regions</p>
        <img src="/api/detect/image/${encodeURIComponent(data.id)}/artifact/annotated_faces.png" alt="Annotated faces" />
      </div>
      <div class="artifact-card">
        <p class="stat-label" style="margin-bottom:0.4rem;">ELA Compression Residual Map</p>
        <img src="/api/detect/image/${encodeURIComponent(data.id)}/artifact/ela_heatmap.png" alt="ELA heatmap" />
      </div>
      ${regionsCardHtml}`;

    const box = document.getElementById("compare-box");
    const overlayInput = document.getElementById("compare-overlay-input");
    const rangeSlider = document.getElementById("compare-slider");

    const syncSlider = (val) => {
      const clamped = Math.max(0, Math.min(100, Number(val)));
      box.style.setProperty("--pos", `${clamped}%`);
      overlayInput.value = clamped;
      rangeSlider.value = clamped;
    };

    if (box && overlayInput && rangeSlider) {
      overlayInput.addEventListener("input", (e) => syncSlider(e.target.value));
      rangeSlider.addEventListener("input", (e) => syncSlider(e.target.value));
    }
  }

  function initImageDetection() {
    const form = document.getElementById("image-detect-form");
    if (!form) return;

    const fileInput = document.getElementById("media-file");
    const dropzone = document.getElementById("dropzone");
    const previewBox = document.getElementById("preview-box");
    const previewImg = document.getElementById("preview-img");
    const progressTrack = document.getElementById("progress-track");
    const progressFill = document.getElementById("progress-fill");
    const statusText = document.getElementById("status-text");
    const alertBox = document.getElementById("detect-alert");

    const showErr = (msg) => {
      alertBox.textContent = msg;
      alertBox.className = "alert show alert-error";
    };

    const previewFile = (file) => {
      if (!file) return;
      previewImg.src = URL.createObjectURL(file);
      previewBox.style.display = "block";
    };

    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      if (e.dataTransfer.files.length) {
        fileInput.files = e.dataTransfer.files;
        previewFile(fileInput.files[0]);
      }
    });
    fileInput.addEventListener("change", () => previewFile(fileInput.files[0]));

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      alertBox.className = "alert";
      const file = fileInput.files[0];
      if (!file) return showErr("Select an image first.");

      progressTrack.style.display = "block";
      progressFill.style.width = "5%";
      statusText.textContent = "Uploading and running forensic analysis...";

      try {
        const data = await uploadWithProgress("/api/detect/image", file, (pct) => {
          progressFill.style.width = `${pct}%`;
        });
        statusText.textContent = `Completed in ${data.processing_ms ?? 0} ms.`;
        renderResultSummary(data);
        renderImageComparisonAndArtifacts(data);
      } catch (err) {
        statusText.textContent = "";
        showErr(err.message);
      }
    });
  }

  function initVideoDetection() {
    const form = document.getElementById("video-detect-form");
    if (!form) return;

    const fileInput = document.getElementById("media-file");
    const dropzone = document.getElementById("dropzone");
    const previewBox = document.getElementById("preview-box");
    const previewVid = document.getElementById("preview-video");
    const progressTrack = document.getElementById("progress-track");
    const progressFill = document.getElementById("progress-fill");
    const statusText = document.getElementById("status-text");
    const alertBox = document.getElementById("detect-alert");

    const showErr = (msg) => {
      alertBox.textContent = msg;
      alertBox.className = "alert show alert-error";
    };

    const previewFile = (file) => {
      if (!file) return;
      previewVid.src = URL.createObjectURL(file);
      previewBox.style.display = "block";
    };

    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      if (e.dataTransfer.files.length) {
        fileInput.files = e.dataTransfer.files;
        previewFile(fileInput.files[0]);
      }
    });
    fileInput.addEventListener("change", () => previewFile(fileInput.files[0]));

    async function pollVideo(analysisId) {
      for (let attempt = 0; attempt < 90; attempt++) {
        await new Promise((r) => setTimeout(r, 1500));
        const res = await window.VeriLens.apiRequest(`/api/detect/video/${analysisId}`);
        statusText.textContent = `Job status: ${res.status.toUpperCase()}...`;

        if (res.status === "completed") {
          statusText.textContent = `Completed in ${res.processing_ms ?? 0} ms.`;
          renderResultSummary(res);
          const framesResp = await window.VeriLens.apiRequest(`/api/detect/video/${analysisId}/frames`);
          const strip = document.getElementById("timeline-strip");
          strip.innerHTML = "";
          (framesResp.frames || []).forEach((f) => {
            const chip = document.createElement("div");
            chip.className = `frame-chip${f.is_suspicious ? " suspicious" : ""}`;
            chip.innerHTML = `
              <img src="/api/detect/video/${encodeURIComponent(analysisId)}/frame/${encodeURIComponent(f.frame_index)}" alt="Frame ${escapeHtml(f.frame_index)}" />
              <div><strong>${escapeHtml(f.timestamp_sec)}s</strong> (F#${escapeHtml(f.frame_index)})</div>
              <div>AI: ${fmtPct(f.ai_score)} | Faces: ${escapeHtml(f.faces_detected)}</div>`;
            chip.addEventListener("click", () => {
              previewVid.currentTime = f.timestamp_sec;
              previewVid.pause();
            });
            strip.appendChild(chip);
          });
          return;
        }
        if (res.status === "failed") {
          throw new Error(res.error_message || "Video analysis failed.");
        }
      }
      throw new Error("Timed out waiting for video analysis job.");
    }

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      alertBox.className = "alert";
      const file = fileInput.files[0];
      if (!file) return showErr("Select a video file first.");

      progressTrack.style.display = "block";
      progressFill.style.width = "5%";
      statusText.textContent = "Uploading video...";

      try {
        const job = await uploadWithProgress("/api/detect/video", file, (pct) => {
          progressFill.style.width = `${pct}%`;
        });
        statusText.textContent = "Video queued. Extracting and analyzing sampled frames...";
        await pollVideo(job.analysis_id);
      } catch (err) {
        statusText.textContent = "";
        showErr(err.message);
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initImageDetection();
    initVideoDetection();
  });
})();