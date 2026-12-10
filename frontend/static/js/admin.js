(() => {
  const showBanner = (msg, type = "success") => {
    const el = document.getElementById("admin-alert");
    if (!el) return;
    el.textContent = msg;
    el.className = `alert show alert-${type}`;
  };

  async function loadUsers() {
    const tbody = document.getElementById("users-tbody");
    if (!tbody) return;
    try {
      const users = await window.VeriLens.apiRequest("/api/admin/users");
      tbody.innerHTML = "";
      users.forEach((u) => {
        const tr = document.createElement("tr");
        tr.style.borderBottom = "1px solid var(--border-color)";
        tr.innerHTML = `
          <td style="padding:0.75rem;">${u.full_name}</td>
          <td style="padding:0.75rem;">${u.email}</td>
          <td style="padding:0.75rem;"><span class="badge">${u.role.toUpperCase()}</span></td>
          <td style="padding:0.75rem;">${u.status}</td>
          <td style="padding:0.75rem;">${u.analysis_count}</td>
          <td style="padding:0.75rem; display:flex; gap:0.4rem; flex-wrap:wrap;">
            <button class="btn btn-outline" data-act="active" data-id="${u.id}">Activate</button>
            <button class="btn btn-outline" data-act="suspended" data-id="${u.id}">Suspend</button>
            <button class="btn btn-outline" data-del="${u.id}">Delete</button>
          </td>`;
        tbody.appendChild(tr);
      });

      tbody.querySelectorAll("[data-act]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          try {
            await window.VeriLens.apiRequest(`/api/admin/users/${btn.dataset.id}`, {
              method: "PATCH",
              body: JSON.stringify({ status: btn.dataset.act }),
            });
            showBanner(`User status updated to ${btn.dataset.act}.`);
            loadUsers();
          } catch (err) {
            showBanner(err.message, "error");
          }
        });
      });

      tbody.querySelectorAll("[data-del]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          if (!confirm("Delete this user and all associated records?")) return;
          try {
            await window.VeriLens.apiRequest(`/api/admin/users/${btn.dataset.del}`, { method: "DELETE" });
            showBanner("User deleted.");
            loadUsers();
          } catch (err) {
            showBanner(err.message, "error");
          }
        });
      });
    } catch (err) {
      if (err.message.includes("401") || err.message.includes("403")) window.location.href = "/admin/login";
      else showBanner(err.message, "error");
    }
  }

  async function loadModels() {
    const tbody = document.getElementById("models-tbody");
    if (!tbody) return;
    try {
      const models = await window.VeriLens.apiRequest("/api/admin/models");
      tbody.innerHTML = "";
      models.forEach((m) => {
        const tr = document.createElement("tr");
        tr.style.borderBottom = "1px solid var(--border-color)";
        tr.innerHTML = `
          <td style="padding:0.75rem;"><strong>${m.name}</strong><br><span style="color:var(--muted-text);font-size:0.8rem;">v${m.version}</span></td>
          <td style="padding:0.75rem;">${m.model_format.toUpperCase()}</td>
          <td style="padding:0.75rem;">${m.supported_media_types}</td>
          <td style="padding:0.75rem;">${m.threshold}</td>
          <td style="padding:0.75rem;">${m.avg_latency_ms ? `${m.avg_latency_ms} ms` : "--"}</td>
          <td style="padding:0.75rem;"><span class="badge">${m.is_active ? "ACTIVE" : "INACTIVE"}</span></td>
          <td style="padding:0.75rem; display:flex; gap:0.4rem; flex-wrap:wrap;">
            <button class="btn btn-outline" data-test="${m.id}">Test</button>
            <button class="btn btn-primary" data-toggle="${m.id}" data-active="${m.is_active}">${m.is_active ? "Deactivate" : "Activate"}</button>
            <button class="btn btn-outline" data-rollback="${m.id}">Rollback</button>
            <button class="btn btn-outline" data-delmodel="${m.id}">Delete</button>
          </td>`;
        tbody.appendChild(tr);
      });

      tbody.querySelectorAll("[data-test]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          try {
            const res = await window.VeriLens.apiRequest(`/api/admin/models/${btn.dataset.test}/test`, { method: "POST" });
            showBanner(`Model test passed (${res.latency_ms} ms) — predicted ${res.test_prediction.predicted_class}.`);
            loadModels();
          } catch (err) {
            showBanner(err.message, "error");
          }
        });
      });

      tbody.querySelectorAll("[data-toggle]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const action = btn.dataset.active === "true" ? "deactivate" : "activate";
          try {
            await window.VeriLens.apiRequest(`/api/admin/models/${btn.dataset.toggle}/${action}`, { method: "POST" });
            showBanner(`Model ${action}d successfully.`);
            loadModels();
          } catch (err) {
            showBanner(err.message, "error");
          }
        });
      });

      tbody.querySelectorAll("[data-rollback]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          try {
            await window.VeriLens.apiRequest(`/api/admin/models/${btn.dataset.rollback}/rollback`, { method: "POST" });
            showBanner("Rolled back active version successfully.");
            loadModels();
          } catch (err) {
            showBanner(err.message, "error");
          }
        });
      });

      tbody.querySelectorAll("[data-delmodel]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          if (!confirm("Delete this model?")) return;
          try {
            await window.VeriLens.apiRequest(`/api/admin/models/${btn.dataset.delmodel}`, { method: "DELETE" });
            showBanner("Model deleted.");
            loadModels();
          } catch (err) {
            showBanner(err.message, "error");
          }
        });
      });
    } catch (err) {
      showBanner(err.message, "error");
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    loadUsers();
    loadModels();

    const uploadForm = document.getElementById("upload-model-form");
    if (uploadForm) {
      uploadForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const fd = new FormData(uploadForm);
        fd.set("supports_gradcam", uploadForm.supports_gradcam.checked ? "true" : "false");
        try {
          await window.VeriLens.apiRequest("/api/admin/models/upload", { method: "POST", body: fd });
          showBanner("Model uploaded and validated. Click Activate to enable it.");
          uploadForm.reset();
          loadModels();
        } catch (err) {
          showBanner(err.message, "error");
        }
      });
    }

    const extForm = document.getElementById("external-model-form");
    if (extForm) {
      extForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        try {
          await window.VeriLens.apiRequest("/api/admin/models/external", {
            method: "POST",
            body: JSON.stringify({
              name: extForm.name.value,
              version: extForm.version.value,
              api_endpoint: extForm.api_endpoint.value,
              api_auth_method: extForm.api_auth_method.value,
              api_key: extForm.api_key.value || null,
              threshold: parseFloat(extForm.threshold.value),
            }),
          });
          showBanner("External API model registered with encrypted credentials.");
          extForm.reset();
          loadModels();
        } catch (err) {
          showBanner(err.message, "error");
        }
      });
    }
  });
})();