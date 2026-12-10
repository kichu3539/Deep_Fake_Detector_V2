(() => {
  const showBanner = (msg, type = "success") => {
    const el = document.getElementById("history-alert");
    if (!el) return;
    el.textContent = msg;
    el.className = `alert show alert-${type}`;
  };

  async function loadHistory() {
    const tbody = document.getElementById("history-tbody");
    if (!tbody) return;
    try {
      const items = await window.VeriLens.apiRequest("/api/history");
      tbody.innerHTML = "";
      if (!items.length) {
        tbody.innerHTML = `<tr><td colspan="7" style="padding:1rem;color:var(--muted-text);">No analyses recorded yet.</td></tr>`;
        return;
      }
      items.forEach((r) => {
        const tr = document.createElement("tr");
        tr.style.borderBottom = "1px solid var(--border-color)";
        const score = r.ai_score !== null && r.ai_score !== undefined ? `${(r.ai_score * 100).toFixed(1)}%` : "N/A";
        tr.innerHTML = `
          <td style="padding:0.75rem;">${r.original_filename}</td>
          <td style="padding:0.75rem;">${r.media_type.toUpperCase()}</td>
          <td style="padding:0.75rem;"><span class="badge">${(r.classification || r.status).replace(/_/g, " ").toUpperCase()}</span></td>
          <td style="padding:0.75rem;">${r.risk_level || "--"}</td>
          <td style="padding:0.75rem;">${score}</td>
          <td style="padding:0.75rem;">${new Date(r.created_at).toLocaleString()}</td>
          <td style="padding:0.75rem; display:flex; gap:0.4rem;">
            ${r.status === "completed" ? `<a class="btn btn-primary" href="/api/history/${r.id}/report" target="_blank">PDF Report</a>` : ""}
            <button class="btn btn-outline" data-del="${r.id}">Delete</button>
          </td>`;
        tbody.appendChild(tr);
      });

      tbody.querySelectorAll("[data-del]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          if (!confirm("Permanently delete this analysis and its artifacts?")) return;
          try {
            await window.VeriLens.apiRequest(`/api/history/${btn.dataset.del}`, { method: "DELETE" });
            showBanner("Analysis deleted.");
            loadHistory();
          } catch (err) {
            showBanner(err.message, "error");
          }
        });
      });
    } catch (err) {
      if (err.message.includes("401")) window.location.href = "/login";
      else showBanner(err.message, "error");
    }
  }

  document.addEventListener("DOMContentLoaded", loadHistory);
})();