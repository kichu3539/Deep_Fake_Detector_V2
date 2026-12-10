window.VeriLens = (() => {
  async function loadTheme() {
    try {
      const res = await fetch("/api/theme/active");
      if (!res.ok) return;
      const theme = await res.json();
      const root = document.documentElement;
      if (theme.css_variables) {
        Object.entries(theme.css_variables).forEach(([k, v]) => root.style.setProperty(k, v));
      }
      document.querySelectorAll("[data-brand-name]").forEach((el) => {
        el.textContent = theme.app_name;
      });
    } catch (_) {
      // Fall back silently to static CSS variables
    }
  }

  function extractErrorMessage(data, status) {
    if (!data || !data.detail) return `Request failed (${status})`;
    if (typeof data.detail === "string") return data.detail;
    if (Array.isArray(data.detail)) {
      return data.detail
        .map((err) => {
          const field = Array.isArray(err.loc) ? err.loc[err.loc.length - 1] : "";
          return field ? `${field}: ${err.msg}` : err.msg;
        })
        .join(" | ");
    }
    return JSON.stringify(data.detail);
  }

  async function apiRequest(url, options = {}) {
    const headers = new Headers(options.headers || {});
    if (!(options.body instanceof FormData) && !headers.has("Content-Type")) {
      headers.set("Content-Type", "application/json");
    }

    const res = await fetch(url, {
      ...options,
      headers,
      credentials: "same-origin",
    });

    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(extractErrorMessage(data, res.status));
    }
    return data;
  }

  async function logout(redirectUrl = "/login") {
    await apiRequest("/api/auth/logout", { method: "POST" }).catch(() => {});
    window.location.href = redirectUrl;
  }

  document.addEventListener("DOMContentLoaded", loadTheme);
  return { apiRequest, logout, loadTheme };
})();