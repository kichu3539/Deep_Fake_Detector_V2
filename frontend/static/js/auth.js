document.addEventListener("DOMContentLoaded", () => {
  const showAlert = (id, msg, type = "error") => {
    const el = document.getElementById(id);
    if (!el) return;
    el.textContent = msg;
    el.className = `alert show alert-${type}`;
  };

  const userLoginForm = document.getElementById("user-login-form");
  if (userLoginForm) {
    userLoginForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        await window.VeriLens.apiRequest("/api/auth/login", {
          method: "POST",
          body: JSON.stringify({
            email: userLoginForm.email.value,
            password: userLoginForm.password.value,
          }),
        });
        window.location.href = "/dashboard";
      } catch (err) {
        showAlert("auth-alert", err.message, "error");
      }
    });
  }

  const registerForm = document.getElementById("user-register-form");
  if (registerForm) {
    registerForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        const res = await window.VeriLens.apiRequest("/api/auth/register", {
          method: "POST",
          body: JSON.stringify({
            full_name: registerForm.full_name.value,
            email: registerForm.email.value,
            password: registerForm.password.value,
          }),
        });
        showAlert("auth-alert", res.message, "success");
        registerForm.reset();
      } catch (err) {
        showAlert("auth-alert", err.message, "error");
      }
    });
  }

  const adminLoginForm = document.getElementById("admin-login-form");
  if (adminLoginForm) {
    adminLoginForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        await window.VeriLens.apiRequest("/api/auth/admin/login", {
          method: "POST",
          body: JSON.stringify({
            email: adminLoginForm.email.value,
            password: adminLoginForm.password.value,
          }),
        });
        window.location.href = "/admin/dashboard";
      } catch (err) {
        showAlert("auth-alert", err.message, "error");
      }
    });
  }
});