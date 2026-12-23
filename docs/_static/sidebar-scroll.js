// Keep the sidebar's scroll position when moving between pages.
(function () {
  const KEY = "lcms2-sidebar-scroll";
  const box = () => document.querySelector(".sidebar-scroll");
  document.addEventListener("DOMContentLoaded", () => {
    const el = box();
    if (!el) return;
    const saved = sessionStorage.getItem(KEY);
    if (saved !== null) {
      el.scrollTop = Number(saved);
    } else {
      const current = el.querySelector(".current-page > a, li.current > a");
      if (current) current.scrollIntoView({ block: "center" });
    }
    window.addEventListener("beforeunload", () => sessionStorage.setItem(KEY, String(el.scrollTop)));
  });
})();
