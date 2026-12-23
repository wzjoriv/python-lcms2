// Keeps the left sidebar where it was when a page link is followed, instead of jumping back to the top,
// and lets the browser fetch a docs page while the pointer rests on its link.
(() => {
  if (HTMLScriptElement.supports && HTMLScriptElement.supports("speculationrules")) {
    const rules = document.createElement("script");
    rules.type = "speculationrules";
    rules.textContent = JSON.stringify({
      prefetch: [{ where: { and: [{ href_matches: "/python-lcms2/*" }, { not: { href_matches: "*/_downloads/*" } }] },
                   eagerness: "moderate" }],
    });
    document.head.appendChild(rules);
  }

  const KEY = "lcms2-sidebar-scroll";

  function restore() {
    const scroller = document.querySelector(".sidebar-scroll");
    if (!scroller) return;
    const saved = sessionStorage.getItem(KEY);
    if (saved !== null) {
      scroller.scrollTop = Number(saved);
    }
    const current = scroller.querySelector(".current-page > a, li.current > a.current");
    if (current) {
      const box = current.getBoundingClientRect();
      const view = scroller.getBoundingClientRect();
      if (box.top < view.top || box.bottom > view.bottom) {
        current.scrollIntoView({ block: "center" });
      }
    }
    const save = () => sessionStorage.setItem(KEY, String(scroller.scrollTop));
    scroller.addEventListener("scroll", save, { passive: true });
    window.addEventListener("pagehide", save);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", restore);
  } else {
    restore();
  }
})();
