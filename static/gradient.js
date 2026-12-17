// Set the starting side before first paint, including on history restores.
(() => {
  const root = document.documentElement;
  const key = "promptguard.gradient";
  function syncGradient() {
    delete root.dataset.from;
    try {
      const previous = sessionStorage.getItem(key);
      const side = root.dataset.gradient;
      sessionStorage.setItem(key, side);
      if (previous && previous !== side) root.dataset.from = previous;
    } catch {
      // With storage disabled, CSS displays the destination immediately.
    }
  }
  syncGradient();
  window.addEventListener("pagehide", () => delete root.dataset.from);
  window.addEventListener("pageshow", event => {
    if (event.persisted) syncGradient();
  });
})();
