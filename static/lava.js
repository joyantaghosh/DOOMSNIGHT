(() => {
  const home = document.body.classList.contains("home");
  const lava = `  <svg class="lava" aria-hidden="true" width="100%" height="100%">
    <defs>
      <linearGradient id="charcoal" x1="0" y1="0" x2="1" y2="0">
        <stop stop-color="#000000"/>
        <stop offset=".45" stop-color="#121216"/>
        <stop offset=".84" stop-color="#32323a"/>
        <stop offset="1" stop-color="#18181d"/>
      </linearGradient>
      <g id="flow" fill="url(#charcoal)" stroke="#32323a">
        <path class="melt" d="M-60 -80 C700 -40 30 135 260 260 S440 440 110 620 L-60 620 Z"/>
        <path class="melt inner" d="M-60 -80 C700 -40 30 135 260 260 S440 440 110 620 L-60 620 Z"/>
      </g>
      <pattern id="waves" patternUnits="userSpaceOnUse" width="100%" height="1120">
        <svg width="100%" height="560" viewBox="0 0 1440 540" preserveAspectRatio="none">
          <g id="banks">
            <use href="#flow"/>
            <use href="#flow" transform="translate(1440 540) rotate(180)"/>
          </g>
        </svg>
        <svg y="560" width="100%" height="560" viewBox="0 0 1440 540" preserveAspectRatio="none">
          <use href="#banks" transform="translate(0 540) scale(1 -1)"/>
        </svg>
      </pattern>
    </defs>
    <rect width="100%" height="100%" fill="url(#waves)"/>
  </svg>`;
  const key = "promptguard.lavaPage";
  function showLava() {
    const page = home ? "home" : "away";
    let previous;
    try {
      previous = sessionStorage.getItem(key);
      sessionStorage.setItem(key, page);
    } catch { /* Use the normal page background without storage. */ }

    const moving = previous && (previous === "home") !== home &&
      !matchMedia("(prefers-reduced-motion: reduce)").matches;
    document.querySelector(".lava-stage")?.remove();
    if (!home && !moving) return;
    const stage = document.createElement("div");
    stage.className = "lava-stage";
    document.body.prepend(stage);
    stage.innerHTML = lava;
    if (!moving) return;

    // Move the two clipped halves independently of the SVG pattern.
    stage.insertAdjacentHTML("beforeend", lava.replace(
      /(id="|#)(charcoal|flow|waves|banks)/g, "$1right-$2"
    ));
    stage.classList.add(home ? "entering" : "leaving");
    if (!home) {
      stage.addEventListener("animationend", event => {
        if (event.animationName === "edge-slide") stage.remove();
      });
    }
  }
  showLava();
  window.addEventListener("pageshow", event => {
    if (event.persisted) showLava();
  });
})();
