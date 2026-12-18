const cloudAPI = (() => {
  const urls = {
    simulator: "",
    gemini: "https://generativelanguage.googleapis.com/v1beta/openai",
    groq: "https://api.groq.com/openai/v1",
    openai: "https://api.openai.com/v1",
    custom: ""
  };
  const labels = { simulator: "Offline Demo", gemini: "Google Gemini", groq: "Groq", openai: "OpenAI", custom: "Custom" };
  const button = document.getElementById("api-toggle");
  button.insertAdjacentHTML("afterend", `
    <form id="api-panel" popover aria-label="API settings" autocomplete="off">
      <div class="flex-between">
        <h2 class="h3">API settings</h2>
        <button type="button" class="pill-icon-btn" popovertarget="api-panel" popovertargetaction="hide" aria-label="Close API settings">×</button>
      </div>
      <label>Provider<select class="select-field" name="provider"></select></label>
      <fieldset>
        <label>Base URL<input class="input-field" name="baseUrl" type="url" required placeholder="https://…/v1"></label>
        <label>API key<input class="input-field" name="apiKey" type="password" required autocomplete="off" placeholder="Paste API key"></label>
        <p class="subtext">Your key is saved in this tab. The server forwards it to the provider for model lists and cloud requests. The demo sends the original prompt to the provider even if the firewall blocks it.</p>
        <button type="button" class="btn-secondary">Fetch models</button>
        <label>Model<input class="input-field" name="model" list="api-models" required placeholder="Choose or enter a model ID"></label>
        <datalist id="api-models"></datalist>
      </fieldset>
      <p role="status" class="subtext"></p>
      <button class="btn-primary">Save settings</button>
    </form>`);
  const panel = document.getElementById("api-panel");
  const { provider, baseUrl, apiKey, model } = panel.elements;
  const fields = panel.querySelector("fieldset");
  const list = panel.querySelector("datalist");
  const msg = panel.querySelector('[role="status"]');
  const fetchButton = panel.querySelector(".btn-secondary");
  for (const [id, name] of Object.entries(labels)) provider.add(new Option(name, id));

  fetch("/api/health").then(response => response.json()).then(config => {
    if (!config.custom_providers) {
      if (provider.value === "custom") populate({});
      provider.querySelector('option[value="custom"]').remove();
    }
  }).catch(() => { /* The API still enforces the provider allowlist. */ });

  function settings() {
    return JSON.parse(sessionStorage.getItem("playSettings") || "{}");
  }
  function current() {
    const { provider = "simulator", baseUrl, apiKey, model } = settings();
    return provider === "simulator" ? { provider } : { provider, baseUrl, apiKey, model };
  }
  function update() {
    const cfg = current();
    const name = labels[cfg.provider];
    button.classList.toggle("connected", cfg.provider !== "simulator");
    button.title = name;
    const pill = document.getElementById("pill-ai");
    if (pill) pill.textContent = cfg.model ? name + " (" + cfg.model + ")" : name;
    const badge = document.getElementById("status-badge");
    if (badge?.dataset.health) badge.textContent = badge.dataset.health +
      (cfg.provider === "simulator" ? badge.dataset.mode : name);
  }
  let request;
  function resetModels() {
    request?.abort();
    fetchButton.disabled = false;
    model.value = msg.textContent = "";
    list.replaceChildren();
  }
  function populate(cfg) {
    resetModels();
    provider.value = cfg.provider || "simulator";
    fields.hidden = fields.disabled = provider.value === "simulator";
    baseUrl.readOnly = provider.value !== "custom";
    baseUrl.value = urls[provider.value] || cfg.baseUrl || "";
    apiKey.value = cfg.apiKey || "";
    model.value = cfg.model || "";
    for (const id of cfg.models || []) list.append(new Option(id, id));
    msg.textContent = fields.hidden ? "Use the offline simulator without an API key." : "";
  }
  panel.addEventListener("beforetoggle", event => {
    if (event.newState === "open") populate(settings());
    else { resetModels(); apiKey.value = ""; }
  });
  provider.onchange = () => populate({provider: provider.value});
  baseUrl.oninput = () => { apiKey.value = ""; resetModels(); };
  apiKey.oninput = resetModels;
  fetchButton.onclick = async () => {
    if (!baseUrl.reportValidity() || !apiKey.reportValidity()) return;
    resetModels();
    request = new AbortController();
    const {signal} = request;
    fetchButton.disabled = true;
    msg.textContent = "Fetching models…";
    try {
      const res = await fetch("/api/models", {
        method: "POST", signal, headers: {"Content-Type": "application/json"},
        body: JSON.stringify({base_url: baseUrl.value.trim(), api_key: apiKey.value.trim()})
      });
      if (!res.ok) throw new Error();
      const {models} = await res.json();
      if (signal.aborted) return;
      for (const id of models) list.append(new Option(id, id));
      msg.textContent = models.length ? "Choose a model from the list." : "No models returned. Enter a model ID.";
      model.focus();
    } catch {
      if (!signal.aborted) msg.textContent = "Could not fetch models. Check the URL and API key.";
    } finally {
      if (!signal.aborted) fetchButton.disabled = false;
    }
  };
  panel.onsubmit = event => {
    event.preventDefault();
    if (!fields.disabled && (!apiKey.value.trim() || !model.value.trim())) {
      msg.textContent = "Enter an API key and model ID.";
      return;
    }
    sessionStorage.setItem("playSettings", JSON.stringify({
      ...settings(), provider: provider.value, baseUrl: baseUrl.value.trim(),
      apiKey: apiKey.value.trim(), model: model.value.trim(),
      models: Array.from(list.options, o => o.value)
    }));
    update();
    panel.hidePopover();
  };
  window.addEventListener("pageshow", update);
  update();
  return { current, update };
})();
