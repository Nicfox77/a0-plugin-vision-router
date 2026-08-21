import { createStore } from "/js/AlpineStore.js";
import { callJsonApi } from "/js/api.js";
import {
  toastFrontendError,
} from "/components/notifications/notification-store.js";

export const store = createStore("visionRouter", {
  presets: [],
  cache: null,
  loaded: false,
  loading: false,
  error: "",

  init() {},

  async onOpen() {
    if (this.loaded) return;
    await this.load();
  },

  async load({ notify = true } = {}) {
    if (this.loading) return;
    this.loading = true;
    this.error = "";
    try {
      const [presetData, statusData] = await Promise.all([
        callJsonApi("/plugins/vision_router/list_presets", {}),
        callJsonApi("/plugins/vision_router/status", {}),
      ]);
      this.presets = Array.isArray(presetData?.presets)
        ? presetData.presets
        : [];
      this.cache = statusData?.cache || null;
      this.loaded = true;
    } catch (error) {
      console.error("Vision Router settings failed to load", error);
      this.error =
        error?.message || "Could not load Vision Router settings.";
      if (notify) {
        toastFrontendError(this.error, "Vision Router");
      }
    } finally {
      this.loading = false;
    }
  },

  async refresh() {
    await this.load({ notify: true });
  },

  cleanup() {},

  presetDescription(name) {
    const preset = this.presets.find((item) => item.name === name);
    if (!preset) return "The selected preset is not currently vision-capable.";
    return `${preset.provider || "unknown"} / ${preset.model || "unknown"}`;
  },

  cacheDetail() {
    if (this.loading && !this.cache) return "Reading cache status…";
    if (!this.cache) return "Cache status is currently unavailable.";
    const links = this.formatNumber(this.cache.message_links);
    const calls = this.formatNumber(this.cache.fallback_calls);
    return `${links} message links · ${calls} fallback analyses processed`;
  },

  formatNumber(value) {
    return new Intl.NumberFormat().format(Number(value || 0));
  },

  formatBytes(value) {
    const bytes = Number(value || 0);
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) {
      return `${Math.max(1, Math.round(bytes / 1024))} KiB`;
    }
    return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
  },
});
