/* Shared navigation, theme, API key session helper, and fetch wrapper for Predictify */

const Predictify = (() => {
  const NAV_ITEMS = [
    { path: '/', label: 'Overview' },
    { path: '/predict-studio', label: 'Prediction Studio' },
    { path: '/model-lab', label: 'Model Lab' },
    { path: '/monitoring', label: 'Monitoring' },
    { path: '/api-console', label: 'API Console' },
    { path: '/deploy-center', label: 'Deploy Center' },
  ];

  function getApiKey() {
    return sessionStorage.getItem('predictify_api_key') || '';
  }

  function setApiKey(val) {
    if (val && val.trim()) {
      sessionStorage.setItem('predictify_api_key', val.trim());
    } else {
      sessionStorage.removeItem('predictify_api_key');
    }
  }

  function initTheme() {
    const saved = localStorage.getItem('predictify_theme');
    if (saved === 'dark' || saved === 'light') {
      document.documentElement.setAttribute('data-theme', saved);
    }
  }

  function toggleTheme() {
    const cur = document.documentElement.getAttribute('data-theme');
    const prefersDark = window.matchMedia('(prefers-color-scheme: dark)').matches;
    const isDark = cur ? cur === 'dark' : prefersDark;
    const next = isDark ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    localStorage.setItem('predictify_theme', next);
    return next;
  }

  function showToast(message) {
    let el = document.querySelector('.toast');
    if (!el) {
      el = document.createElement('div');
      el.className = 'toast';
      document.body.appendChild(el);
    }
    el.textContent = message;
    el.hidden = false;
    clearTimeout(window.__toastTimer);
    window.__toastTimer = setTimeout(() => { el.hidden = true; }, 2600);
  }

  async function apiFetch(url, options = {}) {
    const headers = new Headers(options.headers || {});
    const key = getApiKey();
    if (key && !headers.has('X-API-Key')) {
      headers.set('X-API-Key', key);
    }
    return fetch(url, { ...options, headers });
  }

  function escapeHtml(str) {
    return String(str)
      .replaceAll('&', '&amp;')
      .replaceAll('<', '&lt;')
      .replaceAll('>', '&gt;')
      .replaceAll('"', '&quot;')
      .replaceAll("'", '&#39;');
  }

  function formatDuration(seconds) {
    const s = Math.floor(seconds || 0);
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const rem = s % 60;
    if (h > 0) return `${h}h ${m}m`;
    if (m > 0) return `${m}m ${rem}s`;
    return `${rem}s`;
  }

  function renderHeader(activePath, extraRowHtml = '') {
    initTheme();
    const header = document.getElementById('app-header');
    if (!header) return;

    const links = NAV_ITEMS.map((item) => {
      const cls = item.path === activePath ? 'nav-pill active' : 'nav-pill';
      return `<a class="${cls}" href="${item.path}">${item.label}</a>`;
    }).join('');

    header.className = 'topbar';
    header.innerHTML = `
      <div class="wrap">
        <div class="topbar-row">
          <a class="brand" href="/">
            <span class="logo" aria-hidden="true">P</span>
            <span>Predictify</span>
          </a>
          <nav class="nav-links" aria-label="Main navigation">
            ${links}
            <a class="nav-pill" href="/docs" target="_blank" rel="noopener">Swagger</a>
          </nav>
          <div class="topbar-tools">
            <span class="status-pill" id="global-health">
              <span class="dot" id="global-dot"></span>
              <span id="global-health-text">checking...</span>
            </span>
            <div class="modal-key">
              <input id="global-api-key" type="password" placeholder="X-API-Key (optional)" aria-label="Global X-API-Key" value="${escapeHtml(getApiKey())}">
            </div>
            <button class="btn ghost sm" id="theme-toggle" type="button" title="Toggle light/dark theme">Theme</button>
          </div>
        </div>
        ${extraRowHtml}
      </div>
    `;

    const keyInput = document.getElementById('global-api-key');
    keyInput.addEventListener('change', () => {
      setApiKey(keyInput.value);
      showToast(keyInput.value.trim() ? 'X-API-Key saved for this session' : 'X-API-Key cleared');
    });

    document.getElementById('theme-toggle').addEventListener('click', () => {
      const next = toggleTheme();
      showToast(`Switched to ${next} mode`);
    });

    refreshHealthPill();
  }

  async function refreshHealthPill() {
    const dot = document.getElementById('global-dot');
    const txt = document.getElementById('global-health-text');
    if (!dot || !txt) return;
    try {
      const res = await fetch('/health');
      const data = await res.json();
      if (res.ok) {
        dot.classList.remove('off');
        txt.textContent = `${data.status} · ${data.model_version}`;
      } else {
        dot.classList.add('off');
        txt.textContent = 'degraded';
      }
    } catch (_err) {
      dot.classList.add('off');
      txt.textContent = 'offline';
    }
  }

  return {
    renderHeader,
    apiFetch,
    getApiKey,
    setApiKey,
    showToast,
    escapeHtml,
    formatDuration,
    refreshHealthPill,
  };
})();
