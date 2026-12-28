/**
 * LungGuard — Shared Auth, Winkfold Web Component & Header Helper
 */
(function () {
  const TOKEN_KEY = 'lungguard_auth_token';

  const PACKS = [
    { id: 'bauhaus', label: 'Bauhaus' },
    { id: 'profiles', label: 'Profiles' },
    { id: 'blocks', label: 'Blocks' },
    { id: 'petals', label: 'Petals' },
    { id: 'planets', label: 'Planets' },
    { id: 'doodles', label: 'Doodles' },
    { id: 'bloom', label: 'Bloom' },
    { id: 'stamps', label: 'Stamps' },
    { id: 'pixels', label: 'Pixels' },
    { id: 'blots', label: 'Blots' },
  ];

  const SHAPES = [
    { id: 'circle', label: 'Circle' },
    { id: 'squircle', label: 'Squircle' },
    { id: 'square', label: 'Square' },
  ];

  const PALETTES = [
    { id: 'lungguard', label: 'LungGuard', colors: ['#B08401', '#D49E8D', '#683B2B', '#2D633C', '#DED1BD'] },
    { id: 'editorial', label: 'Editorial', colors: ['#E6CCB2', '#DDB892', '#B08968', '#A3B18A', '#93A8AC'] },
    { id: 'ocean', label: 'Ocean', colors: ['#0077B6', '#00B4D8', '#48CAE4', '#90E0EF', '#2EC4B6'] },
    { id: 'vivid', label: 'Vivid', colors: ['#108DFB', '#743FE5', '#00D85A', '#FF6A00', '#F5B700'] },
    { id: 'pastel', label: 'Pastel', colors: ['#FFD6A5', '#CAFFBF', '#9BF6FF', '#BDB2FF', '#FFADAD'] },
    { id: 'mono', label: 'Mono', colors: ['#18181B', '#3F3F46', '#71717A', '#A1A1AA', '#D4D4D8'] },
  ];

  // Register @winkfold/avatars web component once (CSP-friendly CDN import)
  let wfLoaded = false;
  function loadWinkfold() {
    if (wfLoaded) return;
    wfLoaded = true;
    if (!document.querySelector('link[data-wf-styles]')) {
      const link = document.createElement('link');
      link.rel = 'stylesheet';
      link.href = 'https://esm.sh/@winkfold/avatars/styles.css';
      link.setAttribute('data-wf-styles', '1');
      document.head.appendChild(link);
    }
    const mod = document.createElement('script');
    mod.type = 'module';
    mod.textContent = 'import "https://esm.sh/@winkfold/avatars/web/register";';
    document.head.appendChild(mod);
  }
  loadWinkfold();

  function paletteColors(paletteId) {
    const p = PALETTES.find((x) => x.id === paletteId) || PALETTES[0];
    return p.colors.join(',');
  }

  function createAvatarEl({ name = 'LungGuard', variant = 'bauhaus', shape = 'circle', palette = 'lungguard', size = 40, interactive = true, reaction = '' }) {
    const el = document.createElement('winkfold-avatar');
    el.setAttribute('name', name || 'LungGuard');
    el.setAttribute('variant', variant || 'bauhaus');
    el.setAttribute('shape', shape || 'circle');
    el.setAttribute('size', String(size));
    el.setAttribute('colors', paletteColors(palette));
    if (interactive) el.setAttribute('interactive', '');
    if (reaction) el.setAttribute('reaction', reaction);
    el.style.display = 'inline-block';
    el.style.width = size + 'px';
    el.style.height = size + 'px';
    return el;
  }

  function updateAvatarEl(el, opts) {
    if (!el) return;
    if (opts.name !== undefined) el.setAttribute('name', opts.name || 'LungGuard');
    if (opts.variant) el.setAttribute('variant', opts.variant);
    if (opts.shape) el.setAttribute('shape', opts.shape);
    if (opts.palette) el.setAttribute('colors', paletteColors(opts.palette));
    if (opts.size) {
      el.setAttribute('size', String(opts.size));
      el.style.width = opts.size + 'px';
      el.style.height = opts.size + 'px';
    }
    if (opts.reaction) el.setAttribute('reaction', opts.reaction);
  }

  function getToken() {
    try {
      return localStorage.getItem(TOKEN_KEY) || '';
    } catch {
      return '';
    }
  }

  function setToken(token) {
    try {
      if (token) localStorage.setItem(TOKEN_KEY, token);
      else localStorage.removeItem(TOKEN_KEY);
    } catch {}
  }

  async function authFetch(url, options = {}) {
    const token = getToken();
    const headers = Object.assign({}, options.headers || {});
    if (token) headers.Authorization = 'Bearer ' + token;
    const resp = await fetch(url, Object.assign({}, options, { headers }));
    let data = null;
    try {
      data = await resp.json();
    } catch {}
    if (!resp.ok) {
      const err = new Error(data?.detail || `Request failed (${resp.status})`);
      err.status = resp.status;
      throw err;
    }
    return data;
  }

  let cachedUser = null;
  let userPromise = null;

  async function getUser(force = false) {
    const token = getToken();
    if (!token) {
      cachedUser = null;
      return null;
    }
    if (!force && userPromise) return userPromise;
    userPromise = authFetch('/api/auth/me')
      .then((res) => {
        cachedUser = res.user;
        return cachedUser;
      })
      .catch(() => {
        setToken('');
        cachedUser = null;
        return null;
      });
    return userPromise;
  }

  async function logout() {
    const token = getToken();
    setToken('');
    cachedUser = null;
    userPromise = null;
    if (token) {
      try {
        await fetch('/api/auth/logout', { method: 'POST', headers: { Authorization: 'Bearer ' + token } });
      } catch {}
    }
    try {
      if (window.__lgFirebaseSignOut) await window.__lgFirebaseSignOut();
    } catch {}
    window.location.href = '/index.html';
  }

  async function renderNavAuth() {
    const navWrap = document.querySelector('nav .wrap');
    if (!navWrap) return;

    let box = navWrap.querySelector('.lg-auth-controls');
    if (!box) {
      box = document.createElement('div');
      box.className = 'lg-auth-controls';
      navWrap.appendChild(box);
    }

    const user = await getUser();
    box.innerHTML = '';

    if (user) {
      const chip = document.createElement('a');
      chip.href = '/account.html';
      chip.className = 'lg-user-chip';
      chip.title = 'Open profile & saved scans';
      chip.appendChild(
        createAvatarEl({
          name: user.name,
          variant: user.avatar_variant,
          shape: user.avatar_shape,
          palette: user.avatar_palette,
          size: 28,
          interactive: false,
        }),
      );
      const span = document.createElement('span');
      span.className = 'lg-chip-name';
      span.textContent = user.name;
      chip.appendChild(span);

      const outBtn = document.createElement('button');
      outBtn.type = 'button';
      outBtn.className = 'lg-nav-btn lg-logout';
      outBtn.textContent = 'Log out';
      outBtn.addEventListener('click', logout);

      box.appendChild(chip);
      box.appendChild(outBtn);
    } else {
      const signIn = document.createElement('a');
      signIn.href = '/login.html?next=' + encodeURIComponent(window.location.pathname || '/analyze.html');
      signIn.className = 'lg-nav-btn lg-signin';
      signIn.textContent = 'Sign in';
      box.appendChild(signIn);
    }
  }

  // Require login on analyze.html / account.html
  async function requireAuth(redirectTo = '/login.html') {
    const user = await getUser();
    if (!user) {
      const next = encodeURIComponent(window.location.pathname + window.location.search);
      window.location.replace(`${redirectTo}?next=${next}`);
      return null;
    }
    return user;
  }

  window.LGAuth = {
    PACKS,
    SHAPES,
    PALETTES,
    getToken,
    setToken,
    authFetch,
    getUser,
    logout,
    requireAuth,
    renderNavAuth,
    createAvatarEl,
    updateAvatarEl,
  };

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', renderNavAuth);
  } else {
    renderNavAuth();
  }
})();
