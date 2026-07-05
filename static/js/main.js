/**
 * HDI Predictor — Main JavaScript
 * Features: dark/light toggle, form validation, animations,
 *           Chart.js init, image lightbox, prediction history
 */

(function () {
  'use strict';

  /* ============================================================
     THEME MANAGEMENT
     ============================================================ */
  const themeToggle = document.getElementById('themeToggle');
  const themeIcon   = document.getElementById('themeIcon');

  function savedTheme() { return localStorage.getItem('hdi-theme') || 'dark'; }

  function applyTheme(t) {
    document.documentElement.setAttribute('data-theme', t);
    if (themeIcon) themeIcon.className = t === 'dark' ? 'fas fa-sun' : 'fas fa-moon';
    localStorage.setItem('hdi-theme', t);
  }

  applyTheme(savedTheme());

  if (themeToggle) {
    themeToggle.addEventListener('click', () => {
      applyTheme(savedTheme() === 'dark' ? 'light' : 'dark');
    });
  }

  /* ============================================================
     LOADING OVERLAY
     ============================================================ */
  const overlay = document.getElementById('loadingOverlay');

  function showLoading()  { if (overlay) overlay.classList.add('show'); }
  function hideLoading()  { if (overlay) overlay.classList.remove('show'); }

  /* ============================================================
     FORM VALIDATION
     ============================================================ */
  const form = document.getElementById('predictionForm');

  function validateField(inp) {
    const val = parseFloat(inp.value);
    const min = parseFloat(inp.dataset.min);
    const max = parseFloat(inp.dataset.max);
    const errEl = document.getElementById(inp.id + '_err');

    const bad = isNaN(val) || val < min || val > max;
    inp.classList.toggle('is-invalid', bad);
    inp.classList.toggle('is-valid',  !bad);

    if (errEl) {
      if (isNaN(val)) {
        errEl.textContent = 'Please enter a valid number.';
      } else if (bad) {
        errEl.textContent = `Value must be between ${min.toLocaleString()} and ${max.toLocaleString()}.`;
      }
      errEl.classList.toggle('show', bad);
    }
    return !bad;
  }

  if (form) {
    form.querySelectorAll('input[type="number"]').forEach(inp => {
      inp.addEventListener('input', () => validateField(inp));
      inp.addEventListener('blur',  () => validateField(inp));
    });

    form.addEventListener('submit', e => {
      let ok = true;
      form.querySelectorAll('input[type="number"]').forEach(inp => {
        if (!validateField(inp)) ok = false;
      });
      if (!ok) { e.preventDefault(); return; }
      showLoading();
    });
  }

  /* Reset button */
  const resetBtn = document.getElementById('resetBtn');
  if (resetBtn) {
    resetBtn.addEventListener('click', () => {
      if (form) {
        form.reset();
        form.querySelectorAll('input').forEach(i => i.classList.remove('is-valid', 'is-invalid'));
        document.querySelectorAll('.field-error').forEach(e => e.classList.remove('show'));
      }
    });
  }

  /* ============================================================
     HDI PROGRESS BAR ANIMATION
     ============================================================ */
  function animateProgress() {
    const bar = document.querySelector('.hdi-progress-bar');
    if (!bar) return;
    const val = parseFloat(bar.dataset.value || '0');
    setTimeout(() => { bar.style.width = Math.min(val * 100, 100) + '%'; }, 120);
  }
  animateProgress();

  /* ============================================================
     INTERSECTION OBSERVER — reveal animations
     ============================================================ */
  const io = new IntersectionObserver(
    entries => entries.forEach(e => {
      if (e.isIntersecting) { e.target.classList.add('visible'); io.unobserve(e.target); }
    }),
    { threshold: 0.1, rootMargin: '0px 0px -40px 0px' }
  );
  document.querySelectorAll('.reveal').forEach(el => io.observe(el));

  /* ============================================================
     SKILL BAR ANIMATION
     ============================================================ */
  const sbObs = new IntersectionObserver(
    entries => entries.forEach(e => {
      if (e.isIntersecting) {
        e.target.style.width = (e.target.dataset.width || '0') + '%';
        sbObs.unobserve(e.target);
      }
    }),
    { threshold: 0.4 }
  );
  document.querySelectorAll('.skill-fill').forEach(el => sbObs.observe(el));

  /* ============================================================
     COUNTER ANIMATION (hero stats)
     ============================================================ */
  function animateCounter(el) {
    const target   = parseFloat(el.dataset.target || '0');
    const decimal  = el.dataset.decimal === 'true';
    const decimals = parseInt(el.dataset.decimals || '0', 10);
    const prefix   = el.dataset.prefix || '';
    const suffix   = el.dataset.suffix || '';
    const dur      = 1600;
    const start    = performance.now();

    const tick = now => {
      const p    = Math.min((now - start) / dur, 1);
      const ease = 1 - Math.pow(1 - p, 3);
      const cur  = target * ease;
      el.textContent = prefix + (decimal ? cur.toFixed(decimals) : Math.floor(cur)) + suffix;
      if (p < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  const cntObs = new IntersectionObserver(
    entries => entries.forEach(e => {
      if (e.isIntersecting) { animateCounter(e.target); cntObs.unobserve(e.target); }
    }),
    { threshold: 0.6 }
  );
  document.querySelectorAll('.counter').forEach(el => cntObs.observe(el));

  /* ============================================================
     CHART.JS — Dashboard Charts
     ============================================================ */
  function chartDefaults() {
    return {
      color:  getComputedStyle(document.documentElement).getPropertyValue('--text-secondary').trim() || '#8b949e',
      font:   { family: 'Inter', size: 12 },
      grid:   'rgba(255,255,255,0.05)',
    };
  }

  /* Category Doughnut */
  const catEl = document.getElementById('categoryChart');
  if (catEl && typeof Chart !== 'undefined') {
    const data = JSON.parse(catEl.dataset.values || '{}');
    const d    = chartDefaults();
    new Chart(catEl, {
      type: 'doughnut',
      data: {
        labels:   Object.keys(data),
        datasets: [{ data: Object.values(data),
          backgroundColor: ['#06d6a0','#00d4ff','#ffd166','#ff6b6b'],
          borderWidth: 2, borderColor: 'transparent', hoverOffset: 8 }]
      },
      options: {
        responsive: true, maintainAspectRatio: false, cutout: '65%',
        plugins: {
          legend: { position: 'bottom', labels: { color: d.color, font: d.font, padding: 16, usePointStyle: true, pointStyleWidth: 10 } },
          tooltip: {
            callbacks: {
              label: ctx => {
                const total = Object.values(data).reduce((a,b)=>a+b,0);
                return ` ${ctx.label}: ${ctx.raw} countries (${Math.round(ctx.raw/total*100)}%)`;
              }
            }
          }
        }
      }
    });
  }

  /* Feature Importance Bar */
  const featEl = document.getElementById('featureChart');
  if (featEl && typeof Chart !== 'undefined') {
    const data   = JSON.parse(featEl.dataset.values || '{}');
    const labels = Object.keys(data).map(k => k.replace(/_/g,' '));
    const d      = chartDefaults();
    new Chart(featEl, {
      type: 'bar',
      data: {
        labels,
        datasets: [{
          label: 'Importance',
          data: Object.values(data),
          backgroundColor: ['rgba(0,212,255,.7)','rgba(123,97,255,.7)','rgba(6,214,160,.7)','rgba(255,209,102,.7)'],
          borderColor:     ['#00d4ff','#7b61ff','#06d6a0','#ffd166'],
          borderWidth: 2, borderRadius: 8,
        }]
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { ticks: { color: d.color, font: d.font }, grid: { color: d.grid } },
          y: { beginAtZero: true, ticks: { color: d.color, font: d.font }, grid: { color: d.grid } },
        }
      }
    });
  }

  /* Model Comparison Bar */
  const modelEl = document.getElementById('modelChart');
  if (modelEl && typeof Chart !== 'undefined') {
    const data  = JSON.parse(modelEl.dataset.values || '{}');
    const names = Object.keys(data);
    const d     = chartDefaults();
    new Chart(modelEl, {
      type: 'bar',
      data: {
        labels: names,
        datasets: [
          { label: 'R² Score', data: names.map(n=>data[n].R2),
            backgroundColor: 'rgba(0,212,255,.72)', borderColor: '#00d4ff', borderWidth: 2, borderRadius: 7 },
          { label: 'Accuracy', data: names.map(n=>data[n].Accuracy),
            backgroundColor: 'rgba(6,214,160,.72)', borderColor: '#06d6a0', borderWidth: 2, borderRadius: 7 },
        ]
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        plugins: { legend: { labels: { color: d.color, font: d.font } } },
        scales: {
          x: { ticks: { color: d.color, font: d.font, maxRotation: 20 }, grid: { color: d.grid } },
          y: { beginAtZero: true, max: 1.05, ticks: { color: d.color, font: d.font }, grid: { color: d.grid } },
        }
      }
    });
  }

  /* ============================================================
     IMAGE LIGHTBOX
     ============================================================ */
  const imgModal   = document.getElementById('imgModal');
  const imgModalSrc = document.getElementById('imgModalSrc');

  document.querySelectorAll('.plot-card').forEach(card => {
    card.addEventListener('click', () => {
      const img = card.querySelector('img');
      if (img && imgModal && imgModalSrc) {
        imgModalSrc.src = img.src;
        imgModal.classList.add('show');
      }
    });
  });
  if (imgModal) {
    imgModal.addEventListener('click', () => imgModal.classList.remove('show'));
    document.addEventListener('keydown', e => { if (e.key === 'Escape') imgModal.classList.remove('show'); });
  }

  /* ============================================================
     CLEAR HISTORY
     ============================================================ */
  const clearBtn = document.getElementById('clearHistoryBtn');
  if (clearBtn) {
    clearBtn.addEventListener('click', async () => {
      try {
        await fetch('/clear-history', { method: 'POST' });
        window.location.reload();
      } catch { /* ignore */ }
    });
  }

  /* ============================================================
     SMOOTH SCROLL
     ============================================================ */
  document.querySelectorAll('a[href^="#"]').forEach(a => {
    a.addEventListener('click', e => {
      const href = a.getAttribute('href');
      if (href === '#') return;
      e.preventDefault();
      const target = document.querySelector(href);
      if (target) target.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
  });

  /* ============================================================
     NAVBAR SHADOW ON SCROLL
     ============================================================ */
  const navbar = document.querySelector('.hdi-navbar');
  if (navbar) {
    window.addEventListener('scroll', () => {
      navbar.style.boxShadow = window.scrollY > 50
        ? '0 4px 30px rgba(0,0,0,.35)'
        : 'none';
    }, { passive: true });
  }

  /* ============================================================
     BOOTSTRAP TOOLTIPS
     ============================================================ */
  if (typeof bootstrap !== 'undefined') {
    document.querySelectorAll('[data-bs-toggle="tooltip"]').forEach(el => {
      new bootstrap.Tooltip(el, { trigger: 'hover focus', delay: { show: 350, hide: 100 } });
    });
  }

})();
