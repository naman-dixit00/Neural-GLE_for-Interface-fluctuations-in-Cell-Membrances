document.addEventListener('DOMContentLoaded', () => {
  const burger = document.querySelector('.navbar-burger');
  const menu = document.getElementById('research-navbar-menu');
  if (burger && menu) {
    burger.addEventListener('click', () => {
      const active = burger.classList.toggle('is-active');
      menu.classList.toggle('is-active', active);
      burger.setAttribute('aria-expanded', String(active));
    });
    menu.querySelectorAll('a').forEach(link => link.addEventListener('click', () => {
      burger.classList.remove('is-active');
      menu.classList.remove('is-active');
      burger.setAttribute('aria-expanded', 'false');
    }));
  }

  // Every image has a stable raw GitHub URL. If raw.githubusercontent.com fails,
  // retry through GitHub's /raw/ endpoint before showing an explicit source link.
  document.querySelectorAll('.markdown-content img[data-original-image-src]').forEach(img => {
    img.addEventListener('error', () => {
      if (!img.dataset.fallbackTried) {
        img.dataset.fallbackTried = '1';
        const original = img.dataset.originalImageSrc || img.src;
        const marker = '/main/';
        const i = original.indexOf(marker);
        if (i >= 0) {
          const path = original.slice(i + marker.length);
          img.src = `https://github.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/raw/refs/heads/main/${path}`;
          const link = img.closest('a.figure-open');
          if (link) link.href = img.src;
          return;
        }
      }
      if (img.dataset.errorShown) return;
      img.dataset.errorShown = '1';
      const link = img.closest('a.figure-open');
      const box = document.createElement('div');
      box.className = 'image-fallback';
      box.textContent = 'Figure unavailable from the remote repository. Open the image source to inspect its path.';
      if (link) {
        link.replaceWith(box);
        box.setAttribute('role', 'status');
      } else {
        img.replaceWith(box);
      }
    }, { once: false });
  });

  document.querySelectorAll('.markdown-content pre').forEach(pre => {
    const code = pre.querySelector('code');
    if (!code) return;
    const button = document.createElement('button');
    button.className = 'copy-code-button';
    button.type = 'button';
    button.textContent = 'Copy';
    button.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(code.innerText);
        button.textContent = 'Copied';
        setTimeout(() => button.textContent = 'Copy', 1300);
      } catch (_) {
        button.textContent = 'Select code';
      }
    });
    pre.appendChild(button);
  });

  const progress = document.getElementById('reading-progress');
  const updateProgress = () => {
    if (!progress) return;
    const max = document.documentElement.scrollHeight - window.innerHeight;
    const pct = max > 0 ? (window.scrollY / max) * 100 : 0;
    progress.style.width = `${Math.min(100, Math.max(0, pct))}%`;
  };
  window.addEventListener('scroll', updateProgress, { passive: true });
  updateProgress();
});
