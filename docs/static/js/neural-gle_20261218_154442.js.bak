document.addEventListener('DOMContentLoaded', () => {
  // Build a labelled grid for the notebook archive without changing its text or figure order.
  const archiveHeading = document.getElementById('subsection-additional-microscopy-and-notebook-cell-outputs');
  const archiveEnd = document.getElementById('subsection-main-plot-index');
  if (archiveHeading && archiveEnd) {
    const article = archiveHeading.closest('.markdown-content');
    const archiveGrid = document.createElement('div');
    archiveGrid.className = 'archive-gallery';
    let cursor = archiveHeading.nextElementSibling;
    let gridInserted = false;

    while (cursor && cursor !== archiveEnd) {
      const next = cursor.nextElementSibling;
      const isCellLabel = cursor.matches('p') && /^Archive cell\s+\d+$/i.test(cursor.textContent.trim());
      if (isCellLabel) {
        const figureRow = cursor.nextElementSibling;
        if (figureRow && figureRow.matches('p.figure-row')) {
          if (!gridInserted) {
            article.insertBefore(archiveGrid, cursor);
            gridInserted = true;
          }
          const card = document.createElement('div');
          const imageCount = figureRow.querySelectorAll('img').length;
          card.className = `archive-figure-card${imageCount >= 3 ? ' archive-figure-card--wide' : ''}`;
          cursor.classList.add('archive-figure-caption');
          card.appendChild(cursor);
          card.appendChild(figureRow);
          archiveGrid.appendChild(card);
          cursor = archiveGrid.nextElementSibling;
          continue;
        }
      }
      cursor = next;
    }
    if (!gridInserted) archiveGrid.remove();
  }

  // The mobile menu remains usable if the site later adds a Bulma navbar.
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

  // Keep the current navigation item in sync with the section in view.
  const navLinks = Array.from(document.querySelectorAll('.floating-nav a[href^="#"]'));
  const navTargets = navLinks
    .map(link => ({ link, target: document.getElementById(decodeURIComponent(link.hash.slice(1))) }))
    .filter(item => item.target);
  const setCurrent = target => {
    navTargets.forEach(({ link, target: itemTarget }) => {
      const active = itemTarget === target;
      link.classList.toggle('is-current', active);
      if (active) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    });
  };
  if (navTargets.length) {
    setCurrent(navTargets[0].target);
    if ('IntersectionObserver' in window) {
      const observer = new IntersectionObserver(entries => {
        const visible = entries.filter(entry => entry.isIntersecting)
          .sort((a, b) => b.intersectionRatio - a.intersectionRatio);
        if (visible[0]) setCurrent(visible[0].target);
      }, { rootMargin: '-18% 0px -68% 0px', threshold: [0, .15, .35, .6] });
      navTargets.forEach(({ target }) => observer.observe(target));
    }
  }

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


/* === UNIFIED NEURAL GLE FLUID SCROLL POP: START === */
(function () {
    "use strict";

    if (window.__neuralGleUnifiedPop) return;
    window.__neuralGleUnifiedPop = true;

    const SELECTOR = [
        ".MathJax_Display",
        ".MathJax",
        "mjx-container",
        ".katex-display",
        ".katex",
        ".equation-block",
        ".equation",
        ".table-container",
        ".table-wrapper",
        ".table-responsive",
        ".dataframe",
        "table",
        ".js-plotly-plot",
        ".plotly-graph-div",
        ".plot-container",
        "figure",
        ".publication-figure",
        ".research-box",
        ".research-footer",
        ".hero-stat",
        "pre",
        "img",
        "picture",
        "video",
        "iframe",
        "canvas"
    ].join(",");

    let observer = null;
    let mutationObserver = null;
    let scrollQueued = false;

    function hasAnimatedAncestor(el) {
        let parent = el.parentElement;

        while (parent && parent !== document.body) {
            if (parent.classList.contains("ng-pop-item")) {
                return true;
            }
            parent = parent.parentElement;
        }
        return false;
    }

    function register(el) {
        if (!(el instanceof Element)) return;
        if (el.classList.contains("ng-pop-item")) return;
        if (hasAnimatedAncestor(el)) return;

        el.classList.add("ng-pop-item");

        if (observer) {
            observer.observe(el);
        } else {
            reveal(el);
        }
    }

    function reveal(el) {
        if (!el || !el.isConnected) return;

        el.classList.add("ng-pop-visible");

        if (observer) {
            observer.unobserve(el);
        }
    }

    function checkVisible() {
        document.querySelectorAll(
            ".ng-pop-item:not(.ng-pop-visible)"
        ).forEach(function (el) {
            const rect = el.getBoundingClientRect();

            if (
                rect.bottom > 0 &&
                rect.top < window.innerHeight
            ) {
                reveal(el);
            }
        });
    }

    function scheduleCheck() {
        if (scrollQueued) return;
        scrollQueued = true;

        requestAnimationFrame(function () {
            checkVisible();
            scrollQueued = false;
        });
    }

    function scan(root) {
        if (!root) return;

        if (root instanceof Element && root.matches(SELECTOR)) {
            register(root);
        }

        if (root.querySelectorAll) {
            root.querySelectorAll(SELECTOR).forEach(register);
        }
    }

    function init() {
        if (!document.body) return;

        if ("IntersectionObserver" in window) {
            observer = new IntersectionObserver(
                function (entries) {
                    entries.forEach(function (entry) {
                        if (entry.isIntersecting) {
                            reveal(entry.target);
                        }
                    });
                },
                {
                    root: null,
                    threshold: 0,
                    rootMargin: "0px 0px -4% 0px"
                }
            );
        }

        // Initial page scan.
        scan(document.body);

        // Catch delayed MathJax and chart rendering.
        [500, 1200, 2500, 4500].forEach(function (delay) {
            setTimeout(function () {
                scan(document.body);
                checkVisible();
            }, delay);
        });

        // Catch content added anywhere on the page.
        if ("MutationObserver" in window) {
            mutationObserver = new MutationObserver(function (records) {
                records.forEach(function (record) {
                    record.addedNodes.forEach(function (node) {
                        if (node instanceof Element) {
                            scan(node);
                        }
                    });
                });
            });

            mutationObserver.observe(document.body, {
                childList: true,
                subtree: true
            });
        }

        // Fallback for normal and nested scrolling.
        window.addEventListener("scroll", scheduleCheck, {
            passive: true
        });

        document.addEventListener("scroll", scheduleCheck, {
            passive: true,
            capture: true
        });

        window.addEventListener("resize", scheduleCheck, {
            passive: true
        });

        checkVisible();
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", init, {
            once: true
        });
    } else {
        init();
    }
})();
/* === UNIFIED NEURAL GLE FLUID SCROLL POP: END === */


