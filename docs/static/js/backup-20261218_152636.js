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

/* === NEURAL GLE SCROLL POP SCRIPT: START === */

(function () {
    "use strict";

    if (window.__neuralGleBubblePopFix) return;
    window.__neuralGleBubblePopFix = true;

    if (window.matchMedia &&
        window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
        return;
    }

    const VISUAL_SELECTOR = [
        "img", "picture", "video", "canvas", "svg",
        "table", "pre", "iframe", "figure",
        "button", "input", "select", "textarea",
        ".plot-container", ".plotly", ".js-plotly-plot",
        ".table-container", ".table-wrapper",
        ".table-responsive", ".dataframe",
        ".research-footer", ".hero-stat", ".deepwiki-float"
    ].join(",");

    const BOARD_CLASS_PATTERN =
        /(plot|chart|graph|table|figure|visual|board|card|footer|code-block|research-box|dataframe|publication)/i;

    const TEXT_ONLY_TAGS = new Set([
        "HTML", "BODY", "SCRIPT", "STYLE", "HEAD",
        "META", "LINK", "P", "H1", "H2", "H3",
        "H4", "H5", "H6", "SPAN", "STRONG",
        "EM", "B", "I", "LABEL", "SMALL",
        "CODE", "A", "LI", "DT", "DD", "BR"
    ]);

    let observer = null;
    let mutationObserver = null;
    let scrollPending = false;

    function isCandidate(el) {
        if (!(el instanceof Element)) return false;

        if (TEXT_ONLY_TAGS.has(el.tagName)) return false;

        if (el.matches(VISUAL_SELECTOR)) return true;

        // Board-type containers are animated only if they
        // actually contain visual/non-text content.
        const className = typeof el.className === "string"
            ? el.className
            : "";

        if (
            BOARD_CLASS_PATTERN.test(className) &&
            el.querySelector(VISUAL_SELECTOR)
        ) {
            return true;
        }

        return false;
    }

    function reveal(el) {
        if (!el || !el.isConnected) return;

        el.classList.add("is-visible");

        if (observer) {
            observer.unobserve(el);
        }
    }

    function register(el) {
        if (!isCandidate(el)) return;

        // Avoid nested animations on the same visual board.
        if (el.parentElement &&
            el.parentElement.closest(".scroll-pop-board")) {
            return;
        }

        if (el.classList.contains("scroll-pop-board")) return;

        el.classList.add("scroll-pop-board");

        if (observer) {
            observer.observe(el);
        } else {
            reveal(el);
        }
    }

    function scan(root) {
        if (!root) return;

        if (root instanceof Element) {
            register(root);
        }

        if (root.querySelectorAll) {
            root.querySelectorAll(
                VISUAL_SELECTOR + ", div, section, article, aside"
            ).forEach(register);
        }

        checkVisible();
    }

    // Fallback: reveal elements as they enter the viewport.
    function checkVisible() {
        const pending = document.querySelectorAll(
            ".scroll-pop-board:not(.is-visible)"
        );

        pending.forEach(function (el) {
            const rect = el.getBoundingClientRect();

            if (
                rect.bottom > -100 &&
                rect.top < window.innerHeight + 100
            ) {
                reveal(el);
            }
        });
    }

    function scheduleCheck() {
        if (scrollPending) return;

        scrollPending = true;

        requestAnimationFrame(function () {
            checkVisible();
            scrollPending = false;
        });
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
                    threshold: 0.01,
                    rootMargin: "100px 0px 100px 0px"
                }
            );
        }

        // First pass: all elements already in the document.
        scan(document.body);

        // Catch content that loads after the first pass.
        setTimeout(function () {
            scan(document.body);
        }, 500);

        setTimeout(function () {
            scan(document.body);
        }, 1600);

        // Window and nested scrolling fallback.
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

        // Watch for dynamically inserted plots, tables and figures.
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

        // Final safety check: no element remains hidden indefinitely.
        setTimeout(function () {
            document.querySelectorAll(
                ".scroll-pop-board:not(.is-visible)"
            ).forEach(reveal);
        }, 15000);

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

/* === NEURAL GLE SCROLL POP SCRIPT: END === */

