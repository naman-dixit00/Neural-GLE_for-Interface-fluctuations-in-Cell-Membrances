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

(() => {
    "use strict";

    if (window.__neuralGleBubbleTrial) return;
    window.__neuralGleBubbleTrial = true;

    function initBubbleTrial() {

        // Elements that contain actual visual or interactive content.
        const visualTags = new Set([
            "IMG", "PICTURE", "VIDEO", "CANVAS",
            "SVG", "TABLE", "PRE", "IFRAME",
            "BUTTON", "INPUT", "SELECT", "TEXTAREA"
        ]);

        const excludedTags = new Set([
            "BODY", "HTML", "SCRIPT", "STYLE",
            "META", "LINK", "HEAD",
            "P", "H1", "H2", "H3", "H4", "H5", "H6",
            "SPAN", "STRONG", "EM", "B", "I",
            "LABEL", "SMALL", "CODE", "A",
            "LI", "DT", "DD", "BR"
        ]);

        const boardClassPattern =
            /(plot|chart|graph|table|figure|visual|board|card|footer|code-block|research-box|dataframe|publication)/i;

        const candidates = new Set();

        const roots = document.querySelectorAll(
            "main, article, .content, .markdown-content, " +
            ".document-section, .research-section, .research-content"
        );

        const searchRoots = roots.length
            ? [...roots]
            : [document.body];

        searchRoots.forEach(root => {
            root.querySelectorAll("*").forEach(element => {

                const tag = element.tagName;

                if (excludedTags.has(tag)) return;

                if (element.closest(".scroll-pop-board")) return;

                const classText = typeof element.className === "string"
                    ? element.className
                    : "";

                const isVisual = visualTags.has(tag);

                const isKnownBoard = boardClassPattern.test(
                    classText + " " + (element.id || "")
                );

                const containsVisual = element.querySelector(
                    "img, picture, video, canvas, svg, table, pre, iframe, " +
                    ".js-plotly-plot, .plot-container, .table-container"
                );

                // Skip elements containing only ordinary text.
                if (isVisual || isKnownBoard || containsVisual) {
                    candidates.add(element);
                }
            });
        });

        // Include footer even if its structure differs.
        document.querySelectorAll(".research-footer").forEach(element => {
            candidates.add(element);
        });

        // Do not animate internal SVG shapes or Plotly internals separately.
        const boards = [...candidates].filter(element => {
            if (
                element.closest(".js-plotly-plot") &&
                !element.matches(".js-plotly-plot")
            ) return false;

            if (
                element.ownerSVGElement &&
                element.tagName !== "SVG"
            ) return false;

            return true;
        });

        if (
            window.matchMedia("(prefers-reduced-motion: reduce)").matches ||
            !("IntersectionObserver" in window)
        ) {
            boards.forEach(element => {
                element.classList.add(
                    "scroll-pop-board",
                    "is-scroll-visible"
                );
            });
            return;
        }

        const observer = new IntersectionObserver(entries => {
            entries.forEach(entry => {
                if (entry.isIntersecting) {
                    const element = entry.target;

                    element.classList.add("is-scroll-visible");
                    observer.unobserve(element);

                    element.addEventListener(
                        "transitionend",
                        () => {
                            element.style.willChange = "auto";
                        },
                        { once: true }
                    );
                }
            });
        }, {
            threshold: 0.08,
            rootMargin: "0px 0px -35px 0px"
        });

        boards.forEach(element => {
            element.classList.add("scroll-pop-board");
            element.style.willChange = "transform, opacity";
            observer.observe(element);
        });

        console.info(
            "[Neural GLE] Bubble pop trial:",
            boards.length,
            "visual elements detected."
        );
    }

    if (document.readyState === "loading") {
        document.addEventListener(
            "DOMContentLoaded",
            initBubbleTrial,
            { once: true }
        );
    } else {
        initBubbleTrial();
    }

})();

/* === NEURAL GLE SCROLL POP SCRIPT: END === */

