# Neural GLE Research Website

This is a static GitHub Pages version of the supplied Neural GLE research README, adapted into the provided Nerfies/Bulma academic project-page template.

## Deploy to GitHub Pages

1. Create or open the repository that will host the site.
2. Upload **the contents of this folder** (not the ZIP file itself) to the repository root. `index.html` must be at the root.
3. In GitHub, open **Settings → Pages**.
4. Under **Build and deployment**, select **Deploy from a branch**, choose the branch (usually `main`) and folder `/ (root)`, then save.
5. Open the Pages URL shown by GitHub after deployment.

No Node, Python, Jekyll, or build step is required. The site is plain HTML/CSS/JavaScript. MathJax is loaded from jsDelivr to render the LaTeX equations.

## Figure assets

The site contains 100 figure embeds sourced from the public research repository. Images are loaded directly from the repository's raw GitHub URLs; the page includes a second GitHub `/raw/` URL fallback. Four Z-stack/channel figures whose primary paths were unavailable during the source audit are mapped to the corresponding archived notebook outputs in `notebook_archive/cell_outputs/` (Cell 19 and Cell 20). See `IMAGE_ASSET_AUDIT.md`.

## Included files

- `index.html` — complete research page and all 16 sections from the supplied research README.
- `static/css/` — original Bulma/Nerfies template styles plus `neural-gle.css` custom theme.
- `static/js/` — original template libraries plus `neural-gle.js` for navigation, copy buttons, image fallbacks, and reading progress.
- `static/images/favicon.svg` — Neural GLE site icon.
- `RESEARCH_SOURCE.md` — exact uploaded Markdown source used to generate the website.
- `NERFIES_TEMPLATE_README.md` and `TEMPLATE_ATTRIBUTION.md` — source-template attribution and license information.

The unused Nerfies demo videos, sample interpolation frames, and sample portraits were removed because they are unrelated to this research website. The template's reusable CSS and JavaScript libraries remain included.
