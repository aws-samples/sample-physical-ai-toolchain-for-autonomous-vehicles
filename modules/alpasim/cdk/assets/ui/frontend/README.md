# AlpaSim UI — frontend assets

Static files served same-origin by the UI backend
(`ui/backend/main.py` mounts this directory via `StaticFiles`). Vanilla JS, no
build step.

| File | Purpose |
|------|---------|
| `index.html` | App shell |
| `app.js` | All UI logic (no framework) |
| `styles.css` | Styles |
| `chart.umd.min.js` | **Vendored** Chart.js (Speed/GPU charts) — see below |

## Vendored third-party asset: Chart.js

`chart.umd.min.js` is **not committed** to the repo (it is git-ignored, matching
the repo policy in `THIRD_PARTY_LICENSES.md`: third-party code is fetched and
pinned at deploy time, not re-hosted in-tree). It is loaded same-origin so the
UI never pulls from a public CDN at runtime (ARCC BSC14/BSC7 supply chain).

- **Library:** Chart.js
- **Version (pinned):** `4.5.0`
- **License:** MIT
- **Source:** <https://www.chartjs.org/> / npm `chart.js`
- **Integrity (SRI):** `sha512-Y51n9mtKTVBh3Jbx5pZSJNDDMyY+yGe77DGtBPzRlgsf/YLCh13kSZ3JmfHGzYFCmOndraf0sQgfM654b7dJ3w==`

### How it gets here

At deploy time, `assets/scripts/vendor-frontend.sh` downloads the exact pinned
build, verifies it against the SRI above (fail-fast on mismatch), and writes it
into this directory. `assets/bootstrap.sh` (Step 9) runs this after copying the
UI onto the instance.

To run it manually (e.g. for local testing before serving):

```bash
modules/alpasim/cdk/assets/scripts/vendor-frontend.sh
```

### Prefer to commit the file instead?

Drop the upstream `dist/chart.umd.min.js` for the pinned version into this
directory as `chart.umd.min.js` and force-add it (`git add -f chart.umd.min.js`).
The vendoring script will verify the committed file against the pinned SRI and
skip the download. If you change the version, update the pin **and** SRI in
`vendor-frontend.sh`, `index.html`, and `THIRD_PARTY_LICENSES.md` together.
