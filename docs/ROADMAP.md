# Asteroid Graphs — development roadmap

## Project rules

- Commit directly to `main` using the connected GitHub account. Do not open pull requests.
- Keep commit messages and repository changes free of AI references.
- The browser must never call JPL. Retrieve JPL data serially at build time and cache responses between builds.
- Never invent or silently estimate a value. Display its source, retrieval/observation date and units; label every estimate explicitly.
- Read and extend the existing implementation. Do not duplicate working data pipelines, pages or components.
- Complete one stage at a time. A stage is complete only when both the Tests and Pages workflows are green.
- Update this file after every stage so work can continue from this record.

## Stage status

| Stage | Status | Completion requirement |
|---|---|---|
| 1. Proof | Complete | Screenshot every page at 390px and 1280px with built data; capture a selected asteroid and loaded graph; fail on browser console errors; visibly mark the Explorer tab; Tests and Pages green. |
| 2. Apophis from your sky | Complete | City/device location; observing time, direction, altitude, brightness and star path; calendar and share image; validate Kolkata, Delhi, London and Cape Town against Horizons. |
| 3. Flyby replay | Planned | Earth, Moon, satellite ring and Apophis timeline; pre/post-encounter orbit from Horizons vectors; clearly state scale. |
| 4. Asteroid pages | Planned | Shareable object URLs and side-by-side comparison; add available SsODNet properties, Gaia DR3 reflectance spectra and light curves; explicitly show unavailable data; verify reuse terms. |
| 5. Graph lab | Planned | Arbitrary X/Y, third-variable colour, log scales, filters, point selection and 3D linking; CSV/PNG export; exact graph-restoring URL. |
| 6. Live and reproducible | Planned | Weekly close approaches, discoveries and risk-list changes; RSS; downloadable notebooks reproducing each result. |
| 7. Reach | Planned | Hindi, keyboard and screen-reader support, and fast loading on slow phones. |

## Stage notes

### Stage 1 — Proof

- Reuse the existing Playwright setup, built catalogue and page implementations.
- Produce a six-page/viewport proof matrix: Apophis, Explorer and Graphs at 390px and 1280px.
- Also capture the Explorer with a real catalogue asteroid selected at both widths.
- Capture Graphs only after its Plotly graph has loaded catalogue data.
- Treat page exceptions and browser console errors as test failures.
- Upload proof screenshots as a GitHub Actions artifact.
- Keep this stage in progress until the Tests and Pages workflows both pass on the resulting `main` revision.

### Stage 2 completion — 2027-01-01

- Extended the existing Sky Finder; no second finder or browser-side JPL calls were added. All eight reference cities have cached 30-minute Horizons sky tracks across the 24-hour observing window, with local-time labels, true azimuth, altitude, APmag, horizon guidance, ICS calendar export and a shareable PNG.
- Added Cape Town to the shared city ephemeris source. Preserved the existing Moon reference checks.
- Fixed the observer-table query to request Horizons quantities 4 (apparent azimuth/elevation) and 9 (visual magnitude). Quantity 23 is solar elongation, not visual magnitude.
- Four-city comparison against the independent site Horizons snapshots:

| City | Δ time | Δ azimuth | Δ altitude | Δ V magnitude | Altitude at closest approach | APmag |
|---|---:|---:|---:|---:|---:|---:|
| Kolkata | 0.032 s | 0.0004° | 0.0002° | 0.000 mag | −28.97° | 4.17 |
| Delhi | 0.032 s | 0.0004° | 0.0002° | 0.000 mag | −18.22° | 4.13 |
| London | 0.032 s | 0.0007° | 0.0002° | 0.000 mag | +44.00° | 3.68 |
| Cape Town | 0.032 s | 0.0002° | 0.0004° | 0.000 mag | −5.18° | 4.18 |

- At closest approach Apophis is below the horizon and not visible from Kolkata, Delhi and Cape Town. It is above the horizon in London at APmag 3.68, potentially naked-eye visible under dark, clear skies. APmag is an airless visual magnitude; actual visibility depends on sky conditions.
- Over the 24-hour track, samples above the horizon with APmag ≤ 6: Kolkata 15, Delhi 14, London 9 and Cape Town 12.
- Tests run 53120220239 and Pages run 53120220276 passed. Pages artifact uploaded and deployment succeeded.

### Stage 2 onward

Do not begin a later stage until the preceding stage is complete and its status is updated here.

### Stage 1 follow-up — diagnostics and proof reliability

- The failed Pages run at `e647a4f` failed in `Deploy to GitHub Pages` with the exact log message `Deployment failed, try again later.`; proof capture and upload had passed in that run.
- Always publish `size-fit-diagnostics.json`: completed, hash-matched diagnostics or the explicit `{"status":"pending"}` state. Never retain a nonmatching previous fit.
- The Analysis page displays an explicit pending state and does not draw fit lines unless diagnostics say `status: "completed"`.
- Proof captures failed-request URLs and uploads whatever screenshots exist even if the proof step fails.
- Browser tests cover both pending and completed diagnostic states. Stage 1 remains in progress until Tests and Pages both pass and Pages is deployed.


### Stage 1 completion — 2027-01-01

- Tests and Pages workflows passed on `6f5e399d83ca68b73d6772800ca32b7a2cfd63e0`.
- Mobile smoke test, Analysis workbench, pending/completed diagnostics, Explorer interactions and lazy chunks passed.
- Screenshot artifacts uploaded for mobile layout, complete page proof, Analysis and Explorer.
- GitHub Pages artifact uploaded and deployment step succeeded.
