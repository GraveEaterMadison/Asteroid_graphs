# Asteroid Close Watch

**Apophis 2029 and asteroids near you, in plain language.**

A free, mobile-first public information site built from NASA/JPL Solar System Dynamics data. The first release focuses on Apophis's 2029 Earth flyby and the next ten close approaches in JPL's database.

## Website

The GitHub Pages site is deployed from the web directory by the Pages workflow. Expected address:

https://graveeatermadison.github.io/Asteroid_graphs/

The workflow builds a fresh static data file and uploads the site as a Pages artifact. Generated API data is not committed to Git, and the site does not make JPL API calls from visitors' browsers.

## Data and update policy

The Python site-data builder retrieves data from these official services:

- [JPL Close-Approach Data (CAD)](https://ssd-api.jpl.nasa.gov/doc/cad.html) — upcoming Earth approaches and Apophis's 2029 distance.
- [JPL Sentry](https://ssd-api.jpl.nasa.gov/doc/sentry.html) — Apophis's official Sentry response, including its removed-object status (JPL reports removal on 2021-02-21).
- [JPL Small-Body Database (SBDB)](https://ssd-api.jpl.nasa.gov/doc/sbdb.html) — object and physical-parameter information.
- [JPL Horizons](https://ssd-api.jpl.nasa.gov/doc/horizons.html) — geocentric Apophis state vectors around the 2029 encounter.

The GitHub Actions workflow refreshes daily at 06:17 UTC and also runs on pushes to main and manual dispatch. Requests are synchronous, cached on disk between workflow runs, and sent with a User-Agent that identifies this repository. The builder does not issue concurrent JPL requests. A failed source request fails the build instead of publishing invented or silently substituted values.

Distances shown on the site are nominal CAD values from Earth's centre. CAD's close-approach date/time is in TDB; the countdown therefore uses calendar days only and does not pretend that TDB is UTC. Unknown physical values remain “not reported”.

## Run locally

Python 3.12 or newer is recommended.

\`\`\`bash
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/build_site_data.py --output-dir web --cache-dir .cache/jpl
python -m http.server 8000 --directory web
\`\`\`

Open http://localhost:8000/. The generated web/data.json and .cache directory are ignored by Git.

## GitHub Pages setup

The workflow requests Pages enablement through actions/configure-pages. If account policy blocks automatic enablement, select **Settings → Pages → Build and deployment → Source: GitHub Actions** once. Deployment runs from the workflow artifact; no gh-pages branch or data commits are created.

## Existing analysis tools

The repository retains the original asteroid/exoplanet analysis scripts and leakage-safe regression example. Plot labels prioritize the ten smallest lunar-distance approaches, and model pipelines are written only when --save is passed.

## Privacy and cost

The public site uses no analytics, advertising, cookies, or third-party frontend scripts. It is a static GitHub Pages site; the only external network activity is the scheduled GitHub Actions data build against JPL APIs.
