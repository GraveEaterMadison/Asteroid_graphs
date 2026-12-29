# Asteroid Close Watch

**Apophis 2029 and asteroids near you, in plain language.**

A free, mobile-first public information site built from NASA/JPL Solar System Dynamics data.

## Website

https://graveeatermadison.github.io/Asteroid_graphs/

The GitHub Pages workflow builds static data files and deploys them as a Pages artifact. Generated catalogue files are used by the Explorer and Analysis pages; visitors' browsers do not call JPL APIs. Generated API data is not committed to Git, and visitors' browsers do not call JPL APIs.

## Features

- Apophis countdown and closest-approach distance.\n- Interactive Analysis page with Plotly.js plots of orbital shape, MOID and inclination distributions.
- JPL TDB event time converted to UTC and displayed in the visitor's local time zone.
- City selector with topocentric azimuth, elevation and apparent magnitude from JPL Horizons for Kolkata, Delhi, Mumbai, London, New York, Tokyo and Sydney.
- Birthday-week asteroid lookup against the next five years of preloaded JPL CAD records. Only the calendar month/day is used; the entered date stays in the browser. The feed is limited to the first 1,000 records.
- Measured diameters where available; otherwise an explicitly labelled estimate from absolute magnitude H, using geometric albedo 0.05–0.25.
- Apophis size comparison and plain-language Sentry status.
- Shareable Apophis image card, generated in the browser.
- Next ten Earth close approaches with local dates, distance and measured/estimated size.

## Data sources and method

- [JPL Close-Approach Data (CAD)](https://ssd-api.jpl.nasa.gov/doc/cad.html) — Earth close approaches, Apophis's 2029 distance, absolute magnitude and diameters.
- [JPL Sentry](https://ssd-api.jpl.nasa.gov/doc/sentry.html) — impact-monitoring status.
- [JPL Small-Body Database (SBDB)](https://ssd-api.jpl.nasa.gov/doc/sbdb.html) — object and physical-parameter information.
- [JPL Horizons](https://ssd-api.jpl.nasa.gov/doc/horizons.html) — geocentric state vectors and city-specific topocentric sky positions.

CAD close-approach times are TDB. The builder converts them to UTC using the standard TDB–TT periodic correction and the latest known TAI–UTC offset. Future leap seconds cannot be known in advance; JPL also uses the latest known leap-second correction for future dates. The browser then formats the UTC instant in the visitor's local time zone, so an event on 13 April in UTC can correctly appear on 14 April in India.

When CAD does not report a diameter but does report absolute magnitude H, the site estimates diameter using:

\`D (km) = 1329 / sqrt(p) × 10^(-H/5)\`

The displayed range uses albedo \`p = 0.05\` to \`0.25\`. It is an estimate, not a measured physical size. Measured CAD diameters take precedence.

Sentry wording reflects the API response. Apophis was removed from the Sentry impact-risk table on 2021-02-21; the site describes that as a removed entry, not as a universal guarantee about asteroid risk.

## Updates and privacy

GitHub Actions refreshes the site daily at 06:17 UTC and on pushes to main or manual dispatch. Requests are synchronous, cached on disk between workflow runs, and sent with a User-Agent identifying this repository. The builder does not issue concurrent JPL requests. A failed source request fails the build rather than publishing invented data.

The site has no analytics, advertising, cookies or third-party frontend scripts. Birthday input is processed only in the visitor's browser and is never transmitted.

## Run locally

Python 3.12 or newer is recommended.

\`\`\`bash
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/build_site_data.py --output-dir web --cache-dir .cache/jpl
python -m http.server 8000 --directory web
\`\`\`

Open http://localhost:8000/. Generated \`web/data.json\` and \`.cache\` files are ignored by Git.

## Explorer detail coverage\n\nSBDB detail records are published as 100-object JSON chunks. The Explorer downloads no detail chunk at startup: it requests the relevant chunk only when a visitor selects an asteroid, then reuses that chunk for other selections in the same catalogue range. Cached detail records are split into chunks before any new SBDB requests are made.\n\nEach hourly site build fetches at most 120 individual SBDB records, serially, with at least one second between request starts. HTTP 429 and 503 responses stop the batch and trigger a six-hour global backoff. Successful responses are cached individually in GitHub Actions cache. Objects whose detailed record has not yet been fetched are labelled “not loaded”; absent source measurements are labelled separately.\n\n## Existing analysis tools

The repository retains the original asteroid/exoplanet analysis scripts and leakage-safe regression example. Plot labels prioritize the ten smallest lunar-distance approaches, and model pipelines are written only when \`--save\` is passed.
