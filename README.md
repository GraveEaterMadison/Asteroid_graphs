# The Orbital Almanac

Apophis 2029 and near-Earth asteroids, built on NASA/JPL data.

**Website:** https://graveeatermadison.github.io/Asteroid_graphs/

On 13 April 2029, asteroid Apophis will pass Earth closer than geostationary satellites. This site explains that encounter and lets you explore the wider near-Earth asteroid catalogue.

## What is on the site

**Apophis**
- Countdown, closest-approach time in your local time zone, and distance
- Sky position for Kolkata, Delhi, Mumbai, London, New York, Tokyo and Sydney
- A phone-based sky finder
- Upcoming Earth close approaches and unconfirmed objects from JPL Scout

**3D Explorer**
- Orbits of near-Earth asteroids, coloured by orbit class
- Search, time control and a data panel for each object

**Graphs**
- Orbit shape, MOID, inclination, diameter and discovery plots with shared filters
- Cumulative size distribution with power-law fits and goodness-of-fit tests
- CSV and PNG export

## Data

| Source | Used for |
|---|---|
| [Close-Approach Data](https://ssd-api.jpl.nasa.gov/doc/cad.html) | Encounter times, distances and sizes |
| [Small-Body Database](https://ssd-api.jpl.nasa.gov/doc/sbdb.html) | Orbits and physical properties |
| [Horizons](https://ssd-api.jpl.nasa.gov/doc/horizons.html) | State vectors and sky positions |
| [Sentry](https://ssd-api.jpl.nasa.gov/doc/sentry.html) | Impact-monitoring status |
| [Scout](https://ssd-api.jpl.nasa.gov/doc/scout.html) | Newly reported, unconfirmed objects |

Data is collected when the site is built, not by your browser. The build runs on every push to `main` and once an hour. The full asteroid catalogue is refreshed weekly, and detailed records are added in small batches, so some objects do not have them yet.

## Method notes

- **Time:** JPL close-approach times are in TDB. They are converted to UTC and then shown in your local time zone. Future leap seconds cannot be predicted.
- **Size:** A measured diameter is used when one exists. Otherwise it is estimated from absolute magnitude *H* and geometric albedo *p*:

  `D (km) = 1329 / √p × 10^(−H/5)`

  The Apophis page shows a range for *p* = 0.05 to 0.25. The Explorer and the size-distribution analysis use single reference values, stated where they appear. Estimates are labelled and are not measurements.
- **Sample bias:** The catalogue contains discovered objects only. Smaller and darker asteroids are under-represented, so distributions do not describe the true population.

## Privacy

No analytics, advertising or cookies. Dates and location used by the page stay in your browser.

## Run locally

Requires Python 3.12 or newer and Node.js 22. The data steps contact JPL and can take a while on the first run.

```bash
python -m pip install -r requirements.txt
python scripts/build_site_data.py --output-dir web --cache-dir .cache/jpl
python scripts/build_neo_catalogue.py --output-dir web --cache-dir .cache/neo
python scripts/build_sky_data.py --output web/sky-data.json --cache-dir .cache/jpl

npm install --no-save esbuild astronomy-engine@2.1.19 geomagnetism@0.2.0 three@0.170.0 plotly.js-dist-min
npx esbuild web/sky-libraries-entry.js --bundle --format=iife --target=es2020 --outfile=web/sky-libraries.js
npx esbuild web/explorer-libraries-entry.js --bundle --format=iife --target=es2020 --outfile=web/explorer-libraries.js
cp node_modules/plotly.js-dist-min/plotly.min.js web/plotly.min.js

python -m http.server 8000 --directory web
```

Then open http://localhost:8000/. Run the Python tests with `python -m pytest -q`.

## Repository layout

| Folder | Contents |
|---|---|
| `web/` | Site pages, styles and scripts |
| `scripts/` | Data builders and analysis scripts |
| `tests/` | Python and browser tests |
| `docs/` | [Roadmap](docs/ROADMAP.md) |

## Disclaimer

This is an independent project and is not affiliated with or endorsed by NASA or JPL. For authoritative impact-risk information, use [JPL CNEOS](https://cneos.jpl.nasa.gov/).

## License

[MIT](LICENSE)
