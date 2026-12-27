# Asteroid Graphs

Fetch asteroid close approaches and confirmed exoplanet data, inspect the resulting tables, create plots, and train a leakage-aware regression baseline.

## Requirements and setup

Python 3.12 or newer is recommended.

```bash
git clone https://github.com/GraveEaterMadison/Asteroid_graphs.git
cd Asteroid_graphs
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## NASA API key

Set `NASA_API_KEY` in your shell. If it is unset, the application uses the key in `scripts/config.yaml`, then falls back to `DEMO_KEY`. Do not commit a personal key.

```bash
export NASA_API_KEY="your-nasa-api-key"
```

Asteroids are fetched from NASA's Near Earth Object API with a configurable page limit. Exoplanets are fetched from the NASA Exoplanet Archive TAP endpoint using `select pl_name,sy_dist,pl_rade from pscomppars`. Exoplanet distances are converted from parsecs to light years; asteroid approaches are expressed in lunar distances.

## Commands

Fetch and display a table, then show a plot:

```bash
python scripts/data_analysis.py --data-type asteroids
python scripts/data_analysis.py --data-type exoplanets
```

Save plots without opening a window:

```bash
python scripts/data_analysis.py --data-type asteroids --save --no-show
python scripts/plot_results.py --data-type exoplanets --save --no-show
```

Train a regression pipeline. The default asteroid target is `distance_lunar`; the default exoplanet target is `distance_light_years`.

```bash
python scripts/model_training.py --data-type asteroids --target distance_lunar --save
python scripts/model_training.py --data-type exoplanets --target distance_light_years --save exoplanet_pipeline.pkl
```

The model command prints mean cross-validated R² and its standard deviation, plus held-out test R² and RMSE. Scores are reported as measured, including negative or otherwise poor scores. The fitted preprocessing and regression steps are saved together in one pipeline file.

## Example output format

```text
Model pipeline fitted. Features: diameter_km
Cross-validated R²: 0.12 ± 0.31
Test R²: 0.08; test RMSE: 0.42
```

Numbers above illustrate the output format only; actual scores depend on the live data returned by NASA.

## Tests

```bash
python -m pytest -q
```

The tests use mocked HTTP responses and do not require a live NASA API key.
