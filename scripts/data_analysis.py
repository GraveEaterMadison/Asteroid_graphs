"""Fetch and prepare asteroid and exoplanet data for analysis."""
from __future__ import annotations

import argparse
import logging
import os
from datetime import date
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import requests
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = SCRIPT_DIR / "config.yaml"
ASTEROID_ENDPOINT = "https://api.nasa.gov/neo/rest/v1/neo/browse"
EXOPLANET_ENDPOINT = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
EXOPLANET_QUERY = "select pl_name,sy_dist,pl_rade from pscomppars"
KM_TO_LY = 1.057e-13
PARSEC_TO_LY = 3.26156
REQUEST_TIMEOUT = 20


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


CONFIG = load_config()
logging.basicConfig(level=CONFIG.get("logging", {}).get("level", "INFO"))
logger = logging.getLogger(__name__)
NASA_API_KEY = os.getenv("NASA_API_KEY") or CONFIG.get("nasa_api", {}).get("key") or "DEMO_KEY"
if not NASA_API_KEY or NASA_API_KEY == "Your_nasa_key":
    NASA_API_KEY = "DEMO_KEY"


def fetch_data(url: str, *, params: dict[str, Any] | None = None) -> Any:
    """Fetch JSON without exposing request URLs, parameters, or credentials in logs."""
    try:
        response = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        # Exception strings may contain the full URL, including the API key.
        logger.error("NASA request failed (%s). Check connectivity and API limits.", type(exc).__name__)
        raise RuntimeError("NASA data request failed; details were withheld to protect credentials.") from None


def _asteroid_entries(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("near_earth_objects"), dict):
        return [item for items in payload["near_earth_objects"].values() for item in items]
    if isinstance(payload, dict) and isinstance(payload.get("near_earth_objects"), list):
        return payload["near_earth_objects"]
    if isinstance(payload, dict) and "id" in payload:
        return [payload]
    raise ValueError("Unexpected asteroid response structure")


def _selected_approach(approaches: Any, today: date | None = None) -> dict[str, Any] | None:
    if not isinstance(approaches, list) or not approaches:
        return None
    today = today or date.today()
    valid = []
    for approach in approaches:
        if not isinstance(approach, dict):
            continue
        try:
            approach_date = date.fromisoformat(str(approach["close_approach_date"])[:10])
            lunar = float(approach["miss_distance"]["lunar"])
        except (KeyError, TypeError, ValueError):
            continue
        valid.append((approach_date, lunar))
    if not valid:
        return None
    upcoming = [item for item in valid if item[0] >= today]
    chosen = min(upcoming, key=lambda item: item[0]) if upcoming else max(valid, key=lambda item: item[0])
    return {"approach_date": chosen[0].isoformat(), "distance_lunar": chosen[1]}


def process_data(data: Any, data_type: str) -> pd.DataFrame:
    """Normalize source payloads and retain rows with the fields needed for plots."""
    rows: list[dict[str, Any]] = []
    if data_type == "asteroids":
        for asteroid in _asteroid_entries(data):
            try:
                diameter = float(asteroid["estimated_diameter"]["kilometers"]["estimated_diameter_max"])
                approach = _selected_approach(asteroid.get("close_approach_data"))
                rows.append({
                    "name": asteroid.get("name", "Unknown"),
                    "diameter_km": diameter,
                    "distance_lunar": approach["distance_lunar"] if approach else None,
                    "approach_date": approach["approach_date"] if approach else None,
                })
            except (KeyError, TypeError, ValueError) as exc:
                logger.warning("Skipping malformed asteroid record (%s).", type(exc).__name__)
        df = pd.DataFrame(rows, columns=["name", "diameter_km", "distance_lunar", "approach_date"])
        required = ["diameter_km", "distance_lunar"]
    elif data_type == "exoplanets":
        if not isinstance(data, list):
            raise ValueError("Unexpected exoplanet response structure")
        for planet in data:
            rows.append({
                "name": planet.get("pl_name"),
                "distance_light_years": pd.to_numeric(planet.get("sy_dist"), errors="coerce") * PARSEC_TO_LY,
                "radius_earth_radii": pd.to_numeric(planet.get("pl_rade"), errors="coerce"),
            })
        df = pd.DataFrame(rows, columns=["name", "distance_light_years", "radius_earth_radii"])
        required = ["distance_light_years", "radius_earth_radii"]
    else:
        raise ValueError("data_type must be 'asteroids' or 'exoplanets'")

    if df.empty:
        raise ValueError("No usable records were returned")
    df = df.dropna(subset=required).reset_index(drop=True)
    if df.empty:
        raise ValueError("No records contain all fields required for plotting")
    return df


def _fetch_asteroids(page_limit: int = 5) -> list[dict[str, Any]]:
    if page_limit < 1:
        raise ValueError("page_limit must be at least 1")
    entries: list[dict[str, Any]] = []
    for page in range(page_limit):
        payload = fetch_data(ASTEROID_ENDPOINT, params={"api_key": NASA_API_KEY, "page": page})
        entries.extend(_asteroid_entries(payload))
        if isinstance(payload, dict) and not payload.get("links", {}).get("next"):
            break
    return entries


def load_data(data_type: str, page_limit: int | None = None) -> pd.DataFrame:
    if data_type == "asteroids":
        configured_limit = int(CONFIG.get("nasa_api", {}).get("asteroid_page_limit", 5))
        payload = _fetch_asteroids(page_limit=configured_limit if page_limit is None else page_limit)
    elif data_type == "exoplanets":
        payload = fetch_data(EXOPLANET_ENDPOINT, params={"query": EXOPLANET_QUERY, "format": "json"})
    else:
        raise ValueError("data_type must be 'asteroids' or 'exoplanets'")
    return process_data(payload, data_type)


def scatter_plot(df: pd.DataFrame, x_column: str, y_column: str, *, title: str | None = None, ax=None):
    """Draw one consistent scatter plot and label ten nearest asteroid approaches."""
    if x_column not in df or y_column not in df:
        raise ValueError("Requested plot columns are missing")
    ax = ax or plt.subplots(figsize=(11, 7))[1]
    ax.scatter(df[x_column], df[y_column], alpha=0.7)
    if y_column == "distance_lunar":
        notable = df.nsmallest(min(10, len(df)), y_column)
    else:
        notable = df.nlargest(min(10, len(df)), y_column) if len(df) else df
    for _, row in notable.iterrows():
        label = str(row.get("name", ""))
        ax.annotate(label, (row[x_column], row[y_column]), fontsize=7, alpha=0.8)
    if (df[x_column] > 0).all():
        ax.set_xscale("log")
    if (df[y_column] > 0).all():
        ax.set_yscale("log")
    ax.set(title=title or f"{y_column} vs {x_column}", xlabel=x_column, ylabel=y_column)
    ax.grid(True, alpha=0.25)
    return ax


def plot_data(df: pd.DataFrame, data_type: str, *, target: str | None = None, save: bool = True, show: bool = True) -> None:
    if data_type == "asteroids":
        x, y, title = "diameter_km", target or "distance_lunar", "Asteroid diameter vs lunar distance"
    elif data_type == "exoplanets":
        x, y, title = "distance_light_years", target or "radius_earth_radii", "Exoplanet distance vs radius"
    else:
        raise ValueError("data_type must be 'asteroids' or 'exoplanets'")
    fig, ax = plt.subplots(figsize=(11, 7))
    scatter_plot(df, x, y, title=title, ax=ax)
    fig.text(0.99, 0.01, "© GraveEater", ha="right", va="bottom", fontsize=8, color="gray")
    fig.tight_layout()
    if save:
        fig.savefig(f"{data_type}_data_plot.png", dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-type", choices=["asteroids", "exoplanets"], required=True)
    parser.add_argument("--target", help="Optional target column for downstream model training")
    parser.add_argument("--save", action="store_true", help="Save the plot as a PNG")
    parser.add_argument("--page-limit", type=int, help="Maximum number of asteroid API pages to fetch")
    parser.add_argument("--no-show", action="store_true", help="Do not open an interactive plot window")
    args = parser.parse_args()
    df = load_data(args.data_type, page_limit=args.page_limit)
    print(df.head().to_string(index=False))
    plot_data(df, args.data_type, target=args.target, save=args.save, show=not args.no_show)


if __name__ == "__main__":
    main()
