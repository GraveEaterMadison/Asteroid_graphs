"""Create distributions and scatter plots for fetched astronomical data."""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import seaborn as sns

try:
    from . import data_analysis
except ImportError:
    import data_analysis


def plot_distribution(df, column, *, show=True, save=False):
    if column not in df:
        raise ValueError(f"Missing column: {column}")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(df[column], kde=True, bins=20, color="skyblue", ax=ax)
    ax.set(title=f"Distribution of {column}", xlabel=column, ylabel="Frequency")
    ax.grid(True, alpha=0.25)
    fig.text(0.99, 0.01, "© Sayak Kundu", ha="right", va="bottom", fontsize=10)
    fig.tight_layout()
    if save:
        fig.savefig(f"{column}_distribution.png", dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_scatter(df, x_column, y_column, *, show=True, save=False):
    fig, ax = plt.subplots(figsize=(12, 8))
    data_analysis.scatter_plot(df, x_column, y_column, ax=ax)
    fig.text(0.99, 0.01, "© Sayak Kundu", ha="right", va="bottom", fontsize=10)
    fig.tight_layout()
    if save:
        fig.savefig(f"{y_column}_vs_{x_column}.png", dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-type", choices=["asteroids", "exoplanets"], required=True)
    parser.add_argument("--target", help="Optional numeric column to use as the plot's y-axis")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    df = data_analysis.load_data(args.data_type)
    if args.data_type == "asteroids":
        x, y = "diameter_km", args.target or "distance_lunar"
    else:
        x, y = "distance_light_years", args.target or "radius_earth_radii"
    plot_distribution(df, y, show=not args.no_show, save=args.save)
    plot_scatter(df, x, y, show=not args.no_show, save=args.save)


if __name__ == "__main__":
    main()
