import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRO = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def _closed(tickets):
    df = tickets.copy()
    df["resolution_hours"] = pd.to_numeric(df["resolution_hours"], errors="coerce")
    return df.loc[df["resolution_hours"].notna()].copy()


def chart_city_bar(tickets):
    df = _closed(tickets)
    means = df.loc[df["city"].isin(METRO)].groupby("city")["resolution_hours"].mean().reindex(METRO)
    fig, ax = plt.subplots(figsize=(8, 5))
    means.plot(kind="bar", ax=ax)
    ax.set_title(f"Mean resolution time by metro city (range {means.min():.1f}–{means.max():.1f} hours)")
    ax.set_xlabel("City")
    ax.set_ylabel("Mean resolution hours")
    ax.set_ylim(bottom=0)
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets):
    df = _closed(tickets)
    x = df["resolution_hours"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(x, bins=20)
    ax.set_title(f"Closed-ticket resolution distribution (n={len(x)}, mean={x.mean():.1f} hours)")
    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Number of tickets")
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features):
    numeric = features.select_dtypes(include=[np.number])
    corr = numeric.corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=75, ha="right", fontsize=7)
    ax.set_yticklabels(corr.columns, fontsize=7)
    max_corr = corr.where(~np.eye(len(corr), dtype=bool)).abs().max().max()
    ax.set_title(f"Subscriber feature correlations (largest absolute r={max_corr:.2f})")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig
