"""
CSC245 Final Project - Brent crude vs Strait of Hormuz traffic
Reads ../oil_prices/oil_prices_daily.csv and hormuz_transits_daily.csv (run both builder scripts first).

Charts (PNG, saved next to this script):
  chart_brent_vs_traffic_timeline.png - Jan 2025 to Nov 2026, weekly ships/day (bars) and Brent $/bbl (line), two y-axes
  chart_brent_vs_traffic_scatter.png  - each week as a dot: ships/day (x) vs Brent (y), colored by year, with correlation
Also saves brent_vs_traffic_weekly.csv and prints correlations.

Weeks start on Monday (same as the other charts). Brent = average of that week's trading days;
traffic = average ships per day over that week.
Run:  pip install pandas matplotlib
      python make_oil_vs_traffic_charts.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

OUT = Path(__file__).resolve().parent
OIL = OUT.parent / "oil_prices" / "oil_prices_daily.csv"
COLORS = {2025: "#257de0", 2026: "#f47230"}
BRENT_C, SHIPS_C = "#191919", "#9ec5f0"
TEXT, MUTED = "#191919", "#666666"
SOURCE = ("Sources: IMF PortWatch daily chokepoint transits (AIS-based); Brent spot price (EIA / FRED DCOILBRENTEU). "
          "Monday-start weekly averages.")

# ---------- data ----------
oil = pd.read_csv(OIL, parse_dates=["date"])
ships = pd.read_csv(OUT / "hormuz_transits_daily.csv", parse_dates=["date"])


def weekly(df, cols):
    return (df.set_index("date")[cols].resample("W-MON", label="left", closed="left").mean())


w = weekly(oil, ["brent_usd_bbl"]).join(weekly(ships, ["transits_total", "transits_tanker"]), how="outer")
w = w.rename(columns={"transits_total": "ships_per_day", "transits_tanker": "tankers_per_day"})
w = w.dropna().reset_index().rename(columns={"date": "week_start"})
w["year"] = w["week_start"].dt.year.clip(lower=2025)       # week of Dec 30, 2024 counts as 2025
w.round({"brent_usd_bbl": 2, "ships_per_day": 2, "tankers_per_day": 2}).assign(week_start=w["week_start"].dt.date).to_csv(OUT / "brent_vs_traffic_weekly.csv", index=False)

r_all = w["ships_per_day"].corr(w["brent_usd_bbl"])
r_tank = w["tankers_per_day"].corr(w["brent_usd_bbl"])
r_year = {yr: g["ships_per_day"].corr(g["brent_usd_bbl"]) for yr, g in w.groupby("year")}
r_spear = w["ships_per_day"].rank().corr(w["brent_usd_bbl"].rank())   # Spearman, no scipy needed


def style(ax, title, subtitle):
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", color=TEXT, pad=26)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=10, color=MUTED)
    for s in ["top"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom", "right"]:
        ax.spines[s].set_color("#cccccc")
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color="#eeeeee")
    ax.set_axisbelow(True)


def timeline():
    fig, ax = plt.subplots(figsize=(11, 5.6), dpi=150)
    ax.bar(w["week_start"], w["ships_per_day"], width=6, color=SHIPS_C, label="Ships per day (left axis)",
           align="edge")
    ax.set_ylabel("Ships per day through Hormuz", color=MUTED)
    ax.set_ylim(0, 130)
    ax2 = ax.twinx()
    ax2.plot(w["week_start"] + pd.Timedelta(days=3), w["brent_usd_bbl"], color=BRENT_C, linewidth=2,
             label="Brent crude, $/barrel (right axis)")
    ax2.set_ylabel("Brent, $ per barrel", color=MUTED)
    ax2.set_ylim(0, 140)
    ax2.yaxis.set_major_formatter(lambda v, _: f"${v:.0f}")
    ax2.spines["top"].set_visible(False)
    for s in ["left", "bottom", "right"]:
        ax2.spines[s].set_color("#cccccc")
    ax2.tick_params(colors=MUTED)
    ax.axvline(pd.Timestamp("2026-03-01"), color="#999999", linestyle="--", linewidth=1)
    ax.text(pd.Timestamp("2026-03-08"), 50, "Mar 1, 2026:\ntraffic collapses", fontsize=9, color=MUTED, va="top")
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 3, 5, 7, 9, 11]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax.set_xlim(pd.Timestamp("2024-12-28"), pd.Timestamp("2026-12-05"))
    style(ax, "Fewer ships through Hormuz, higher oil prices",
          "Weekly average ships per day (bars) and weekly average Brent crude price (line), Jan 2025 to Nov 2026")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="upper left", bbox_to_anchor=(0, 1), fontsize=9)
    fig.text(0.01, 0.01, SOURCE, fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "chart_brent_vs_traffic_timeline.png")
    plt.close(fig)


def scatter():
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    for yr, g in w.groupby("year"):
        ax.scatter(g["ships_per_day"], g["brent_usd_bbl"], s=36, color=COLORS[yr], alpha=0.85,
                   edgecolor="white", linewidth=0.6, label=f"{yr} weeks")
    # least-squares trend line across all weeks
    m, b = np.polyfit(w["ships_per_day"], w["brent_usd_bbl"], 1)
    xs = np.linspace(0, w["ships_per_day"].max(), 50)
    ax.plot(xs, m * xs + b, color="#999999", linewidth=1.2, linestyle="--", label="Linear trend (all weeks)")
    ax.text(0.98, 0.95,
            f"Correlation (Pearson r), all weeks: {r_all:.2f}\n"
            f"Tankers only: {r_tank:.2f}\n"
            f"Slope: {m:+.2f} $/bbl per extra ship per day",
            transform=ax.transAxes, ha="right", va="top", fontsize=10, color=TEXT,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#dddddd"))
    ax.set_xlabel("Ships per day through Hormuz (weekly average)", color=MUTED)
    ax.set_ylabel("Brent, $ per barrel (weekly average)", color=MUTED)
    ax.yaxis.set_major_formatter(lambda v, _: f"${v:.0f}")
    ax.set_xlim(left=0)
    style(ax, "Oil prices vs Strait of Hormuz traffic",
          "Each dot is one week, Jan 2025 to Nov 2026")
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper center", fontsize=9)
    fig.text(0.01, 0.01, SOURCE, fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "chart_brent_vs_traffic_scatter.png")
    plt.close(fig)


if __name__ == "__main__":
    timeline()
    scatter()
    print(f"weeks: {len(w)}")
    print(f"Pearson r ships vs Brent, all weeks: {r_all:.3f}  (Spearman {r_spear:.3f})")
    print(f"Pearson r tankers vs Brent, all weeks: {r_tank:.3f}")
    for yr, r in r_year.items():
        print(f"Pearson r ships vs Brent within {yr}: {r:.3f}")
