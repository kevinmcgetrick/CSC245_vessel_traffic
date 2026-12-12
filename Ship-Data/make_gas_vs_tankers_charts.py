"""
CSC245 Final Project - New York gasoline vs Strait of Hormuz tankers (and how it compares to Brent)
Reads ../oil_prices/oil_prices_daily.csv, ../oil_prices/oil_prices_ny_retail_weekly.csv and
hormuz_transits_daily.csv (run the builder scripts first).

Idea: when tanker traffic through Hormuz collapsed in March 2026, both prices rose, but NY retail gasoline
rose less and moved less than the global crude price (Brent). US domestic crude and refining cushion NY.

Charts (PNG, saved next to this script):
  chart_nygas_vs_tankers_timeline.png - top: % change vs the same week of 2025 for Brent and NY gas;
                                        bottom: tankers per day through Hormuz, 2026 vs 2025
  chart_nygas_vs_tankers_scatter.png  - each week: tankers/day (x) vs price relative to its 2025 average (y),
                                        Brent and NY gas with separate trend lines and correlations
Also saves nygas_brent_tankers_weekly.csv and prints the summary numbers.

Comparing with the same week of 2025 removes the normal summer rise in gasoline prices.
Weeks start on Monday (EIA surveys NY gasoline on Mondays). Brent and tankers are weekly averages.
Run:  pip install pandas matplotlib
      python make_gas_vs_tankers_charts.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

OUT = Path(__file__).resolve().parent
OIL_DIR = OUT.parent / "oil_prices"
BRENT_C, GAS_C, TANK_C, TANK25_C = "#191919", "#6a4ce2", "#9ec5f0", "#257de0"
TEXT, MUTED = "#191919", "#666666"
SOURCE = ("Sources: EIA weekly NY retail regular gasoline (EMM_EPMR_PTE_SNY_DPG); Brent spot (EIA / FRED DCOILBRENTEU); "
          "IMF PortWatch Hormuz tanker transits (AIS). Monday-start weeks.")

# ---------- data ----------
oil = pd.read_csv(OIL_DIR / "oil_prices_daily.csv", parse_dates=["date"])
gas = pd.read_csv(OIL_DIR / "oil_prices_ny_retail_weekly.csv", parse_dates=["date"])
ships = pd.read_csv(OUT / "hormuz_transits_daily.csv", parse_dates=["date"])


def weekly_mean(df, col):
    return df.set_index("date")[col].resample("W-MON", label="left", closed="left").mean()


w = pd.concat([weekly_mean(oil, "brent_usd_bbl").rename("brent"),
               gas.set_index("date")["ny_retail_gasoline_usd_gal"].rename("ny_gas"),
               weekly_mean(ships, "transits_tanker").rename("tankers")], axis=1)
w = w[(w.index >= "2025-01-01")].dropna(how="all")
iso = w.index.isocalendar()
w["year"], w["week"] = iso["year"].values, iso["week"].values

# % change vs the same ISO week of 2025
base = w[w["year"] == 2025].set_index("week")[["brent", "ny_gas", "tankers"]]
w26 = w[w["year"] == 2026].copy()
for c in ["brent", "ny_gas", "tankers"]:
    w26[f"{c}_yoy_pct"] = (w26[c] / w26["week"].map(base[c]) - 1) * 100
    w26[f"{c}_2025_same_week"] = w26["week"].map(base[c])
# price relative to its own 2025 average (for the scatter)
avg25 = w[w["year"] == 2025][["brent", "ny_gas"]].mean()
w["brent_vs_2025avg_pct"] = (w["brent"] / avg25["brent"] - 1) * 100
w["ny_gas_vs_2025avg_pct"] = (w["ny_gas"] / avg25["ny_gas"] - 1) * 100

after = w26[(w26.index >= "2026-03-02")].dropna(subset=["brent_yoy_pct", "ny_gas_yoy_pct", "tankers_yoy_pct"])
summary = pd.DataFrame({
    "Brent": [after["brent_yoy_pct"].mean(), after["brent_yoy_pct"].max(), after["brent_yoy_pct"].std()],
    "NY gasoline": [after["ny_gas_yoy_pct"].mean(), after["ny_gas_yoy_pct"].max(), after["ny_gas_yoy_pct"].std()],
    "Tankers": [after["tankers_yoy_pct"].mean(), after["tankers_yoy_pct"].min(), after["tankers_yoy_pct"].std()],
}, index=["mean % vs 2025 (Mar-Nov 2026)", "peak % (min for tankers)", "week-to-week spread (std, pts)"]).round(1)

sc = w.dropna(subset=["tankers", "brent", "ny_gas"])
fits = {}
for col, name in [("brent_vs_2025avg_pct", "Brent"), ("ny_gas_vs_2025avg_pct", "NY gasoline")]:
    m, b = np.polyfit(sc["tankers"], sc[col], 1)
    fits[name] = dict(slope=m, intercept=b, r=sc["tankers"].corr(sc[col]))

out = w.join(w26[[c for c in w26.columns if c.endswith(("_yoy_pct", "_same_week"))]])
out.round(3).rename_axis("week_start").reset_index().assign(
    week_start=lambda d: d["week_start"].dt.date).to_csv(OUT / "nygas_brent_tankers_weekly.csv", index=False)


# ---------- chart helpers ----------
def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#cccccc")
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color="#eeeeee")
    ax.set_axisbelow(True)


def timeline():
    fig, (ax, axb) = plt.subplots(2, 1, figsize=(11, 7.2), dpi=150, sharex=True,
                                  gridspec_kw=dict(height_ratios=[2.2, 1], hspace=0.12))
    d = w26.dropna(subset=["brent_yoy_pct"])
    g = w26.dropna(subset=["ny_gas_yoy_pct"])
    ax.fill_between(g.index, g["ny_gas_yoy_pct"], d["brent_yoy_pct"].reindex(g.index),
                    where=d["brent_yoy_pct"].reindex(g.index) > g["ny_gas_yoy_pct"],
                    color="#dddddd", alpha=0.7, linewidth=0, label="Gap: how much NY gas was cushioned")
    ax.plot(d.index, d["brent_yoy_pct"], color=BRENT_C, linewidth=2.2, label="Brent crude (global)")
    ax.plot(g.index, g["ny_gas_yoy_pct"], color=GAS_C, linewidth=2.2, label="New York retail gasoline")
    ax.axhline(0, color="#999999", linewidth=1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%")
    ax.set_ylabel("Price vs same week of 2025", color=MUTED)
    for a in (ax, axb):
        a.axvline(pd.Timestamp("2026-03-01"), color="#999999", linestyle="--", linewidth=1)
        style(a)
    ax.text(pd.Timestamp("2026-03-05"), -8, "Mar 1: Hormuz tanker\ntraffic collapses",
            fontsize=9, color=MUTED, va="top")
    ax.text(0.99, 0.04,
            f"Mar to Nov 2026, average vs 2025:  Brent {summary.loc[summary.index[0], 'Brent']:+.0f}%   "
            f"NY gas {summary.loc[summary.index[0], 'NY gasoline']:+.0f}%\n"
            f"Peak:  Brent {summary.loc[summary.index[1], 'Brent']:+.0f}%   "
            f"NY gas {summary.loc[summary.index[1], 'NY gasoline']:+.0f}%",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9.5, color=TEXT,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#dddddd"))
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.set_title("NY gasoline rose with the Hormuz shutdown, but less than global crude",
                 loc="left", fontsize=14, fontweight="bold", color=TEXT, pad=26)
    ax.text(0, 1.03, "Top: 2026 price change vs the same week of 2025.  Bottom: tankers crossing the Strait of Hormuz.",
            transform=ax.transAxes, fontsize=10, color=MUTED)

    t = w26.dropna(subset=["tankers"])
    axb.bar(t.index, t["tankers"], width=6, align="edge", color=TANK_C, label="2026 tankers per day")
    axb.plot(t.index + pd.Timedelta(days=3), t["tankers_2025_same_week"], color=TANK25_C, linewidth=1.5,
             label="2025, same week")
    axb.set_ylabel("Tankers per day", color=MUTED)
    axb.set_ylim(0, 70)
    axb.legend(frameon=False, loc="upper right", fontsize=9, ncol=2)
    axb.xaxis.set_major_locator(mdates.MonthLocator())
    axb.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axb.set_xlim(pd.Timestamp("2025-12-29"), pd.Timestamp("2026-12-01"))
    fig.text(0.01, 0.01, SOURCE, fontsize=7.5, color=MUTED)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.08)
    fig.savefig(OUT / "chart_nygas_vs_tankers_timeline.png")
    plt.close(fig)


def scatter():
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    xs = np.linspace(0, sc["tankers"].max(), 50)
    for col, name, color in [("brent_vs_2025avg_pct", "Brent", BRENT_C),
                             ("ny_gas_vs_2025avg_pct", "NY gasoline", GAS_C)]:
        f = fits[name]
        ax.scatter(sc["tankers"], sc[col], s=30, color=color, alpha=0.55 if name == "Brent" else 0.8,
                   edgecolor="white", linewidth=0.5)
        ax.plot(xs, f["slope"] * xs + f["intercept"], color=color, linewidth=2,
                label=f"{name}:  r = {f['r']:.2f},  {-f['slope'] * 10:+.1f} pts per 10 fewer tankers/day")
    ax.axhline(0, color="#999999", linewidth=1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%")
    ax.set_xlabel("Tankers per day through Hormuz (weekly average)", color=MUTED)
    ax.set_ylabel("Price vs its 2025 average", color=MUTED)
    ax.set_xlim(left=0)
    style(ax)
    ax.set_title("Fewer tankers, higher prices, with a flatter line for NY gasoline",
                 loc="left", fontsize=14, fontweight="bold", color=TEXT, pad=26)
    ax.text(0, 1.02, "Each dot is one week, Jan 2025 to Nov 2026. A flatter line means prices react less to lost tankers.",
            transform=ax.transAxes, fontsize=10, color=MUTED)
    ax.legend(frameon=False, loc="upper right", fontsize=9.5)
    fig.text(0.01, 0.01, SOURCE, fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "chart_nygas_vs_tankers_scatter.png")
    plt.close(fig)


if __name__ == "__main__":
    timeline()
    scatter()
    print(summary, "\n")
    for name, f in fits.items():
        print(f"{name}: r = {f['r']:.3f}, slope = {f['slope']:.3f} pct-pts per tanker/day")
