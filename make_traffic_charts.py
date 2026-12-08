"""
CSC245 Final Project - Strait of Hormuz traffic charts (2025 vs 2026)
Run build_hormuz_traffic.py first; this script reads hormuz_transits_daily.csv.
Same layout and colors as ../oil_prices/make_oil_charts.py so the charts sit side by side.

Charts (PNG, saved next to this script):
  chart_hormuz_weekly_total.png   - weekly average ships per day, all vessel types, 2025 vs 2026 overlaid
  chart_hormuz_weekly_tankers.png - weekly average tankers per day, 2025 vs 2026 overlaid
Also saves hormuz_transits_weekly.csv.

Weeks start on Monday (same as the oil charts). Each point is the average daily
transit count over that week, so partial weeks at the start/end of a year are still comparable.
Run:  pip install pandas matplotlib
      python make_traffic_charts.py
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

OUT = Path(__file__).resolve().parent
YEARS = [2025, 2026]
COLORS = {2025: "#257de0", 2026: "#f47230"}       # blue = 2025, orange = 2026 (matches oil charts)
TEXT, MUTED = "#191919", "#666666"
MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
SOURCE = ("Source: IMF PortWatch daily chokepoint transits (AIS-based), Strait of Hormuz; "
          "daily counts averaged into Monday-start weeks.")

# ---------- data ----------
daily = pd.read_csv(OUT / "hormuz_transits_daily.csv", parse_dates=["date"])
cols = ["transits_total", "transits_tanker", "transits_cargo_all"]
parts = []
for yr in YEARS:
    d = daily[daily["date"].dt.year == yr].set_index("date")[cols]
    w = d.resample("W-MON", label="left", closed="left").agg(["mean", "count"])
    w.columns = [f"{c}_{s}" for c, s in w.columns]
    w = w.rename(columns={f"{c}_mean": f"{c}_per_day" for c in cols})
    w["days_in_week"] = w["transits_total_count"]
    w = w.drop(columns=[f"{c}_count" for c in cols])
    w = w[w["days_in_week"] > 0].reset_index()
    # a week that starts in late Dec of the prior year belongs on this year's Jan 1 position
    w["plot_date"] = w["date"].clip(lower=pd.Timestamp(f"{yr}-01-01"))
    w["year"] = yr
    parts.append(w)
weekly = pd.concat(parts, ignore_index=True)
weekly["day_of_year"] = weekly["plot_date"].dt.dayofyear
(weekly.drop(columns="plot_date").round({c: 2 for c in weekly.columns if c.endswith("_per_day")})
 .assign(date=weekly["date"].dt.date)
 .rename(columns={"date": "week_start"}).to_csv(OUT / "hormuz_transits_weekly.csv", index=False))


# ---------- chart helpers ----------
def style(ax, title, subtitle, ylabel):
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", color=TEXT, pad=26)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=10, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#cccccc")
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color="#eeeeee")
    ax.set_axisbelow(True)


def weekly_chart(col, title, subtitle, ylabel, fname, note=None):
    fig, ax = plt.subplots(figsize=(10, 5.4), dpi=150)
    for yr in YEARS:
        d = weekly[weekly["year"] == yr].dropna(subset=[col])
        ax.plot(d["day_of_year"], d[col], color=COLORS[yr], linewidth=2, label=str(yr))
        ax.plot(d["day_of_year"].iloc[-1], d[col].iloc[-1], "o", color=COLORS[yr],
                markersize=6, markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(f"{yr}  {d[col].iloc[-1]:.{0 if d[col].iloc[-1] >= 10 else 1}f}/day", (d["day_of_year"].iloc[-1], d[col].iloc[-1]),
                    xytext=(8, 0), textcoords="offset points", va="center", color=TEXT, fontsize=10)
    if note:
        x, y, text = note
        ax.annotate(text, (x, y), xytext=(x + 12, y + 0.1 * ax.get_ylim()[1]), fontsize=9, color=MUTED,
                    arrowprops=dict(arrowstyle="-", color="#999999", linewidth=0.8))
    month_starts = pd.date_range("2025-01-01", "2025-12-01", freq="MS").dayofyear
    ax.set_xticks(month_starts, MONTH_LABELS, ha="left")
    ax.set_xlim(1, 400)
    ax.set_ylim(bottom=0)
    style(ax, title, subtitle, ylabel)
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v:.0f}"))
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(0.9, 1))
    fig.text(0.01, 0.01, SOURCE, fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / fname)
    plt.close(fig)


if __name__ == "__main__":
    # point where 2026 traffic collapses (first week of March) for the annotation
    w26 = weekly[weekly["year"] == 2026].set_index("date")
    collapse = w26.loc[w26.index >= "2026-03-02"].iloc[0]
    weekly_chart("transits_total_per_day", "Ships crossing the Strait of Hormuz: 2026 vs 2025",
                 "Weekly average ships per day, all vessel types", "Ships per day",
                 "chart_hormuz_weekly_total.png",
                 note=(collapse["day_of_year"], collapse["transits_total_per_day"],
                       "Traffic collapses from Mar 1, 2026"))
    weekly_chart("transits_tanker_per_day", "Tankers crossing the Strait of Hormuz: 2026 vs 2025",
                 "Weekly average tankers (crude, products, LNG/LPG) per day", "Tankers per day",
                 "chart_hormuz_weekly_tankers.png")
    print(weekly.groupby("year")[["transits_total_per_day", "transits_tanker_per_day"]].describe().round(1).T)
