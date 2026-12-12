"""
CSC245 Final Project - oil price charts (2025 vs 2026)
Run build_oil_dataset.py first; this script reads its output files.

Charts (PNG, saved next to this script):
  chart_ny_retail_gas_weekly.png - weekly NY retail regular gasoline, 2025 vs 2026 overlaid
  chart_brent_weekly.png         - weekly average Brent crude (global price), 2025 vs 2026 overlaid
  chart_yoy_change.png           - % change vs same month of 2025, Brent and NY gas (Jan-Nov)
Also saves oil_prices_weekly.csv and oil_prices_monthly_averages.csv.

Weeks start on Monday, matching EIA's weekly gasoline survey dates.
Run:  pip install pandas matplotlib
      python make_oil_charts.py
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

OUT = Path(__file__).resolve().parent
YEARS = [2025, 2026]
COLORS = {2025: "#257de0", 2026: "#f47230"}       # blue = 2025, orange = 2026
TEXT, MUTED = "#191919", "#666666"
MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# ---------- data ----------
daily = pd.read_csv(OUT / "oil_prices_daily.csv", parse_dates=["date"])
gas = pd.read_csv(OUT / "oil_prices_ny_retail_weekly.csv", parse_dates=["date"])

# Brent: average the daily prices in each Monday-start week
brent_w = (daily.set_index("date")["brent_usd_bbl"]
           .resample("W-MON", label="left", closed="left").mean().dropna().reset_index())
weekly = brent_w.merge(gas[["date", "ny_retail_gasoline_usd_gal"]], on="date", how="outer").sort_values("date")
weekly = weekly[weekly["date"].dt.year.isin(YEARS)]
weekly["year"] = weekly["date"].dt.year
weekly["week_of_year"] = weekly["date"].dt.isocalendar().week.astype(int)
# x position = day of year, so both years share one Jan-Dec axis
weekly["day_of_year"] = weekly["date"].dt.dayofyear
weekly.round(3).assign(date=weekly["date"].dt.date).to_csv(OUT / "oil_prices_weekly.csv", index=False)

monthly = (daily.assign(year=daily["date"].dt.year, month=daily["date"].dt.month)
           .groupby(["year", "month"])["brent_usd_bbl"].mean().unstack("year"))
gas_m = (gas.assign(year=gas["date"].dt.year, month=gas["date"].dt.month)
         .groupby(["year", "month"])["ny_retail_gasoline_usd_gal"].mean().unstack("year"))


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


def weekly_chart(col, title, subtitle, ylabel, fmt, source, fname):
    fig, ax = plt.subplots(figsize=(10, 5.4), dpi=150)
    for yr in YEARS:
        d = weekly[(weekly["year"] == yr)].dropna(subset=[col])
        ax.plot(d["day_of_year"], d[col], color=COLORS[yr], linewidth=2, label=str(yr))
        ax.plot(d["day_of_year"].iloc[-1], d[col].iloc[-1], "o", color=COLORS[yr],
                markersize=6, markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(f"{yr}  {fmt(d[col].iloc[-1])}", (d["day_of_year"].iloc[-1], d[col].iloc[-1]),
                    xytext=(8, 0), textcoords="offset points", va="center", color=TEXT, fontsize=10)
    month_starts = pd.date_range("2025-01-01", "2025-12-01", freq="MS").dayofyear
    ax.set_xticks(month_starts, MONTH_LABELS, ha="left")
    ax.set_xlim(1, 400)
    style(ax, title, subtitle, ylabel)
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: fmt(v)))
    ax.legend(frameon=False, loc="upper left")
    fig.text(0.01, 0.01, source, fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / fname)
    plt.close(fig)


def yoy_chart():
    months = range(1, 12)  # Jan-Nov (no Dec 2026 yet)
    yoy = pd.DataFrame({
        "Brent crude": (monthly[2026] / monthly[2025] - 1) * 100,
        "NY retail gasoline": (gas_m[2026] / gas_m[2025] - 1) * 100,
    }).reindex(months)
    fig, ax = plt.subplots(figsize=(10, 5.4), dpi=150)
    w = 0.38
    for i, (col, color) in enumerate([("Brent crude", "#00b894"), ("NY retail gasoline", "#6a4ce2")]):
        xs = [m + (i - 0.5) * w for m in range(len(months))]
        bars = ax.bar(xs, yoy[col].values, width=w - 0.04, color=color, label=col)
        for b, v in zip(bars, yoy[col].values):
            if pd.notna(v) and abs(v) >= 25:          # label only the big moves
                ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:+.0f}%",
                        ha="center", fontsize=8, color=TEXT)
    ax.axhline(0, color="#999999", linewidth=1)
    ax.set_xticks(range(len(months)), MONTH_LABELS[:11])
    style(ax, "2026 prices vs the same month in 2025",
          "Percent change in the monthly average price, year over year", "Change vs 2025")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.legend(frameon=False, loc="upper left")
    fig.text(0.01, 0.01, "Sources: Brent - EIA/FRED DCOILBRENTEU; NY gasoline - EIA weekly retail survey "
             "(EMM_EPMR_PTE_SNY_DPG).", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "chart_yoy_change.png")
    plt.close(fig)
    return yoy


if __name__ == "__main__":
    weekly_chart("ny_retail_gasoline_usd_gal", "New York retail gasoline: 2026 vs 2025",
                 "Weekly price of regular gasoline, dollars per gallon", "$ per gallon",
                 lambda v: f"${v:.2f}",
                 "Source: EIA weekly New York retail gasoline price (EMM_EPMR_PTE_SNY_DPG), surveyed each Monday.",
                 "chart_ny_retail_gas_weekly.png")
    weekly_chart("brent_usd_bbl", "Global crude oil (Brent): 2026 vs 2025",
                 "Weekly average spot price, dollars per barrel", "$ per barrel",
                 lambda v: f"${v:.0f}",
                 "Source: Brent spot price (EIA / FRED DCOILBRENTEU), daily prices averaged into Monday-start weeks.",
                 "chart_brent_weekly.png")
    yoy = yoy_chart()
    table = pd.concat({"brent_usd_bbl": monthly, "ny_gas_usd_gal": gas_m}, axis=1).round(3)
    table.index = MONTH_LABELS[:len(table)]
    table.to_csv(OUT / "oil_prices_monthly_averages.csv")
    print(table, "\n\nYoY % change:\n", yoy.round(1))
