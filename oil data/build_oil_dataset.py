"""
CSC245 Final Project - Oil price dataset builder
Builds daily oil prices for two comparison periods:
  2025: Jan 1, 2025 -> Dec 31, 2025
  2026: Jan 1, 2026 -> Nov 30, 2026

Sources
  Global:  Brent crude spot (FRED DCOILBRENTEU) and WTI crude spot (FRED DCOILWTICO), $/barrel
           Fallback if FRED is unreachable: datasets/oil-prices on GitHub (a mirror of the same EIA series)
  NYC:     EIA New York Harbor spot prices, $/gallon (daily)
             - Conventional regular gasoline   EER_EPMRU_PF4_Y35NY_DPG
             - No. 2 heating oil               EER_EPD2F_PF4_Y35NY_DPG
           EIA New York State weekly retail regular gasoline, $/gallon   EMM_EPMR_PTE_SNY_DPG

Run:   pip install pandas openpyxl xlrd
       python build_oil_dataset.py
Output (same folder as this script):
  oil_prices_daily.csv, oil_prices_ny_retail_weekly.csv, oil_prices.xlsx
"""
from pathlib import Path
import pandas as pd

OUT = Path(__file__).resolve().parent
PERIODS = {
    "2025": ("2025-01-01", "2025-12-31"),
    "2026": ("2026-01-01", "2026-11-30"),
}
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
MIRROR = "https://raw.githubusercontent.com/datasets/oil-prices/main/data/{}-daily.csv"
EIA_XLS = "https://www.eia.gov/dnav/pet/hist_xls/{}.xls"
notes = []


def load_fred(series_id, mirror_name, col):
    """Download a FRED daily series; fall back to the GitHub mirror of the EIA data."""
    try:
        df = pd.read_csv(FRED.format(series_id), na_values=".")
        df.columns = ["date", col]  # FRED header is observation_date (or DATE), SERIES_ID
        notes.append(f"{col}: FRED {series_id}")
    except Exception as e:
        print(f"FRED unreachable for {series_id} ({e}); using GitHub mirror")
        df = pd.read_csv(MIRROR.format(mirror_name))
        df.columns = ["date", col]
        notes.append(f"{col}: EIA data via github.com/datasets/oil-prices (FRED unreachable)")
    df["date"] = pd.to_datetime(df["date"])
    df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def load_eia(series_file, col, snapshot=None):
    """Download an EIA history spreadsheet (sheet 'Data 1', 2 header rows above the column names)."""
    try:
        df = pd.read_excel(EIA_XLS.format(series_file), sheet_name="Data 1", skiprows=2)
        df = df.iloc[:, :2]
        df.columns = ["date", col]
        df["date"] = pd.to_datetime(df["date"])
        df[col] = pd.to_numeric(df[col], errors="coerce")
        notes.append(f"{col}: EIA {series_file}")
        return df
    except Exception as e:
        print(f"WARNING: could not download EIA {series_file}: {e}")
        if snapshot and (OUT / snapshot).exists():
            df = pd.read_csv(OUT / snapshot, parse_dates=["date"])
            df.columns = ["date", col]
            notes.append(f"{col}: EIA {series_file} from saved copy {snapshot} (eia.gov unreachable)")
            return df
        notes.append(f"{col}: NOT DOWNLOADED ({type(e).__name__}); rerun this script on a machine that can reach eia.gov")
        return pd.DataFrame({"date": pd.to_datetime([]), col: []})


def label_periods(df):
    """Keep only rows inside a comparison period and add period + day-of-period columns."""
    parts = []
    for name, (start, end) in PERIODS.items():
        p = df[(df["date"] >= start) & (df["date"] <= end)].copy()
        p.insert(1, "period", name)
        # days since the period start, so the two years line up on one x-axis
        p.insert(2, "day_of_period", (p["date"] - pd.Timestamp(start)).dt.days)
        parts.append(p)
    return pd.concat(parts, ignore_index=True)


# ---- 1. Download ----
brent = load_fred("DCOILBRENTEU", "brent", "brent_usd_bbl")
wti = load_fred("DCOILWTICO", "wti", "wti_usd_bbl")
nyh_gas = load_eia("EER_EPMRU_PF4_Y35NY_DPGd", "nyh_gasoline_usd_gal")
nyh_ho = load_eia("EER_EPD2F_PF4_Y35NY_DPGd", "nyh_heating_oil_usd_gal")
ny_retail = load_eia("EMM_EPMR_PTE_SNY_DPGw", "ny_retail_gasoline_usd_gal",
                     snapshot="ny_retail_gasoline_weekly_snapshot.csv")

# ---- 2. Merge daily series on date ----
daily = brent
for d in (wti, nyh_gas, nyh_ho):
    daily = daily.merge(d, on="date", how="outer")
daily = daily.sort_values("date")
daily = label_periods(daily)

# ---- 3. Clean ----
price_cols = [c for c in daily.columns if c.endswith(("_bbl", "_gal"))]
daily = daily.dropna(subset=price_cols, how="all")          # drop days with no prices at all (holidays)
daily = daily.drop_duplicates(subset="date")
daily["weekday"] = daily["date"].dt.day_name()
daily["month"] = daily["date"].dt.to_period("M").astype(str)
# daily % change within each period (first day of each period is blank)
daily["brent_pct_change"] = daily.groupby("period")["brent_usd_bbl"].pct_change(fill_method=None) * 100
daily[price_cols + ["brent_pct_change"]] = daily[price_cols + ["brent_pct_change"]].round(4)

weekly = label_periods(ny_retail.sort_values("date")).dropna(subset=["ny_retail_gasoline_usd_gal"])

# ---- 4. Summaries ----
summary = daily.groupby("period")[price_cols].agg(["count", "mean", "median", "min", "max", "std"]).round(2)
summary = summary.T.reset_index().rename(columns={"level_0": "series", "level_1": "stat"})
monthly = daily.groupby(["period", "month"])[price_cols].mean().round(2).reset_index()

missing = daily[price_cols].isna().groupby(daily["period"]).sum()
for per, (start, end) in PERIODS.items():
    sub = daily[daily["period"] == per]
    if len(sub):
        notes.append(f"Period {per}: {len(sub)} trading days, {sub['date'].min().date()} to {sub['date'].max().date()} "
                     f"(requested {start} to {end})")
notes.append("Missing values per period:\n" + missing.to_string())
notes.append("Spot prices are only published on trading days, so weekends and US holidays have no rows.")

# ---- 5. Save ----
daily["date"] = daily["date"].dt.date
weekly["date"] = weekly["date"].dt.date
daily.to_csv(OUT / "oil_prices_daily.csv", index=False)
weekly.to_csv(OUT / "oil_prices_ny_retail_weekly.csv", index=False)
with pd.ExcelWriter(OUT / "oil_prices.xlsx", engine="openpyxl") as xl:
    daily.to_excel(xl, sheet_name="Daily", index=False)
    weekly.to_excel(xl, sheet_name="NY retail weekly", index=False)
    monthly.to_excel(xl, sheet_name="Monthly averages", index=False)
    summary.to_excel(xl, sheet_name="Summary by period", index=False)
    pd.DataFrame({"notes": "\n".join(notes).split("\n")}).to_excel(xl, sheet_name="Sources and notes", index=False)
    for ws in xl.book.worksheets:
        ws.freeze_panes = "A2"
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = max(12, min(60, max(len(str(c.value or "")) for c in col) + 2))

print("\n".join(notes))
print(f"\nSaved to {OUT}")
