"""
CSC245 Final Project - Strait of Hormuz vessel traffic dataset builder
Builds daily ship transit counts through the Strait of Hormuz for two comparison periods
(the same periods and column layout as ../oil_prices/build_oil_dataset.py):
  2025: Jan 1, 2025 -> Dec 31, 2025
  2026: Jan 1, 2026 -> Nov 30, 2026

Source
  IMF PortWatch "Daily Chokepoint Transit Calls and Trade Volume Estimates"
  https://portwatch.imf.org/  (ArcGIS layer Daily_Chokepoints_Data, chokepoint "Strait of Hormuz")
  Counts are ships crossing the chokepoint per day, derived from AIS (satellite ship transponder) data.
  capacity_* columns are estimated deadweight tonnage (metric tons) of the ships that crossed.

Run:   pip install pandas openpyxl
       python build_hormuz_traffic.py
Output (same folder as this script):
  portwatch_hormuz_raw.csv   (untouched download, both periods)
  hormuz_transits_daily.csv  (cleaned, one row per day, joins to oil_prices_daily.csv on date)
  hormuz_transits.xlsx       (daily, monthly, summary, notes)
If PortWatch can't be reached, the script rebuilds everything from the saved portwatch_hormuz_raw.csv.
"""
import json
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent
PERIODS = {
    "2025": ("2025-01-01", "2025-12-31"),
    "2026": ("2026-01-01", "2026-11-30"),
}
LAYER = ("https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services/"
         "Daily_Chokepoints_Data/FeatureServer/0/query")
CHOKEPOINT = "Strait of Hormuz"
notes = []


def fetch_portwatch():
    """Download every daily row for the Strait of Hormuz, 1,000 rows per request."""
    rows, offset = [], 0
    while True:
        params = {
            "where": f"portname='{CHOKEPOINT}'",
            "outFields": "*",
            "orderByFields": "ObjectId",
            "resultOffset": offset,
            "resultRecordCount": 1000,
            "f": "json",
        }
        url = LAYER + "?" + urllib.parse.urlencode(params)
        with urllib.request.urlopen(url, timeout=60) as r:
            data = json.load(r)
        if "error" in data:
            raise RuntimeError(data["error"])
        feats = [f["attributes"] for f in data.get("features", [])]
        rows += feats
        if not feats or not data.get("exceededTransferLimit"):
            break
        offset += len(feats)
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"No rows returned for {CHOKEPOINT}")
    # the date field is epoch milliseconds in the ArcGIS layer (or text in some exports)
    if pd.api.types.is_numeric_dtype(df["date"]):
        df["date"] = pd.to_datetime(df["date"], unit="ms")
    else:
        df["date"] = pd.to_datetime(df["date"])
    df["date"] = df["date"].dt.normalize()
    notes.append(f"Source: IMF PortWatch Daily_Chokepoints_Data, portname = {CHOKEPOINT}")
    notes.append(f"Latest date available in PortWatch when this ran: {df['date'].max().date()}")
    return df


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


# ---- 1. Download (fall back to the saved raw file) ----
RAW = OUT / "portwatch_hormuz_raw.csv"
try:
    raw = fetch_portwatch()
    keep_raw = label_periods(raw)[["date", *[c for c in raw.columns if c.startswith(("n_", "capacity"))]]]
    keep_raw.assign(date=keep_raw["date"].dt.date).to_csv(RAW, index=False)
except Exception as e:
    print(f"PortWatch unreachable ({e}); using saved {RAW.name}")
    raw = pd.read_csv(RAW, parse_dates=["date"])
    notes.append(f"Source: IMF PortWatch Daily_Chokepoints_Data, {CHOKEPOINT}, from saved {RAW.name}")

# ---- 2. Select and rename columns ----
count_map = {
    "n_total": "transits_total",
    "n_tanker": "transits_tanker",
    "n_container": "transits_container",
    "n_dry_bulk": "transits_dry_bulk",
    "n_general_cargo": "transits_general_cargo",
    "n_roro": "transits_roro",
    "n_cargo": "transits_cargo_all",      # container + dry bulk + general cargo + roro
}
cap_map = {
    "capacity": "capacity_total_dwt",
    "capacity_tanker": "capacity_tanker_dwt",
    "capacity_cargo": "capacity_cargo_dwt",
}
keep = {k: v for k, v in {**count_map, **cap_map}.items() if k in raw.columns}
df = raw[["date", *keep]].rename(columns=keep)
df = df.sort_values("date").drop_duplicates(subset="date", keep="last")

# ---- 3. Clean ----
df = label_periods(df)
count_cols = [c for c in df.columns if c.startswith("transits_")]
cap_cols = [c for c in df.columns if c.startswith("capacity_")]
df[count_cols] = df[count_cols].apply(pd.to_numeric, errors="coerce").astype("Int64")
df[cap_cols] = df[cap_cols].apply(pd.to_numeric, errors="coerce").round(0)
if {"transits_total", "transits_tanker"} <= set(df.columns):
    # "other" = everything that is not a tanker (cargo ships of all kinds)
    df["transits_non_tanker"] = df["transits_total"] - df["transits_tanker"]
    df["tanker_share_pct"] = (df["transits_tanker"] / df["transits_total"] * 100).round(2)
df["weekday"] = df["date"].dt.day_name()
df["month"] = df["date"].dt.to_period("M").astype(str)
df["transits_total_7d_avg"] = (df.groupby("period")["transits_total"]
                               .transform(lambda s: s.astype(float).rolling(7, min_periods=1).mean()).round(2))

# ---- 4. Gap check and summaries ----
for per, (start, end) in PERIODS.items():
    sub = df[df["period"] == per]
    expected = pd.date_range(start, end, freq="D")
    missing = expected.difference(sub["date"])
    if len(sub):
        notes.append(f"Period {per}: {len(sub)} days with data, {sub['date'].min().date()} to "
                     f"{sub['date'].max().date()} (requested {start} to {end}, {len(expected)} days)")
    else:
        notes.append(f"Period {per}: NO DATA")
    if len(missing):
        notes.append(f"  Period {per} missing {len(missing)} days, first {missing[0].date()}, last {missing[-1].date()}")
notes.append("PortWatch updates weekly and usually lags about a week, so the newest days may be missing or revised.")
notes.append("Counts come from AIS. Ships that switch off their transponders (dark shipping) are not counted.")
notes.append("Unlike oil prices, transits are counted every day, including weekends and holidays.")

stat_cols = count_cols + cap_cols
summary = (df.groupby("period")[stat_cols].agg(["count", "sum", "mean", "median", "min", "max", "std"])
           .astype(float).round(2).T.reset_index()
           .rename(columns={"level_0": "series", "level_1": "stat"}))
monthly = df.groupby(["period", "month"])[stat_cols].mean().astype(float).round(2).reset_index()
monthly_totals = df.groupby(["period", "month"])[count_cols].sum().reset_index()

# ---- 5. Save ----
df["date"] = df["date"].dt.date
df.to_csv(OUT / "hormuz_transits_daily.csv", index=False)
with pd.ExcelWriter(OUT / "hormuz_transits.xlsx", engine="openpyxl") as xl:
    df.to_excel(xl, sheet_name="Daily", index=False)
    monthly.to_excel(xl, sheet_name="Monthly averages", index=False)
    monthly_totals.to_excel(xl, sheet_name="Monthly totals", index=False)
    summary.to_excel(xl, sheet_name="Summary by period", index=False)
    pd.DataFrame({"notes": "\n".join(notes).split("\n")}).to_excel(xl, sheet_name="Sources and notes", index=False)
    for ws in xl.book.worksheets:
        ws.freeze_panes = "A2"
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = max(12, min(70, max(len(str(c.value or "")) for c in col) + 2))

print("\n".join(notes))
print(f"\nSaved to {OUT}")
