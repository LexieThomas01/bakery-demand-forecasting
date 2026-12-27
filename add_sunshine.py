"""
Pull daily SUNSHINE data for San Mateo into its own file, sunshine_san_mateo.csv.
This does NOT touch daily_table_model.csv or anything the forecast uses.

Usage (same folder as daily_table_model.csv, internet needed):
    py add_sunshine.py

Weather comes from Open-Meteo (free, no account), credit: Open-Meteo.com.

Columns saved:
    sunshine_hours   hours of direct sunshine that day
    daylight_hours   hours between sunrise and sunset
    sunshine_frac    sunshine_hours / daylight_hours   (0 = grey all day, 1 = sun all day)
    cloud_cover_pct  average cloud cover for the day, 0-100 (blank if the service didn't send it)
"""
import json
import urllib.parse
import urllib.request
from datetime import date

import pandas as pd

# ------------------------------ EDIT ME ------------------------------
TABLE = "daily_table_model.csv"          # only used to find your first and last day
OUT = "sunshine_san_mateo.csv"
LAT, LON = 37.563, -122.3255             # San Mateo, CA (use the same as add_weather.py)
# ---------------------------------------------------------------------

ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
FORECAST = "https://api.open-meteo.com/v1/forecast"


def get_json(url):
    with urllib.request.urlopen(url, timeout=60) as resp:
        return json.load(resp)


def fetch(base, daily, **params):
    q = dict(latitude=LAT, longitude=LON, daily=daily, timezone="America/Los_Angeles")
    q.update(params)
    d = get_json(base + "?" + urllib.parse.urlencode(q))["daily"]
    out = pd.DataFrame({"date": pd.to_datetime(d["time"])})
    for key in daily.split(","):
        out[key] = d.get(key)
    return out


def fetch_all(base, **params):
    """Sunshine + daylight first (needed), then cloud cover on its own (nice to have)."""
    w = fetch(base, "sunshine_duration,daylight_duration", **params)
    try:
        c = fetch(base, "cloud_cover_mean", **params)
        w = w.merge(c, on="date", how="left")
    except Exception as ex:
        print(f"  (cloud cover not available from the service: {ex}; continuing without it)")
        w["cloud_cover_mean"] = float("nan")
    return w


def tidy(w):
    out = pd.DataFrame({"date": w["date"]})
    out["sunshine_hours"] = pd.to_numeric(w["sunshine_duration"], errors="coerce") / 3600.0
    out["daylight_hours"] = pd.to_numeric(w["daylight_duration"], errors="coerce") / 3600.0
    out["sunshine_frac"] = (out.sunshine_hours / out.daylight_hours).clip(0, 1)
    out["cloud_cover_pct"] = pd.to_numeric(w["cloud_cover_mean"], errors="coerce")
    num = ["sunshine_hours", "daylight_hours", "sunshine_frac", "cloud_cover_pct"]
    out[num] = out[num].round(3)
    return out


def main():
    t = pd.read_csv(TABLE, parse_dates=["date"])
    today = pd.Timestamp(date.today())
    t = t[t["date"] < today]
    start, end = t["date"].min().date(), t["date"].max().date()
    print(f"Getting sunshine for {start} to {end} ...")
    try:
        w = tidy(fetch_all(ARCHIVE, start_date=start.isoformat(), end_date=end.isoformat()))
    except Exception as e:
        raise SystemExit(f"Could not reach the weather service: {e}\n"
                         "Check your internet connection and try again.")

    missing = w[w["sunshine_hours"].isna()]["date"]
    if len(missing):
        days_back = min(92, (today - missing.min()).days + 1)
        print(f"Filling {len(missing)} recent day(s) from the forecast service ...")
        recent = tidy(fetch_all(FORECAST, past_days=days_back, forecast_days=1))
        w = (pd.concat([w, recent]).dropna(subset=["sunshine_hours"])
               .drop_duplicates("date", keep="first").sort_values("date"))

    w.to_csv(OUT, index=False)
    print(f"\nSaved {OUT}: {len(w)} days")
    print(f"Average sunshine: {w.sunshine_hours.mean():.1f} h/day ({w.sunshine_frac.mean()*100:.0f}% of daylight)")
    print(f"Very sunny days (85%+ of daylight): {int((w.sunshine_frac >= 0.85).sum())}")
    print(f"Grey days (under 25%): {int((w.sunshine_frac < 0.25).sum())}")


if __name__ == "__main__":
    main()