"""
Add daily weather for San Mateo to daily_table_calendar.csv.

Usage (same folder as daily_table_calendar.csv, internet needed):
    py add_weather.py

Weather comes from Open-Meteo (free, no account). It is used here for a
personal/school project; Open-Meteo's free service is for non-commercial use.

Adds three columns:
    temp_max_f   the day's high temperature, in Fahrenheit
    precip_in    total rain for the day, in inches
    rainy        1 if precip_in is at least RAINY_INCHES, else 0

Saves daily_table_model.csv (the table the model will use) and
weather_san_mateo.csv (a copy of the weather so you can look at it).
Days that haven't happened yet are dropped from the table.
"""
import json
import urllib.parse
import urllib.request
from datetime import date, timedelta

import pandas as pd

# ------------------------------ EDIT ME ------------------------------
SRC = "daily_table_calendar.csv"
OUT = "daily_table_model.csv"
WEATHER_OUT = "weather_san_mateo.csv"
LAT, LON = 37.563, -122.3255      # San Mateo, CA
RAINY_INCHES = 0.05               # at or above this counts as a "rainy" day
# ---------------------------------------------------------------------

ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
FORECAST = "https://api.open-meteo.com/v1/forecast"
DAILY = "temperature_2m_max,precipitation_sum"


def get_json(url):
    with urllib.request.urlopen(url, timeout=60) as resp:
        return json.load(resp)


def fetch(base, **params):
    common = dict(latitude=LAT, longitude=LON, daily=DAILY,
                  temperature_unit="fahrenheit", precipitation_unit="inch",
                  timezone="America/Los_Angeles")
    common.update(params)
    data = get_json(base + "?" + urllib.parse.urlencode(common))
    d = data["daily"]
    return pd.DataFrame({
        "date": pd.to_datetime(d["time"]),
        "temp_max_f": d["temperature_2m_max"],
        "precip_in": d["precipitation_sum"],
    })


def main():
    t = pd.read_csv(SRC, parse_dates=["date"])

    # Drop days that haven't happened yet (standing orders can be entered ahead of time).
    today = pd.Timestamp(date.today())
    future = t[t["date"] >= today]
    if len(future):
        print(f"Dropping {len(future)} day(s) that haven't happened yet:",
              ", ".join(d.strftime("%Y-%m-%d") for d in future["date"]))
    t = t[t["date"] < today].copy()

    start, end = t["date"].min().date(), t["date"].max().date()
    print(f"Getting weather for {start} to {end} ...")
    try:
        w = fetch(ARCHIVE, start_date=start.isoformat(), end_date=end.isoformat())
    except Exception as e:
        raise SystemExit(f"Could not reach the weather service: {e}\n"
                         "Check your internet connection and try again.")

    # The newest few days are often not in the archive yet; fill them from the forecast service.
    missing = w[w["temp_max_f"].isna() | w["precip_in"].isna()]["date"]
    if len(missing):
        days_back = min(92, (today - missing.min()).days + 1)
        print(f"Filling {len(missing)} recent day(s) from the forecast service ...")
        recent = fetch(FORECAST, past_days=days_back, forecast_days=1)
        w = (pd.concat([w, recent]).dropna(subset=["temp_max_f", "precip_in"])
               .drop_duplicates("date", keep="first").sort_values("date"))

    w.to_csv(WEATHER_OUT, index=False)
    t = t.merge(w, on="date", how="left")
    t["rainy"] = (t["precip_in"] >= RAINY_INCHES).astype(int)

    still = t[t["temp_max_f"].isna()]
    if len(still):
        print(f"WARNING: no weather for {len(still)} day(s):",
              ", ".join(d.strftime("%Y-%m-%d") for d in still["date"]))

    t.to_csv(OUT, index=False)
    print(f"\nSaved {OUT}: {len(t)} days, {t.shape[1]} columns")
    print(f"Saved {WEATHER_OUT}")
    print(f"High temp: {t['temp_max_f'].min():.0f} to {t['temp_max_f'].max():.0f} F "
          f"(average {t['temp_max_f'].mean():.0f})")
    print(f"Rainy days (>= {RAINY_INCHES} in): {int(t['rainy'].sum())} of {len(t)}")


if __name__ == "__main__":
    main()