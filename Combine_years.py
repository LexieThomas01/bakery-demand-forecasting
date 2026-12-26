"""
Combine every daily_table_<year>.csv in this folder into one file, and list
days with unusually large PAID orders (likely one-off company orders).

Usage (in the same folder as the CSVs):
    py combine_years.py

Saves daily_table_all.csv (sorted by date, with a day_of_week column) and prints
the 15 days whose paid dozens were biggest compared with a normal day of that
same weekday and size.
"""
from pathlib import Path

import pandas as pd

files = sorted(Path(".").glob("daily_table_20??.csv"))
if not files:
    raise SystemExit("No daily_table_<year>.csv files found in this folder.")

table = pd.concat([pd.read_csv(f, parse_dates=["date"]) for f in files])
table = table.sort_values("date").reset_index(drop=True)
table["day_of_week"] = table["date"].dt.day_name()
table["paid_total_dozens"] = table["paid_regular_dozens"] + table["paid_mini_dozens"]

print("Files used:", ", ".join(f.name for f in files))
print(f"{len(table)} days, {table['date'].min().date()} to {table['date'].max().date()}")
print("Days per year:", table["date"].dt.year.value_counts().sort_index().to_dict())

# How many times bigger than the typical (median) day of the same weekday?
median = table.groupby("day_of_week")["paid_total_dozens"].transform("median")
table["x_typical"] = (table["paid_total_dozens"] / median).round(1)

top = table.sort_values("x_typical", ascending=False).head(15)
print("\nBiggest paid days compared with a normal day of that weekday:")
print(top[["date", "day_of_week", "paid_regular_dozens", "paid_mini_dozens",
           "paid_total_dozens", "x_typical"]].to_string(index=False))

table.drop(columns=["x_typical"]).to_csv("daily_table_all.csv", index=False)
print("\nSaved daily_table_all.csv")