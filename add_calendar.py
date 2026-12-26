"""
Add holiday, season and day-type columns to daily_table_all.csv.

Usage (same folder as daily_table_all.csv):
    py add_calendar.py

Saves daily_table_calendar.csv and prints a quick "how busy are my holidays" check.
Everything you might want to change is in the EDIT ME section below.
"""
from datetime import date, timedelta

import pandas as pd

SRC = "daily_table_all.csv"
OUT = "daily_table_calendar.csv"

# ------------------------------ EDIT ME ------------------------------
# Seasonal windows: (start month, day) to (end month, day), inclusive.
SEASONS = {
    "spring_busy": ((4, 15), (6, 15)),           # mid April - mid June
    "summer_break": ((6, 15), (8, 15)),          # schools out (approximate)
    "bakery_birthday": ((2, 3), (2, 4)),         # the birthday is Feb 4
    "early_december": ((12, 1), (12, 7)),        # first Saturday of Dec is the big one
}

# Lead-up windows: how many days before the holiday count as "the week leading up".
# (first day before, last day before). Thanksgiving starts at 2 because the day
# before (the eve) has its own flag.
LEAD = {
    "valentines": (1, 7),
    "easter": (1, 7),
    "mothers_day": (1, 7),
    "halloween": (1, 14),
    "thanksgiving": (2, 7),
    "christmas": (3, 9),
}

# Days we have labeled by hand. These override the automatic rules below.
MANUAL = {
    "2024-02-03": "one_time_event",    # 20th birthday giveaway
    "2026-10-29": "company_order",     # Halloween party order
    "2025-07-30": "verify",            # probably a company order
    "2025-01-16": "verify",            # probably a company order
    "2025-05-30": "verify",            # busy weekend or annual fundraiser event?
    "2025-05-12": "verify",            # house order but no sales, unknown
}
# ---------------------------------------------------------------------


def easter(y):
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = (h + l - 7 * m + 114) % 31 + 1
    return date(y, month, day)


def nth_weekday(y, month, weekday, n):
    """n-th given weekday of a month (Monday=0 ... Sunday=6)."""
    first = date(y, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def last_weekday(y, month, weekday):
    nxt = date(y + (month == 12), month % 12 + 1, 1)
    last = nxt - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def holidays(y):
    thanksgiving = nth_weekday(y, 11, 3, 4)
    return {
        "new_years": date(y, 1, 1),
        "valentines": date(y, 2, 14),
        "easter": easter(y),
        "mothers_day": nth_weekday(y, 5, 6, 2),
        "memorial_day": last_weekday(y, 5, 0),
        "fathers_day": nth_weekday(y, 6, 6, 3),
        "july_4": date(y, 7, 4),
        "labor_day": nth_weekday(y, 9, 0, 1),
        "halloween": date(y, 10, 31),
        "thanksgiving": thanksgiving,
        "thanksgiving_eve": thanksgiving - timedelta(days=1),
        "dec_23": date(y, 12, 23),
        "christmas_eve": date(y, 12, 24),
        "christmas": date(y, 12, 25),
    }


t = pd.read_csv(SRC, parse_dates=["date"])
rows = []
for d in t["date"].dt.date:
    H = holidays(d.year)
    r = {}
    for name, hd in H.items():
        r[f"{name}_day"] = int(d == hd)
    for name, (lo, hi) in LEAD.items():
        gap = (H[name] - d).days
        r[f"{name}_lead"] = int(lo <= gap <= hi)
    md = (d.month, d.day)
    for name, (start, end) in SEASONS.items():
        r[name] = int(start <= md <= end)
    rows.append(r)

flags = pd.DataFrame(rows, index=t.index)
empty = [c for c in flags.columns if flags[c].sum() == 0]   # e.g. holidays you are closed
flags = flags.drop(columns=empty)
t = pd.concat([t, flags], axis=1)

# ---- day type: what kind of day was this? ----
house = t["house_regular_dozens"] + t["house_mini_dozens"]
paid = t["paid_regular_dozens"] + t["paid_mini_dozens"]
day_type = pd.Series("normal", index=t.index)
day_type[(paid > 0) & (house == 0)] = "company_order_opening"
day_type[(house > 0) & (paid == 0)] = "closed_no_sales"
for dstr, label in MANUAL.items():
    day_type[t["date"] == pd.Timestamp(dstr)] = label
t["day_type"] = day_type
t["train_ok"] = (day_type == "normal").astype(int)   # 1 = use for training the model

t.to_csv(OUT, index=False)
print(f"Saved {OUT}: {len(t)} days, {t.shape[1]} columns")
print("Dropped all-zero columns (you are closed those days):", ", ".join(empty) or "none")
print("\nDay types:")
print(t["day_type"].value_counts().to_string())

# ---- quick check: how busy are the holidays? ----
normal = t[t["train_ok"] == 1].copy()
normal["paid_total"] = normal["paid_regular_dozens"] + normal["paid_mini_dozens"]
normal["house_total"] = normal["house_regular_dozens"] + normal["house_mini_dozens"]
med_paid = normal.groupby("day_of_week")["paid_total"].transform("median")
med_house = normal.groupby("day_of_week")["house_total"].transform("median")
normal["paid_x"] = normal["paid_total"] / med_paid
normal["house_x"] = normal["house_total"] / med_house

print("\nHow busy vs a typical day of the same weekday (1.0 = normal):")
print(f"{'flag':24s}{'days':>5s}{'orders':>8s}{'store order':>13s}")
for c in flags.columns:
    sel = normal[normal[c] == 1]
    if len(sel):
        print(f"{c:24s}{len(sel):5d}{sel['paid_x'].mean():8.1f}{sel['house_x'].mean():13.1f}")