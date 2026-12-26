"""
The LEAST popular flavors from customer orders: a menu-decision helper.

Usage (same folder as load_qb_detail.py), any number of years:
    py least_popular_flavors.py "DetailedMini2023.xlsm" "DetailedReg2023.xlsm"
    py least_popular_flavors.py DetailedMini2023.xlsm DetailedReg2023.xlsm DetailedMini2024.xlsm DetailedReg2024.xlsm

Fair comparison: a flavor that ran for one month can't match one on the menu all
year, so flavors are ranked on sales PER MONTH ON THE MENU, adjusted for how busy
those months were:

    share of month = (flavor's dozens in a month) / (all flavor dozens that month)
                     averaged over the months the flavor was on the menu.

A month counts as "on the menu" if the flavor sold MIN_MONTH_DOZENS or more in it.
Classic = on the menu in more than MAX_MONTHS_MONTHLY months of a year; monthly = 3 or fewer.
Leave-outs: EXCLUDE_FLAVORS (by name) and MIN_SELLING_DAYS (short runs, like a one-week flavor)
only hide a flavor from the ranking. Its sales still count in each month's total.
Customer orders only (priced lines; store order, samplers boxes and comps left out).
Quantities are DOZENS. The data stays on your computer.

Writes: least_popular_flavors.csv (every flavor, every year), least_popular_flavors.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

from load_qb_detail import load_detail

# ---------------- EDIT ME ----------------
BOTTOM_N = 20             # flavors in the picture
MIN_MONTH_DOZENS = 2.0    # a month needs this many dozens to count as "on the menu"
MIN_ORDERS = 3            # a flavor must be ordered at least this many times in a month (order lines) to count as
                          # "on the menu" that month. Stops one stray order from putting a flavor in the wrong month. 0 = off
MAX_MONTHS_MONTHLY = 3    # on the menu this many months or fewer in a year = monthly flavor
MIN_MONTHS_TO_RANK = 1    # skip flavors that were on the menu fewer months than this
MIN_RUN_DOZENS = 5.0      # a flavor-year under this many dozens is a test or special order: listed, not ranked
MIN_SELLING_DAYS = 10     # a flavor-year with sales on fewer days than this (about 2 open weeks) is left out
                          # automatically: catches one-week flavors. Set 0 to turn off.
EXCLUDE_FLAVORS = [       # flavors to leave out BY NAME (capital letters don't matter), e.g. one-week specials
    # "Firecracker Confetti",
    # "Cinnamon Coffee Cake",
]
SAMPLER_WORD = "Sampler"
STRIP_NOTES = True        # "Hot Cocoa (Signature Decoration Only)" -> "Hot Cocoa"
MERGE = {                 # {"name as printed": "name to use"}
    # "Chocolate Biscoff": "Biscoff Cookie",
}
# ------------------------------------------

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
CLASSIC_C, MONTHLY_C = "#2a6f97", "#d1495b"


def clean_name(name):
    name = str(name).strip()
    if STRIP_NOTES and " (" in name:
        name = name.split(" (")[0].strip()
    return MERGE.get(name, name)


def load_orders(paths):
    parts = []
    for p in paths:
        if "sampler" in Path(p).name.lower():
            print(f"Skipping {Path(p).name} (the store-order file is not customer orders).")
            continue
        lines, total = load_detail(p)
        mine = lines["qty"].sum()
        flag = "" if total is None or abs(mine - total) < 1e-6 else f"  <-- QuickBooks says {total}"
        print(f"{Path(p).name}: {len(lines)} lines, {mine:g} dozen{flag}")
        parts.append(lines)
    if not parts:
        sys.exit("No Mini/Regular files given.")
    return pd.concat(parts, ignore_index=True)


def analyze(lines):
    d = lines[lines["size"].isin(["Mini", "Regular"]) & (lines["price"] > 0)].copy()
    d["flavor"] = d["flavor"].map(clean_name)
    d = d[~d["flavor"].str.contains(SAMPLER_WORD, case=False)]
    d["year"], d["month"] = d["date"].dt.year, d["date"].dt.month

    fm = d.groupby(["flavor", "year", "month"]).agg(qty=("qty", "sum"), orders=("qty", "size")).reset_index()
    month_total = d.groupby(["year", "month"])["qty"].sum().rename("month_total")
    fm = fm.join(month_total, on=["year", "month"])
    fm["share"] = 100 * fm["qty"] / fm["month_total"]
    on = fm[(fm["qty"] >= MIN_MONTH_DOZENS) & (fm["orders"] >= MIN_ORDERS)]

    g = on.groupby(["flavor", "year"]).agg(months_on_menu=("month", "nunique"), dozens_on_menu=("qty", "sum"),
                                            share_of_month=("share", "mean"))
    g["dz_per_month"] = g["dozens_on_menu"] / g["months_on_menu"]
    g["type"] = g["months_on_menu"].map(lambda n: "monthly" if n <= MAX_MONTHS_MONTHLY else "classic")
    mini = d[d["size"] == "Mini"].groupby(["flavor", "year"])["qty"].sum()
    allq = d.groupby(["flavor", "year"])["qty"].sum().rename("dozens_all")
    sdays = d.groupby(["flavor", "year"])["date"].nunique().rename("selling_days")
    g = g.join(sdays).join(allq).join(mini.rename("mini_dz")).fillna({"mini_dz": 0}).reset_index()
    g["mini_pct"] = 100 * g["mini_dz"] / g["dozens_all"]
    g["ran_in"] = g.apply(lambda r: "all year" if r.type == "classic" and r.months_on_menu >= 11 else "/".join(
        MONTHS[m - 1] for m in sorted(on[(on.flavor == r.flavor) & (on.year == r.year)]["month"])), axis=1)
    return d, g


def main(paths):
    d, g = analyze(load_orders(paths))
    years = sorted(d["year"].unique())
    g = g[g["months_on_menu"] >= MIN_MONTHS_TO_RANK]
    # leave-outs only hide a flavor from the RANKING; its sales still count in each month's total
    names = {n.strip().lower() for n in EXCLUDE_FLAVORS}
    seen = {f.lower() for f in g["flavor"]}
    for n in sorted(names - seen):
        print(f"Note: EXCLUDE_FLAVORS has '{n}' but no flavor has that name (check spelling).")
    by_name = g[g["flavor"].str.lower().isin(names)]
    g = g[~g["flavor"].str.lower().isin(names)]
    short = g[g["selling_days"] < MIN_SELLING_DAYS]
    g = g[g["selling_days"] >= MIN_SELLING_DAYS]
    if not by_name.empty:
        print("Left out by name: " + ", ".join(sorted(by_name["flavor"].unique())))
    if not short.empty:
        print(f"Left out, sold on fewer than {MIN_SELLING_DAYS} days in a year (short runs): "
              + ", ".join(f"{r.flavor} ({r.selling_days} days)" + (f" {r.year}" if len(years) > 1 else "")
                          for r in short.itertuples()))
    tiny = g[g["dozens_on_menu"] < MIN_RUN_DOZENS]
    g = g[g["dozens_on_menu"] >= MIN_RUN_DOZENS]
    if not tiny.empty:
        print(f"Left out of the ranking, under {MIN_RUN_DOZENS:g} dz in a year (probably tests or special orders): "
              + ", ".join(f"{r.flavor} ({r.dozens_on_menu:.1f})" + (f" {r.year}" if len(years) > 1 else "")
                          for r in tiny.itertuples()))

    # one row per flavor: average over the years it ran
    one = g.groupby("flavor").agg(type=("type", "first"), years_run=("year", "nunique"),
                                  months_on_menu=("months_on_menu", "mean"), ran_in=("ran_in", "first"),
                                  dozens=("dozens_on_menu", "sum"), dz_per_month=("dz_per_month", "mean"),
                                  share_of_month=("share_of_month", "mean"), mini_pct=("mini_pct", "mean"))
    one["dozens"] = one["dozens"] / len(years)         # dozens per year on average
    one = one.sort_values("share_of_month")
    one["rank_from_bottom"] = range(1, len(one) + 1)
    # per-year columns so a decline is visible
    if len(years) > 1:
        yr = g.pivot_table(index="flavor", columns="year", values="share_of_month")
        yr.columns = [f"share_{c}" for c in yr.columns]
        one = one.join(yr)
    one.round(2).to_csv("least_popular_flavors.csv")
    g.round(2).to_csv("least_popular_flavors_by_year.csv", index=False)

    n_c, n_m = int((one["type"] == "classic").sum()), int((one["type"] == "monthly").sum())
    print(f"\n{len(one)} flavors ranked ({n_c} classic, {n_m} monthly).")
    cols = ["type", "ran_in", "months_on_menu", "dz_per_month", "share_of_month", "mini_pct"]
    bot = one.head(BOTTOM_N)
    print(f"\nBottom {BOTTOM_N} (share of month = sales per month on the menu, adjusted for busy months):")
    print(bot[cols].round(1).to_string())

    cl = one[one["type"] == "classic"].head(8)
    print("\nWeakest CLASSICS (on the menu all year, so these take a slot every month):")
    print(cl[cols].round(1).to_string())
    mo = one[one["type"] == "monthly"]
    print(f"\nMonthly flavors: median share of month {mo['share_of_month'].median():.1f}% "
          f"(top quarter starts at {mo['share_of_month'].quantile(.75):.1f}%).")
    print(f"Classics: median {one[one['type'] == 'classic']['share_of_month'].median():.1f}%.")
    if len(years) > 1:
        sc = [c for c in one.columns if c.startswith("share_")][-2:]
        both = one.dropna(subset=sc)
        if not both.empty:
            both = both.assign(change=both[sc[1]] - both[sc[0]]).sort_values("change")
            print(f"\nBiggest drops from {sc[0][6:]} to {sc[1][6:]} (share of month, points):")
            print(both[["type", sc[0], sc[1], "change"]].head(8).round(1).to_string())

    # ---- picture
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(17, 8.5), gridspec_kw={"width_ratios": [1.25, 1]})
    b = bot.iloc[::-1]
    a1.barh(b.index, b["share_of_month"], color=[CLASSIC_C if t == "classic" else MONTHLY_C for t in b["type"]])
    for y, (n, r) in enumerate(b.iterrows()):
        a1.text(r["share_of_month"] + one["share_of_month"].max() * 0.004, y,
                f"{r['share_of_month']:.1f}%  |  {r['ran_in']}  |  {r['dz_per_month']:.1f} dz/mo  |  "
                f"{r['mini_pct']:.0f}% mini", va="center", fontsize=8.5)
    a1.set_xlim(0, b["share_of_month"].max() * 3.2)
    a1.set_xlabel("avg share of the month's flavor dozens, over the months it was on the menu")
    a1.set_title(f"The {len(b)} least popular flavors", loc="left", fontsize=13)
    a1.legend(handles=[Patch(color=CLASSIC_C, label="classic (on the menu most of the year)"),
                       Patch(color=MONTHLY_C, label="monthly (3 months or fewer)")],
              frameon=False, loc="upper right")

    # right: every classic (they hold a slot all year), against the typical monthly flavor
    c = one[one["type"] == "classic"].sort_values("share_of_month")
    a2.barh(c.index, c["share_of_month"], color=CLASSIC_C)
    med = one[one["type"] == "monthly"]["share_of_month"].median()
    a2.axvline(med, color=MONTHLY_C, ls="--", lw=1.5)
    a2.text(med + 0.15, 2, f"typical monthly flavor\nwhile it runs ({med:.1f}%)", color=MONTHLY_C,
            fontsize=9, va="center")
    for y, (n, r) in enumerate(c.iterrows()):
        a2.text(r["share_of_month"] + c["share_of_month"].max() * 0.01, y,
                f"{r['dz_per_month']:.0f} dz/mo", va="center", fontsize=8)
    a2.set_xlabel("avg share of the month's flavor dozens")
    a2.set_title("All classics, weakest first (each holds a slot every month)", loc="left", fontsize=13)
    for ax in (a1, a2):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.suptitle(f"Flavor sales, weakest first  |  {years[0]}" + (f" to {years[-1]}" if len(years) > 1 else "")
                 + "  |  customer orders only", x=0.01, ha="left", fontsize=11, color="#444")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig("least_popular_flavors.png", dpi=150)
    print("\nSaved least_popular_flavors.csv, least_popular_flavors_by_year.csv, least_popular_flavors.png")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1:])