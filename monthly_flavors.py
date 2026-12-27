"""
MONTHLY (rotating) flavors from customer orders: the ones that only show up for
a month or two, like Pumpkin Spice. The classics (sold all year) are left to
popular_flavors.py.

Usage (same folder as load_qb_detail.py), any number of years:
    py monthly_flavors.py "DetailedMini2023.xlsm" "DetailedReg2023.xlsm"
    py monthly_flavors.py DetailedMini2023.xlsm DetailedReg2023.xlsm DetailedMini2024.xlsm DetailedReg2024.xlsm

How a flavor is called "monthly": in a given year it sold in MAX_MONTHS or fewer
calendar months (a month only counts if it sold MIN_MONTH_DOZENS or more, so a
stray half dozen the next month does not stretch a flavor's run). Customer
orders only: priced lines, so the store order, samplers and comps are left out.
Quantities are DOZENS (0.5 = a half dozen). Data stays on your computer.

Writes: monthly_flavors.csv (one row per flavor per year), monthly_menu_calendar.csv,
        monthly_flavors.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from load_qb_detail import load_detail

# ---------------- EDIT ME ----------------
MAX_MONTHS = 3            # sold in this many months or fewer in a year = monthly flavor
MIN_MONTH_DOZENS = 2.0    # a month needs at least this many dozens to count as "on the menu"
MIN_ORDERS = 3            # a flavor must be ordered at least this many times in a month (order lines) to count as
                          # "on the menu" that month. Stops one stray order from putting a flavor in the wrong month. 0 = off
MIN_TOTAL_DOZENS = 5.0    # runs smaller than this are one-offs: kept in the CSV, left out of the picture
TOP_N = 20                # flavors in the ranking picture
RANK_BY = "total"         # "total" = dozens in the run | "per_day" = dozens per selling day
SAMPLER_WORD = "Sampler"
STRIP_NOTES = True        # "Hot Cocoa (Signature Decoration Only)" -> "Hot Cocoa"
MERGE = {                 # flavors that should count as one: {"name as printed": "name to use"}
    # "Chocolate Biscoff": "Biscoff Cookie",
}
# ------------------------------------------

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
SEASON_COLOR = {"Winter": "#2a6f97", "Spring": "#66a182", "Summer": "#edae49", "Fall": "#c8553d"}


def season(m):
    return ("Winter" if m in (12, 1, 2) else "Spring" if m in (3, 4, 5)
            else "Summer" if m in (6, 7, 8) else "Fall")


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

    # dozens per flavor / year / month
    fm = d.groupby(["flavor", "year", "month"]).agg(qty=("qty", "sum"), orders=("qty", "size")).reset_index()
    fm = fm[(fm["qty"] >= MIN_MONTH_DOZENS) & (fm["orders"] >= MIN_ORDERS)]
    n_months = fm.groupby(["flavor", "year"])["month"].nunique().rename("months_on_menu")
    monthly_keys = n_months[n_months <= MAX_MONTHS].index

    days = d.groupby(["flavor", "year"])["date"].agg(first_sale="min", last_sale="max",
                                                     selling_days="nunique")
    tot = d.groupby(["flavor", "year"])["qty"].sum().rename("dozens")
    mini = d[d["size"] == "Mini"].groupby(["flavor", "year"])["qty"].sum().rename("mini_dz")
    rows = days.join(tot).join(mini).fillna({"mini_dz": 0}).join(n_months, how="inner")
    rows = rows.loc[rows.index.isin(monthly_keys)].copy()
    rows["dz_per_selling_day"] = rows["dozens"] / rows["selling_days"]
    rows["mini_pct"] = 100 * rows["mini_dz"] / rows["dozens"]
    # which months it ran (only months that counted)
    ran = fm.groupby(["flavor", "year"])["month"].apply(lambda s: "/".join(MONTHS[m - 1] for m in sorted(s)))
    rows = rows.join(ran.rename("ran_in")).reset_index()
    rows["first_sale"] = rows["first_sale"].dt.date
    rows["last_sale"] = rows["last_sale"].dt.date
    rows["one_off"] = rows["dozens"] < MIN_TOTAL_DOZENS
    return d, rows.sort_values(["year", "dozens"], ascending=[True, False]), fm


def main(paths):
    d, rows, fm = analyze(load_orders(paths))
    if rows.empty:
        sys.exit("No monthly flavors found with these settings.")
    rows.round(2).to_csv("monthly_flavors.csv", index=False)

    real = rows[~rows["one_off"]].copy()
    years = sorted(d["year"].unique())
    allflav = d["qty"].sum()
    mon_dz = rows["dozens"].sum()
    print(f"\n{real['flavor'].nunique()} monthly flavors ({len(real)} runs) plus {int(rows['one_off'].sum())} "
          f"one-off runs under {MIN_TOTAL_DOZENS:g} dz (in the CSV only).")
    print(f"Monthly flavors = {100 * mon_dz / allflav:.1f}% of all flavor dozens (boxes excluded); "
          f"classics = {100 * (1 - mon_dz / allflav):.1f}%.")

    # ---- ranking (average per run if a flavor ran in several years)
    g = real.groupby("flavor").agg(runs=("year", "size"), ran_in=("ran_in", "first"),
                                   dozens=("dozens", "mean"), per_day=("dz_per_selling_day", "mean"),
                                   mini_pct=("mini_pct", "mean"), start=("first_sale", "min"))
    key = "dozens" if RANK_BY == "total" else "per_day"
    g = g.sort_values(key, ascending=False)
    print(f"\nTop {TOP_N} monthly flavors by {'dozens in the run' if key == 'dozens' else 'dozens per selling day'}"
          f"{' (average of runs)' if real['flavor'].duplicated().any() else ''}:")
    print(g.head(TOP_N)[["ran_in", "dozens", "per_day", "mini_pct"]].round(1).to_string())
    print(f"\nWeakest runs: " + ", ".join(f"{r.flavor} ({r.dozens:.0f} dz)" for r in
                                         real.nsmallest(5, 'dozens').itertuples()))

    # ---- repeat flavors across years
    if len(years) > 1:
        rep = real.pivot_table(index="flavor", columns="year", values="dozens")
        rep = rep.dropna(thresh=2)
        if not rep.empty:
            print("\nFlavors that ran in more than one year (dozens in the run):")
            print(rep.round(1).to_string())

    # ---- menu calendar: which monthly flavors ran in each month, with dozens
    cal = fm.merge(real[["flavor", "year"]], on=["flavor", "year"])
    cal = cal.groupby(["month", "flavor"])["qty"].sum().reset_index()
    cal["qty"] = cal["qty"] / len(years)               # per-year average
    cal.assign(month_name=cal["month"].map(lambda m: MONTHS[m - 1])).to_csv("monthly_menu_calendar.csv", index=False)
    month_flav = d.groupby("month")["qty"].sum() / len(years)
    month_mon = cal.groupby("month")["qty"].sum()
    print("\nMenu calendar (avg dozens per year; share = monthly flavors as % of the month's flavor dozens):")
    for m in range(1, 13):
        c = cal[cal["month"] == m].sort_values("qty", ascending=False)
        share = 100 * month_mon.get(m, 0) / month_flav.get(m, 1)
        items = ", ".join(f"{r.flavor} {r.qty:.0f}" for r in c.head(5).itertuples()) or "-"
        print(f"  {MONTHS[m - 1]}  {share:4.1f}%  {items}")

    # ---- picture
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(18, 8.5), gridspec_kw={"width_ratios": [1, 1.3]})
    top = g.head(TOP_N).iloc[::-1]
    cols = [SEASON_COLOR[season(pd.Timestamp(s).month)] for s in top["start"]]
    a1.barh(top.index, top[key], color=cols)
    for y, (name, r) in enumerate(top.iterrows()):
        a1.text(r[key] + top[key].max() * 0.01, y,
                f"{r['ran_in']}  |  {r['dozens']:.0f} dz  |  {r['per_day']:.1f}/day", va="center", fontsize=8.5)
    a1.set_xlim(0, top[key].max() * 1.5)
    a1.set_xlabel("dozens in the run" if key == "dozens" else "dozens per selling day")
    a1.set_title(f"Top {min(TOP_N, len(g))} monthly flavors, customer orders only", loc="left", fontsize=13)
    from matplotlib.patches import Patch
    a1.legend(handles=[Patch(color=c, label=n) for n, c in SEASON_COLOR.items()],
              frameon=False, loc="lower right", title="season it started")

    import textwrap
    share = [100 * month_mon.get(m, 0) / month_flav.get(m, 1) for m in range(1, 13)]
    for i, m in enumerate(range(1, 13)):
        c = cal[cal["month"] == m].sort_values("qty", ascending=False)
        base = SEASON_COLOR[season(m)]
        bottom = 0.0
        for k, r in enumerate(c.itertuples()):
            h = 100 * r.qty / month_flav.get(m, 1)
            a2.bar(i, h, bottom=bottom, color=base, alpha=1.0 if k % 2 == 0 else 0.6,
                   edgecolor="white", linewidth=1.2, width=0.93)
            if h >= 1.5:
                parts = textwrap.wrap(r.flavor, 12, break_long_words=False)
                if h >= 3.6:
                    txt = "\n".join(parts[:3])
                elif h >= 2.4:
                    txt = "\n".join(parts[:2])
                else:
                    txt = r.flavor if len(r.flavor) <= 14 else r.flavor[:13] + "..."
                solid = k % 2 == 0 and base in ("#2a6f97", "#c8553d")
                a2.text(i, bottom + h / 2, txt, ha="center", va="center", fontsize=6.6,
                        color="white" if solid else "#1d1d1d", linespacing=0.95)
            bottom += h
        a2.text(i, bottom + 0.25, f"{share[i]:.0f}%", ha="center", va="bottom", fontsize=8.5, color="#333")
    a2.set_xticks(range(12))
    a2.set_xticklabels(MONTHS)
    a2.set_ylim(0, max(share) * 1.3)
    a2.set_ylabel("% of the month's flavor dozens")
    a2.set_title("How much of each month the rotating flavors make up", loc="left", fontsize=13)
    for ax in (a1, a2):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.suptitle(f"Sibby's monthly flavors  |  {years[0]}" + (f" to {years[-1]}" if len(years) > 1 else "")
                 + f"  |  sold in {MAX_MONTHS} or fewer months of a year"
                 f"  |  {100 * mon_dz / allflav:.0f}% of flavor dozens",
                 x=0.01, ha="left", fontsize=11, color="#444")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig("monthly_flavors.png", dpi=150)
    print("\nSaved monthly_flavors.csv, monthly_menu_calendar.csv, monthly_flavors.png")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1:])