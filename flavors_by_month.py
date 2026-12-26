"""
Rank every flavor against the others for ONE month (customer orders only).

Usage (same folder as load_qb_detail.py). Change MONTH below, or pass it on the line:
    py flavors_by_month.py "DetailedMini2023.xlsm" "DetailedReg2023.xlsm" --month Feb
    py flavors_by_month.py DetailedMini2023.xlsm DetailedReg2023.xlsm DetailedMini2024.xlsm DetailedReg2024.xlsm --month 2

--month takes a number (1-12) or a name (Feb, February). With several years, the bars are the
AVERAGE dozens per year for that month, and the table shows each year's dozens and rank.
Ranking is by plain dozens sold in that month. Priced lines only (store order, samplers
and comps left out); the mixed Sampler boxes are reported on their own line.
Quantities are DOZENS (0.5 = a half dozen). The data stays on your computer.

Writes: flavors_<Mon>.csv and flavors_<Mon>.png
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
MONTH = 2                 # 1 = January ... 12 = December (the --month option overrides this)
YEARS = None              # None = every year in the files, or a list like [2024, 2025]
MIN_MONTH_DOZENS = 2.0    # same rule as the other flavor scripts: counts as "on the menu" that month
MIN_ORDERS = 3            # a flavor must be ordered at least this many times in a month (order lines) to count as
                          # "on the menu" that month. Stops one stray order from putting a flavor in the wrong month. 0 = off
MAX_MONTHS_MONTHLY = 3    # on the menu 3 months or fewer in a year = monthly flavor, else classic
SHOW_ALL = True           # False = picture shows only the top 25
SAMPLER_WORD = "Sampler"
STRIP_NOTES = True        # "Hot Cocoa (Signature Decoration Only)" -> "Hot Cocoa"
MERGE = {                 # {"name as printed": "name to use"}
    # "Chocolate Biscoff": "Biscoff Cookie",
}
# ------------------------------------------

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
FULL = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
        "October", "November", "December"]
CLASSIC_C, MONTHLY_C = "#2a6f97", "#d1495b"


def parse_month(text):
    t = str(text).strip().lower()
    if t.isdigit() and 1 <= int(t) <= 12:
        return int(t)
    for i, (a, b) in enumerate(zip(MONTHS, FULL), start=1):
        if t in (a.lower(), b.lower()):
            return i
    sys.exit(f"Don't know the month '{text}'. Use 1-12 or a name like Feb.")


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


def analyze(lines, month):
    d = lines[lines["size"].isin(["Mini", "Regular"]) & (lines["price"] > 0)].copy()
    d["flavor"] = d["flavor"].map(clean_name)
    d["year"], d["month"] = d["date"].dt.year, d["date"].dt.month
    if YEARS:
        d = d[d["year"].isin(YEARS)]
    box_mask = d["flavor"].str.contains(SAMPLER_WORD, case=False)
    boxes, d = d[box_mask], d[~box_mask]

    # classic / monthly, judged per flavor per year from the WHOLE year (not only this month)
    fm = d.groupby(["flavor", "year", "month"]).agg(qty=("qty", "sum"), orders=("qty", "size")).reset_index()
    nm = fm[(fm["qty"] >= MIN_MONTH_DOZENS) & (fm["orders"] >= MIN_ORDERS)].groupby(["flavor", "year"])["month"].nunique().rename("months_on_menu")

    m = d[d["month"] == month]
    cell = m.groupby(["flavor", "year"]).agg(dozens=("qty", "sum"), orders=("qty", "size")).reset_index()
    stray = cell[cell["orders"] < MIN_ORDERS]
    if not stray.empty:
        print("Left out (ordered fewer than %d times that month): " % MIN_ORDERS
              + ", ".join(f"{r.flavor} ({r.orders} order{'s' if r.orders != 1 else ''}, {r.dozens:.1f} dz)"
                          + (f" {r.year}" if d["year"].nunique() > 1 else "") for r in stray.itertuples()))
    cell = cell[cell["orders"] >= MIN_ORDERS]
    mini = m[m["size"] == "Mini"].groupby(["flavor", "year"])["qty"].sum().rename("mini_dz")
    cell = cell.join(mini, on=["flavor", "year"]).fillna({"mini_dz": 0})
    cell = cell.join(nm, on=["flavor", "year"])
    cell["type"] = cell["months_on_menu"].map(lambda n: "classic" if n > MAX_MONTHS_MONTHLY else "monthly")
    cell["type"] = cell["type"].where(cell["months_on_menu"].notna(), "tiny")   # never reached MIN_MONTH_DOZENS in any month
    year_total = m.groupby("year")["qty"].sum().rename("year_total")
    cell = cell.join(year_total, on="year")
    cell["share"] = 100 * cell["dozens"] / cell["year_total"]
    box_month = boxes[boxes["month"] == month].groupby("year")["qty"].sum()
    return cell, year_total, box_month


def main(paths, month):
    lines = load_orders(paths)
    cell, year_total, box_month = analyze(lines, month)
    name, tag = FULL[month - 1], MONTHS[month - 1]
    years = sorted(cell["year"].unique())
    if not len(years):
        sys.exit(f"No sales found in {name} in these files.")
    ny = len(years)

    # one row per flavor
    agg = cell.groupby("flavor").agg(dozens=("dozens", "sum"), mini_dz=("mini_dz", "sum"),
                                     years_sold=("year", "nunique"),
                                     type=("type", lambda s: s.mode().iloc[0]))
    agg["avg_dozens_per_year"] = agg["dozens"] / ny
    agg["mini_pct"] = 100 * agg["mini_dz"] / agg["dozens"]
    agg["share_pct"] = 100 * agg["dozens"] / cell["dozens"].sum()
    agg = agg.sort_values("avg_dozens_per_year", ascending=False)
    agg["rank"] = range(1, len(agg) + 1)
    if ny > 1:
        dz = cell.pivot_table(index="flavor", columns="year", values="dozens", fill_value=0)
        rk = dz.rank(ascending=False, method="min")
        dz.columns = [f"dz_{c}" for c in dz.columns]
        rk.columns = [f"rank_{c}" for c in rk.columns]
        agg = agg.join(dz).join(rk)
    agg.drop(columns=["dozens", "mini_dz"]).round(2).to_csv(f"flavors_{tag}.csv")

    tot_year = float(year_total.mean())
    print(f"\n{name}: {len(agg)} flavors sold, {tot_year:,.0f} dz of flavors per year "
          f"({'average of ' + str(ny) + ' years' if ny > 1 else str(years[0])}).")
    if len(box_month):
        print(f"Mixed sampler boxes in {tag}: {box_month.mean():,.0f} dz per year "
              f"({100 * box_month.mean() / (box_month.mean() + tot_year):.0f}% of all orders that month), "
              f"not ranked below.")
    show = agg[["type", "avg_dozens_per_year", "share_pct", "mini_pct"]].copy()
    show.columns = ["type", "dz" + ("/yr" if ny > 1 else ""), "share%", "mini%"]
    print(f"\nAll flavors in {name}, best seller first:")
    print(show.round(1).to_string())
    top5 = agg.head(5)["share_pct"].sum()
    print(f"\nTop 5 = {top5:.0f}% of the month's flavor dozens. "
          f"Monthly flavors on the menu: " + ", ".join(agg[agg['type'] == 'monthly'].index[:8]) + ".")
    if ny > 1:
        rk_cols = [c for c in agg.columns if c.startswith("rank_")]
        mv = agg.dropna(subset=rk_cols).copy()
        mv["move"] = mv[rk_cols[0]] - mv[rk_cols[-1]]
        mv = mv[(mv[rk_cols].notna().all(axis=1))].sort_values("move")
        print(f"\nBiggest rank moves, {rk_cols[0][5:]} to {rk_cols[-1][5:]} (positive = climbed):")
        print(pd.concat([mv.head(3), mv.tail(3)])[[rk_cols[0], rk_cols[-1], "move"]].astype(int).to_string())

    # ---- picture
    pic = agg if SHOW_ALL else agg.head(25)
    n = len(pic)
    fig, ax = plt.subplots(figsize=(11.5, max(6, 0.27 * n + 2)))
    b = pic.iloc[::-1]
    ax.barh(b.index, b["avg_dozens_per_year"], color=[CLASSIC_C if t == "classic" else MONTHLY_C if t == "monthly"
                                                      else "#aaaaaa" for t in b["type"]])
    xmax = b["avg_dozens_per_year"].max()
    for y, (nm_, r) in enumerate(b.iterrows()):
        extra = ""
        if ny > 1:
            extra = "  |  " + " / ".join(f"{r[f'dz_{c}']:.0f}" for c in years) + f"  ({'/'.join(str(c)[2:] for c in years)})"
        ax.text(r["avg_dozens_per_year"] + xmax * 0.008, y,
                f"{r['avg_dozens_per_year']:.0f} dz  |  {r['share_pct']:.1f}%  |  {r['mini_pct']:.0f}% mini{extra}",
                va="center", fontsize=8)
    ax.set_xlim(0, xmax * (1.55 if ny == 1 else 1.9))
    ax.set_xlabel("dozens sold in the month" + (" (average per year)" if ny > 1 else ""))
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(handles=[Patch(color=CLASSIC_C, label="classic"), Patch(color=MONTHLY_C, label="monthly")],
              frameon=False, loc="lower right")
    yr_txt = str(years[0]) if ny == 1 else f"{years[0]} to {years[-1]}, average of {ny} years"
    ax.set_title(f"{name} flavors ranked  |  {yr_txt}  |  customer orders only", loc="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(f"flavors_{tag}.png", dpi=150)
    print(f"\nSaved flavors_{tag}.csv, flavors_{tag}.png")


if __name__ == "__main__":
    args = sys.argv[1:]
    month = MONTH
    if "--month" in args:
        i = args.index("--month")
        if i + 1 >= len(args):
            sys.exit("Put the month after --month, like --month Feb")
        month = args[i + 1]
        del args[i:i + 2]
    files = args
    if len(files) < 2:
        print(__doc__)
        sys.exit(1)
    main(files, parse_month(month))