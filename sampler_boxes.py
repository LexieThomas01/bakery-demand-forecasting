"""
Compare Sampler boxes across every month of every year.
Each month of each year is its OWN box: "Mar 2023" and "Mar 2025" are different items.

Usage (same folder as load_qb_detail.py), all the years you have (Mini + Regular files):
    py sampler_boxes.py "DetailedMini2023.xlsm" "DetailedReg2023.xlsm" "DetailedMini2024.xlsm" "DetailedReg2024.xlsm"

Customer orders only (priced lines; the $0 store-order samplers and comps are left out).
For each month-year box it measures:
    dozens sold, number of orders (order lines), dozens per order, mini/regular mix,
    revenue at the prices charged, and SHARE = the box's % of all dozens ordered that month
    (flavors + boxes together), so a busy May and a slow January are compared fairly.
RANK_BY picks the ranking: "share" (default) or "dozens".
The QuickBooks export has one item, "Sampler", so it can't say what was INSIDE a box.
Quantities are DOZENS (0.5 = a half dozen). The data stays on your computer.

Writes: sampler_boxes.csv (one row per month-year), sampler_boxes.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from load_qb_detail import load_detail

# ---------------- EDIT ME ----------------
RANK_BY = "share"         # "share" = % of the month's dozens | "dozens" = dozens sold
SAMPLER_WORD = "Sampler"  # items with this word are the sampler boxes
MIN_ORDERS = 3            # a month with fewer box orders than this is shown as a gap (stray order)
TOP_N = 0                 # 0 = rank every box in the picture; or a number like 20 for just the best and worst
# ------------------------------------------

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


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


def build(lines):
    d = lines[lines["size"].isin(["Mini", "Regular"]) & (lines["price"] > 0)].copy()
    d["year"], d["month"] = d["date"].dt.year, d["date"].dt.month
    d["revenue"] = d["qty"] * d["price"]
    is_box = d["item"].str.contains(SAMPLER_WORD, case=False)
    box, allx = d[is_box], d
    keys = ["year", "month"]
    b = box.groupby(keys).agg(dozens=("qty", "sum"), orders=("qty", "size"), revenue=("revenue", "sum"),
                              selling_days=("date", "nunique"))
    mini = box[box["size"] == "Mini"].groupby(keys)["qty"].sum().rename("mini_dz")
    b = b.join(mini).fillna({"mini_dz": 0})
    tot = allx.groupby(keys)["qty"].sum().rename("month_total_dz")
    b = b.join(tot)
    b["share"] = 100 * b["dozens"] / b["month_total_dz"]
    b["dz_per_order"] = b["dozens"] / b["orders"]
    b["mini_pct"] = 100 * b["mini_dz"] / b["dozens"]
    b["price_per_dz"] = b["revenue"] / b["dozens"]
    return b.reset_index()


def main(paths):
    b = build(load_orders(paths))
    if b.empty:
        sys.exit("No sampler box sales found.")
    thin = b[b["orders"] < MIN_ORDERS]
    if not thin.empty:
        print("Left out (fewer than %d box orders): " % MIN_ORDERS
              + ", ".join(f"{MONTHS[r.month - 1]} {r.year}" for r in thin.itertuples()))
    b = b[b["orders"] >= MIN_ORDERS].copy()
    b["box"] = b.apply(lambda r: f"{MONTHS[int(r.month) - 1]} {int(r.year)}", axis=1)
    key = "share" if RANK_BY == "share" else "dozens"
    b = b.sort_values(key, ascending=False)
    b["rank"] = range(1, len(b) + 1)
    b.drop(columns=["selling_days"]).round(2).to_csv("sampler_boxes.csv", index=False)
    years = sorted(b["year"].unique())

    # ---- text report
    print(f"\n{len(b)} month-boxes across {len(years)} year{'s' if len(years) > 1 else ''}. "
          f"Boxes total {b['dozens'].sum():,.0f} dz = {100 * b['dozens'].sum() / b['month_total_dz'].sum():.0f}% of all dozens.")
    for col, lab, fmt in (("share", "Box share of the month's dozens (%)", "{:.0f}"),
                          ("dozens", "Dozens of boxes sold", "{:.0f}"),
                          ("orders", "Box orders", "{:.0f}")):
        g = b.pivot(index="month", columns="year", values=col).reindex(range(1, 13))
        g.index = MONTHS
        print(f"\n{lab}:")
        print(g.round(0 if col != 'share' else 0).fillna(-1).astype(int).replace(-1, "").to_string())
    print(f"\nTop 5 boxes by {key}:")
    print(b.head(5)[["box", "share", "dozens", "orders", "dz_per_order", "mini_pct"]].round(1).to_string(index=False))
    print(f"\nBottom 5:")
    print(b.tail(5)[["box", "share", "dozens", "orders", "dz_per_order", "mini_pct"]].round(1).to_string(index=False))
    if len(years) > 1:
        yr = b.groupby("year").agg(dozens=("dozens", "sum"), orders=("orders", "sum"), tot=("month_total_dz", "sum"),
                                    revenue=("revenue", "sum"), n=("box", "size"))
        yr["share"] = 100 * yr["dozens"] / yr["tot"]
        yr["dz_per_order"] = yr["dozens"] / yr["orders"]
        print("\nBy year (only the months present):")
        print(yr[["n", "dozens", "orders", "share", "dz_per_order", "revenue"]].round(1)
              .rename(columns={"n": "months"}).to_string())
        first, last = years[0], years[-1]
        a = b[b["year"] == first].set_index("month")["share"]
        c = b[b["year"] == last].set_index("month")["share"]
        both = pd.concat([a.rename(first), c.rename(last)], axis=1).dropna()
        if not both.empty:
            both["change"] = both[last] - both[first]
            both.index = [MONTHS[m - 1] for m in both.index]
            print(f"\nSame month, {first} vs {last} (share of month, points):")
            print(both.round(1).to_string())

    # ---- picture
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(17, max(7, 0.2 * len(b) + 2)),
                                 gridspec_kw={"width_ratios": [0.9, 1.35]})
    g = b.pivot(index="month", columns="year", values="share").reindex(range(1, 13))
    dz = b.pivot(index="month", columns="year", values="dozens").reindex(range(1, 13))
    im = a1.imshow(g.values, cmap="Blues", aspect="auto", vmin=0, vmax=np.nanmax(g.values) * 1.15)
    a1.set_xticks(range(len(years)))
    a1.set_xticklabels(years)
    a1.set_yticks(range(12))
    a1.set_yticklabels(MONTHS)
    a1.xaxis.tick_top()
    for i in range(12):
        for j, y in enumerate(g.columns):
            v = g.iloc[i, j]
            if pd.notna(v):
                a1.text(j, i, f"{v:.0f}%\n{dz.iloc[i, j]:.0f} dz", ha="center", va="center", fontsize=8,
                        color="white" if v > np.nanmax(g.values) * 0.6 else "#222")
    a1.set_title("Each month-box: % of the month's dozens, and dozens", loc="left", fontsize=12, pad=26)
    for sp in a1.spines.values():
        sp.set_visible(False)

    pic = b if not TOP_N else pd.concat([b.head(TOP_N // 2), b.tail(TOP_N // 2)])
    p = pic.iloc[::-1]
    ycol = {y: c for y, c in zip(years, ["#2a6f97", "#d1495b", "#edae49", "#66a182", "#8d6a9f", "#555555"])}
    a2.barh(p["box"], p[key], color=[ycol.get(y, "#999999") for y in p["year"]])
    from matplotlib.patches import Patch
    a2.legend(handles=[Patch(color=c, label=str(y)) for y, c in ycol.items()], frameon=False, loc="lower right",
              title="year")
    xmax = p[key].max()
    for y, (_, r) in enumerate(p.iterrows()):
        a2.text(r[key] + xmax * 0.008, y, f"{r['share']:.0f}%  |  {r['dozens']:.0f} dz  |  {r['orders']:.0f} orders  |  "
                f"{r['dz_per_order']:.1f} dz each", va="center", fontsize=7.5)
    a2.set_xlim(0, xmax * 1.75)
    a2.set_xlabel("% of the month's dozens" if key == "share" else "dozens of boxes sold")
    a2.tick_params(axis="y", labelsize=7.5)
    for sp in ("top", "right"):
        a2.spines[sp].set_visible(False)
    a2.set_title("Every box, ranked (each month-year is its own box)", loc="left", fontsize=12)
    yr_txt = str(years[0]) if len(years) == 1 else f"{years[0]} to {years[-1]}"
    fig.suptitle(f"Sampler boxes  |  {yr_txt}  |  customer orders only", x=0.01, ha="left", fontsize=11, color="#444")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig("sampler_boxes.png", dpi=150)
    print("\nSaved sampler_boxes.csv, sampler_boxes.png")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1:])