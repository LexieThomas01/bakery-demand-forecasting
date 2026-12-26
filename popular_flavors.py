"""
Most popular flavors from CUSTOMER ORDERS only (store-order samplers left out).

Usage (same folder as load_qb_detail.py). Give it every all-sales Mini and
Regular QuickBooks file you have, any years, any order:
    py popular_flavors.py "DetailedMini2023.xlsm" "DetailedReg2023.xlsm"
    py popular_flavors.py DetailedMini2023.xlsm DetailedReg2023.xlsm DetailedMini2024.xlsm DetailedReg2024.xlsm

Why this equals "orders minus samplers": the store-order (samplers) file is all
$0 lines, and the same $0 lines sit inside the all-sales files. A customer order
is a line QuickBooks priced above $0, so keeping only priced lines drops the store
order (and comps/giveaways) without needing the samplers file. If you pass a
samplers file by mistake, it is skipped.

Writes: flavor_popularity.csv, flavor_by_month.csv, popular_flavors.png
Quantities are DOZENS (0.5 = a half dozen). The data stays on your computer.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from load_qb_detail import load_detail

# ---------------- EDIT ME ----------------
TOP_N = 15                  # flavors shown in the picture
TREND_N = 6                 # flavors drawn in the by-month picture
INCLUDE_UNPAID = False      # True = also count $0 comps/giveaways (still never the store order)
SAMPLER_WORD = "Sampler"    # items with this word are mixed boxes, shown on their own line
STRIP_NOTES = True          # "Lemon Drop (Signature Decoration Only)" -> "Lemon Drop"
# Flavors that should count as one. Left side = name as printed, right side = name to use.
MERGE = {
    # "Chocolate Biscoff": "Biscoff Cookie",
}
# ------------------------------------------


def clean_name(name):
    name = str(name).strip()
    if STRIP_NOTES and " (" in name:
        name = name.split(" (")[0].strip()
    return MERGE.get(name, name)


def load_all(paths):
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


def main(paths):
    allx = load_all(paths)
    allx = allx[allx["size"].isin(["Mini", "Regular"])]          # no jumbos / "Note" lines
    keep = allx if INCLUDE_UNPAID else allx[allx["price"] > 0]
    print(f"\nKept {keep['qty'].sum():,.1f} of {allx['qty'].sum():,.1f} dozen "
          f"({'all lines' if INCLUDE_UNPAID else 'priced lines only = customer orders'}).")

    keep = keep.copy()
    keep["flavor"] = keep["flavor"].map(clean_name)
    keep["year"] = keep["date"].dt.year
    keep["month"] = keep["date"].dt.month

    is_box = keep["flavor"].str.contains(SAMPLER_WORD, case=False)
    box, flav = keep[is_box], keep[~is_box]
    total_all = keep["qty"].sum()
    print(f"Mixed sampler boxes: {box['qty'].sum():,.1f} dz = {box['qty'].sum() / total_all:.0%} of orders "
          f"(their flavors are not broken out, so they are left out of the ranking below).")

    # ---- ranking, minis vs regulars
    t = flav.pivot_table(index="flavor", columns="size", values="qty", aggfunc="sum", fill_value=0)
    for s in ("Mini", "Regular"):
        if s not in t:
            t[s] = 0.0
    t["total_dz"] = t["Mini"] + t["Regular"]
    t["cupcakes"] = (t["total_dz"] * 12).round(0).astype(int)
    t["share_pct"] = (100 * t["total_dz"] / t["total_dz"].sum()).round(1)
    t = t.sort_values("total_dz", ascending=False)
    t["rank"] = range(1, len(t) + 1)
    t["cum_share_pct"] = t["share_pct"].cumsum().round(1)
    by_year = flav.pivot_table(index="flavor", columns="year", values="qty", aggfunc="sum", fill_value=0)
    by_year.columns = [f"dz_{c}" for c in by_year.columns]
    t = t.join(by_year)
    t.round(1).to_csv("flavor_popularity.csv")

    print(f"\n{len(t)} flavors sold. Top {TOP_N} (share of flavor dozens, boxes excluded):")
    show = t.head(TOP_N)[["Mini", "Regular", "total_dz", "share_pct", "cum_share_pct"]]
    print(show.round(1).to_string())
    top = t.head(10)["share_pct"].sum()
    print(f"\nTop 10 flavors = {top:.0f}% of flavor dozens. "
          f"Bottom {int((t['share_pct'] < 0.5).sum())} flavors are each under 0.5%.")
    msh = (t["Mini"] / t["total_dz"]).loc[t.head(TOP_N).index]
    print("Most regular-leaning of the top:", msh.idxmin(), f"({1 - msh.min():.0%} regulars)",
          "| most mini-leaning:", msh.idxmax(), f"({msh.max():.0%} minis)")
    if keep["year"].nunique() > 1:
        print("\nRank by year (top 8 overall):")
        r = by_year.rank(ascending=False, method="min").astype(int).loc[t.head(8).index]
        print(r.to_string())

    # ---- by month: each flavor's share of that month's flavor dozens
    mo = flav.pivot_table(index="month", columns="flavor", values="qty", aggfunc="sum", fill_value=0)
    share = mo.div(mo.sum(axis=1), axis=0) * 100
    share.round(2).to_csv("flavor_by_month.csv")
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    print("\nBiggest seasonal swings among the top 10 (best month vs. average month):")
    for f in t.head(10).index:
        s = share[f]
        print(f"  {f:<28} peak {names[s.idxmax() - 1]} {s.max():.1f}% | low {names[s.idxmin() - 1]} "
              f"{s.min():.1f}% | avg {s.mean():.1f}%")

    # ---- picture
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw={"width_ratios": [1.1, 1]})
    d = t.head(TOP_N).iloc[::-1]
    a1.barh(d.index, d["Regular"], color="#2a6f97", label="Regular")
    a1.barh(d.index, d["Mini"], left=d["Regular"], color="#9bc4e2", label="Mini")
    for y, (tot, sh) in enumerate(zip(d["total_dz"], d["share_pct"])):
        a1.text(tot + t["total_dz"].max() * 0.01, y, f"{tot:,.0f} dz  ({sh:.1f}%)", va="center", fontsize=9)
    a1.set_xlim(0, t["total_dz"].max() * 1.28)
    a1.set_xlabel("dozens ordered by customers")
    a1.set_title(f"Top {TOP_N} flavors, customer orders only", loc="left", fontsize=13)
    a1.legend(frameon=False, loc="lower right")

    pal = ["#2a6f97", "#d1495b", "#edae49", "#00798c", "#8d6a9f", "#66a182", "#555555", "#c97b4a"]
    for f, c in zip(t.head(TREND_N).index, pal):
        a2.plot(range(1, 13), [share[f].get(m, float("nan")) for m in range(1, 13)],
                marker="o", lw=2, color=c, label=f)
    a2.set_xticks(range(1, 13))
    a2.set_xticklabels(names)
    a2.set_ylabel("% of that month's flavor dozens")
    a2.set_title("When each flavor sells", loc="left", fontsize=13)
    a2.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    for ax in (a1, a2):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    yrs = sorted(keep["year"].unique())
    fig.suptitle(f"Flavor popularity  |  {yrs[0]}" + (f" to {yrs[-1]}" if len(yrs) > 1 else "")
                 + f"  |  mixed sampler boxes ({box['qty'].sum() / total_all:.0%} of orders) not shown",
                 x=0.01, ha="left", fontsize=11, color="#444")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig("popular_flavors.png", dpi=150)
    print("\nSaved flavor_popularity.csv, flavor_by_month.csv, popular_flavors.png")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1:])