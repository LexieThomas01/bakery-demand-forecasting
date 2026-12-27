"""
ONE FLAVOR, YEAR VS YEAR: line up the same flavor across years (Pumpkin Spice 2026 vs 2025 vs 2024).
Customer orders only (priced lines; store order, sampler boxes and comps left out).

Usage (same folder as load_qb_detail.py AND all_monthly_flavors_ranked.py), all the years you have:
    py "python files\\flavor_years.py" --flavor "Pumpkin Spice" (Get-ChildItem -Recurse -Filter "Detailed*.xlsm").FullName

Options (put them before the file list):
    --years 2024,2025,2026    only these years (default: every year the flavor ran)
    --exact                   the name must match one flavor exactly (default: any name that CONTAINS the text;
                              the names it matched are printed, so check them)

Two pictures in one file:
    Top    = % of each month's flavor sales it took up, one line per year, lined up by calendar month.
             Share (not dozens) so a bigger or smaller sales year doesn't fake a result.
    Bottom = running total of dozens, counted from each year's launch day. Shows whether a year started fast,
             and how long it ran.
Months with fewer than MIN_ORDERS orders (or under MIN_MONTH_DOZENS dozen) don't count as "on the menu", so a stray
order in the wrong month is ignored. Those two rules, plus MERGE for renamed flavors, come from
all_monthly_flavors_ranked.py.

Writes: flavor_years_<name>.csv (one row per month per year) and flavor_years.png
"""
import argparse
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import all_monthly_flavors_ranked as amf

# ---------------- EDIT ME ----------------
RANK_MIN_DOZENS = 2.0     # flavors under this many dozens in a month are not counted when working out rank
PAD_MONTHS = 1            # months of empty space shown before and after the flavor's season
# ------------------------------------------

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
YEAR_COLORS = ["#9aa5b1", "#2a6f97", "#66a182", "#edae49", "#c8553d", "#7b4b94", "#444444"]


def prep(lines):
    d = lines[lines["size"].isin(["Mini", "Regular"]) & (lines["price"] > 0)].copy()
    d["flavor"] = d["flavor"].map(amf.clean_name)
    d = d[~d["flavor"].str.contains(amf.SAMPLER_WORD, case=False)]
    d["year"], d["month"] = d["date"].dt.year, d["date"].dt.month
    return d


def slug(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_").lower()


def main(paths, pattern, exact, years_sel):
    d = prep(amf.load_orders(paths))
    last_day = d["date"].max().normalize()
    if exact:
        mask = d["flavor"].str.lower() == pattern.strip().lower()
    else:
        mask = d["flavor"].str.contains(re.escape(pattern), case=False)
    names = sorted(d.loc[mask, "flavor"].unique())
    if not names:
        near = sorted({f for f in d["flavor"].unique() if pattern.lower()[:4] in f.lower()})[:15]
        sys.exit(f"No flavor name contains '{pattern}'." + (f" Close names: {', '.join(near)}" if near else ""))
    print(f"\n'{pattern}' matches: {', '.join(names)}")
    mine = d[mask].copy()

    month_total = d.groupby(["year", "month"])["qty"].sum().rename("month_flavor_dz")
    fm_all = d.groupby(["year", "month", "flavor"])["qty"].sum().reset_index()
    fm_all = fm_all[fm_all["qty"] >= RANK_MIN_DOZENS]
    fm_all["rank"] = fm_all.groupby(["year", "month"])["qty"].rank(ascending=False, method="min")
    rank_best = fm_all[fm_all["flavor"].isin(names)].groupby(["year", "month"])["rank"].min().rename("rank")

    g = mine.groupby(["year", "month"]).agg(dozens=("qty", "sum"), orders=("qty", "size"),
                                            selling_days=("date", "nunique")).reset_index()
    g = g[(g["dozens"] >= amf.MIN_MONTH_DOZENS) & (g["orders"] >= amf.MIN_ORDERS)]       # "on the menu" months only
    g = g.join(month_total, on=["year", "month"]).join(rank_best, on=["year", "month"])
    g["share"] = 100 * g["dozens"] / g["month_flavor_dz"]
    if g.empty:
        sys.exit("That flavor never had a month with enough orders to count (see MIN_ORDERS / MIN_MONTH_DOZENS).")

    years = sorted(g["year"].unique())
    if years_sel:
        years = [y for y in years if y in years_sel]
        g = g[g["year"].isin(years)]
        if not years:
            sys.exit("None of those years had the flavor on the menu.")
    # sales inside menu months only (for launch-day alignment)
    keep = g[["year", "month"]].assign(k=1)
    mine = mine.merge(keep, on=["year", "month"], how="inner").drop(columns="k")

    # ---- per-year summary
    rows = []
    for y in years:
        gy = g[g["year"] == y]
        my = mine[mine["year"] == y]
        first, last = my["date"].min().normalize(), my["date"].max().normalize()
        month_end = last.to_period("M").end_time.normalize()
        ongoing = bool(last_day.year == y and last >= last_day - pd.Timedelta(days=7) and last_day < month_end
                       or (last_day.year == y and last.to_period("M") == last_day.to_period("M")
                           and last >= last_day - pd.Timedelta(days=3)))
        rows.append(dict(year=y, ran=f"{MONTH_NAMES[gy.month.min() - 1]}-{MONTH_NAMES[gy.month.max() - 1]}"
                         if gy.month.min() != gy.month.max() else MONTH_NAMES[gy.month.min() - 1],
                         first_sale=first.date(), last_sale=last.date(), selling_days=my["date"].nunique(),
                         dozens=gy["dozens"].sum(), avg_share=gy["share"].mean(), peak_share=gy["share"].max(),
                         best_rank=gy["rank"].min(), orders=gy["orders"].sum(), still_running=ongoing))
    summ = pd.DataFrame(rows).set_index("year")
    summ["per_day"] = summ["dozens"] / summ["selling_days"]
    pd.set_option("display.width", 200)
    print("\nYEAR BY YEAR (only months on the menu: at least "
          f"{amf.MIN_ORDERS} orders and {amf.MIN_MONTH_DOZENS:g} dozen)")
    show = summ[["ran", "first_sale", "last_sale", "selling_days", "dozens", "per_day", "avg_share", "peak_share", "best_rank"]].copy()
    show["best_rank"] = show["best_rank"].astype("Int64")
    print(show.round(1).to_string())
    if summ["still_running"].any():
        yy = summ.index[summ["still_running"]][0]
        print(f"\nNOTE: {yy} may still be running (sales within the last week of your data), so its totals are not final. "
              f"Compare its SHARE, not its dozens.")

    if len(years) >= 2:
        latest, prev = years[-1], years[-2]
        a, b = summ.loc[latest], summ.loc[prev]
        print(f"\n{latest} vs {prev}:")
        print(f"  share of its months' flavor sales (average): {a.avg_share:.1f}% vs {b.avg_share:.1f}%  "
              f"({(a.avg_share / b.avg_share - 1) * 100:+.0f}%)")
        print(f"  dozens per selling day: {a.per_day:.1f} vs {b.per_day:.1f}  ({(a.per_day / b.per_day - 1) * 100:+.0f}%)")
        print(f"  total dozens: {a.dozens:.0f} vs {b.dozens:.0f}  ({(a.dozens / b.dozens - 1) * 100:+.0f}%)"
              f"{'   <- ' + str(latest) + ' not finished' if a.still_running else ''}")
        if pd.notna(a.best_rank) and pd.notna(b.best_rank):
            print(f"  best monthly rank: #{int(a.best_rank)} vs #{int(b.best_rank)}")
        rest = [y for y in years[:-2]]
        for y in rest:
            c = summ.loc[y]
            print(f"  ({y}: {c.avg_share:.1f}% average share, {c.dozens:.0f} dz)")

    piv = g.pivot_table(index="month", columns="year", values="share")
    rk = g.pivot_table(index="month", columns="year", values="rank")
    both = pd.DataFrame({f"{y}": [f"{piv.loc[m, y]:.1f}%  (#{int(rk.loc[m, y])})" if (m in piv.index and pd.notna(piv.loc[m, y]) and pd.notna(rk.loc[m, y]))
                                    else (f"{piv.loc[m, y]:.1f}%" if (m in piv.index and pd.notna(piv.loc[m, y])) else "-") for m in sorted(piv.index)]
                         for y in years}, index=[MONTH_NAMES[m - 1] for m in sorted(piv.index)])
    print("\nSHARE OF THE MONTH'S FLAVOR SALES  (#rank among all flavors that month)")
    print(both.to_string())

    out = g.copy()
    out["rank"] = out["rank"].astype("Int64")
    out.round(2).to_csv(f"flavor_years_{slug(pattern)}.csv", index=False)

    # ---- picture
    months_on = sorted(g["month"].unique())
    lo = max(1, months_on[0] - PAD_MONTHS)
    hi = min(12, months_on[-1] + PAD_MONTHS)
    xs = list(range(lo, hi + 1))
    fig, ax = plt.subplots(2, 1, figsize=(11.5, 9.0), gridspec_kw={"height_ratios": [1.2, 1]})
    for k, y in enumerate(years):
        col = YEAR_COLORS[k % len(YEAR_COLORS)]
        gy = g[g["year"] == y].set_index("month")
        ys = [gy["share"].get(m, float("nan")) for m in xs]
        ax[0].plot(xs, ys, "-o", color=col, lw=2.2, ms=7, label=str(y), zorder=3 + k)
        my = mine[mine["year"] == y].sort_values("date")
        day0 = my["date"].min().normalize()
        daily = my.groupby(my["date"].dt.normalize())["qty"].sum().sort_index()
        days = (daily.index - day0).days
        cum = daily.cumsum()
        ax[1].step(list(days), list(cum), where="post", color=col, lw=2.2, label=f"{y}  ({cum.iloc[-1]:.0f} dz)")
    ax[0].set_xticks(xs)
    ax[0].set_xticklabels([MONTH_NAMES[m - 1] for m in xs])
    ax[0].set_ylabel("% of that month's flavor sales")
    ax[0].set_ylim(bottom=0)
    ax[0].set_title(f"{pattern}: share of each month's flavor sales, year by year",
                    loc="left", fontsize=11)
    ax[0].legend(frameon=False, title="year", loc="upper right")
    ax[1].set_xlabel("days since that year's first sale")
    ax[1].set_ylabel("running total (dozens)")
    ax[1].set_title("Running total from launch day (a year that is still running will look short)", loc="left", fontsize=10)
    ax[1].legend(frameon=False, loc="lower right")
    ax[1].set_ylim(bottom=0)
    for a in ax:
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig("flavor_years.png", dpi=150)
    print(f"\nSaved flavor_years.png and flavor_years_{slug(pattern)}.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="One flavor, year vs year")
    ap.add_argument("--flavor", required=True, help="part of the flavor name")
    ap.add_argument("--exact", action="store_true", help="the name must match a flavor exactly")
    ap.add_argument("--years", default="", help="comma list, like 2024,2025,2026 (default: all years it ran)")
    ap.add_argument("files", nargs="+", help="Mini and Regular QuickBooks exports")
    a = ap.parse_args()
    ys = [int(x) for x in re.split(r"[,\s]+", a.years.strip()) if x] if a.years else []
    main(a.files, a.flavor, a.exact, ys)