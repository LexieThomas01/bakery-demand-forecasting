"""
EVERY monthly (rotating) flavor we have had, ranked. Classics are left out.
Customer orders only (priced lines; store order, sampler boxes and comps left out).

Usage (same folder as load_qb_detail.py), all the years you have:
    py all_monthly_flavors_ranked.py "DetailedMini2023.xlsm" "DetailedReg2023.xlsm" "DetailedMini2024.xlsm" "DetailedReg2024.xlsm"

Monthly flavor = in a given year it sold in MAX_MONTHS or fewer calendar months (a month only
counts with MIN_MONTH_DOZENS or more). One bar per flavor. If it ran more than once (another year, or a second stretch
later in the year) the bar is the AVERAGE run, and the label shows each year's dozens in order (a dash = it did not run that year).

Three ways to rank, set RANK_BY (default "share"):
    "share"   = % of the month's flavor sales it took up, averaged over the months it ran. Fair across
                years (sales have shifted) and across busy vs slow months.
    "total"   = dozens sold during the run
    "per_day" = dozens per selling day (fairer when runs are different lengths)
Short runs (fewer than SHORT_RUN_DAYS selling days) stay in the list but are faded and marked *,
so a one-week flavor doesn't look like a flop. EXCLUDE_FLAVORS / MIN_SELLING_DAYS remove flavors outright.
Quantities are DOZENS (0.5 = a half dozen). The data stays on your computer.

Writes: all_monthly_flavors_ranked.csv (one row per flavor), all_monthly_flavors_by_year.csv, all_monthly_flavors_ranked_1.png, _2.png ... (or one all_monthly_flavors_ranked.png if the list is short)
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
RANK_BY = "share"         # "share" = % of the month's flavor sales | "total" = dozens in the run | "per_day" = dozens per selling day
MAX_MONTHS = 3            # sold in this many months or fewer in a year = monthly flavor
MIN_MONTH_DOZENS = 2.0    # a month needs this many dozens to count as "on the menu"
MIN_ORDERS = 3            # a flavor must be ordered at least this many times in a month (order lines) to count as
                          # "on the menu" that month. Stops one stray order from putting a flavor in the wrong month. 0 = off
PER_PAGE = 40             # flavors per picture. A long list is split into all_monthly_flavors_ranked_1.png, _2.png ...
                          # (every page uses the same bar scale, so bars are comparable across pages). 0 = one tall picture
SHORT_RUN_DAYS = 10       # fewer selling days than this = short run (faded, marked *)
MIN_SELLING_DAYS = 0      # drop runs under this many selling days entirely (0 = keep them all)
MIN_RUN_DOZENS = 5.0      # a flavor-year under this many dozens is a test or special order: dropped
EXCLUDE_FLAVORS = [       # leave these out BY NAME (capital letters don't matter)
    # "Firecracker Confetti",
]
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


def build_runs(lines):
    """One row per RUN: a monthly flavor's stretch of consecutive months within a year.
    (A flavor that came back later in the same year, like Jan then Aug-Sep, has two runs.)"""
    d = lines[lines["size"].isin(["Mini", "Regular"]) & (lines["price"] > 0)].copy()
    d["flavor"] = d["flavor"].map(clean_name)
    d = d[~d["flavor"].str.contains(SAMPLER_WORD, case=False)]
    d["year"], d["month"] = d["date"].dt.year, d["date"].dt.month

    fm = d.groupby(["flavor", "year", "month"]).agg(qty=("qty", "sum"), orders=("qty", "size")).reset_index()
    fm = fm[(fm["qty"] >= MIN_MONTH_DOZENS) & (fm["orders"] >= MIN_ORDERS)]
    nm = fm.groupby(["flavor", "year"])["month"].nunique()
    fm = fm[fm.set_index(["flavor", "year"]).index.isin(nm[nm <= MAX_MONTHS].index)].copy()
    # number the blocks of consecutive months
    fm = fm.sort_values(["flavor", "year", "month"])
    new_block = (fm.groupby(["flavor", "year"])["month"].diff() != 1)
    fm["run"] = new_block.groupby([fm["flavor"], fm["year"]]).cumsum()
    mt = d.groupby(["year", "month"])["qty"].sum().rename("month_total")      # all flavor dozens that month
    fm = fm.join(mt, on=["year", "month"])
    fm["share"] = 100 * fm["qty"] / fm["month_total"]
    d = d.merge(fm[["flavor", "year", "month", "run"]], on=["flavor", "year", "month"], how="inner")  # sales in menu months only

    keys = ["flavor", "year", "run"]
    g = d.groupby(keys).agg(dozens=("qty", "sum"), selling_days=("date", "nunique"),
                            first_sale=("date", "min"), last_sale=("date", "max"))
    mini = d[d["size"] == "Mini"].groupby(keys)["qty"].sum().rename("mini_dz")
    g = g.join(mini).fillna({"mini_dz": 0})
    g["per_day"] = g["dozens"] / g["selling_days"]
    g["mini_pct"] = 100 * g["mini_dz"] / g["dozens"]
    g = g.join(fm.groupby(keys)["share"].mean().rename("share"))             # avg % of the month's flavor dozens

    def span(ms):
        ms = sorted(ms)
        return MONTHS[ms[0] - 1] if len(ms) == 1 else f"{MONTHS[ms[0] - 1]}-{MONTHS[ms[-1] - 1]}"
    ran = fm.groupby(keys)["month"].apply(span).rename("ran_in")
    g = g.join(ran).reset_index()
    g["start_month"] = pd.to_datetime(g["first_sale"]).dt.month
    return g, sorted(d["year"].unique())


def main(paths):
    runs, years = build_runs(load_orders(paths))
    if runs.empty:
        sys.exit("No monthly flavors found with these settings.")
    runs.assign(first_sale=runs["first_sale"].dt.date, last_sale=runs["last_sale"].dt.date).round(2) \
        .to_csv("all_monthly_flavors_by_year.csv", index=False)

    # ---- leave-outs (these hide a flavor from the list; nothing else changes)
    names = {n.strip().lower() for n in EXCLUDE_FLAVORS}
    for n in sorted(names - {f.lower() for f in runs["flavor"]}):
        print(f"Note: EXCLUDE_FLAVORS has '{n}' but no monthly flavor has that name (check spelling).")
    drop_name = runs[runs["flavor"].str.lower().isin(names)]
    runs = runs[~runs["flavor"].str.lower().isin(names)]
    drop_days = runs[runs["selling_days"] < MIN_SELLING_DAYS]
    runs = runs[runs["selling_days"] >= MIN_SELLING_DAYS]
    drop_tiny = runs[runs["dozens"] < MIN_RUN_DOZENS]
    runs = runs[runs["dozens"] >= MIN_RUN_DOZENS]
    if not drop_name.empty:
        print("Left out by name: " + ", ".join(sorted(drop_name["flavor"].unique())))
    if not drop_days.empty:
        print(f"Left out, under {MIN_SELLING_DAYS} selling days: " + ", ".join(sorted(drop_days["flavor"].unique())))
    if not drop_tiny.empty:
        print(f"Left out, under {MIN_RUN_DOZENS:g} dz in the year (tests or special orders): "
              + ", ".join(f"{r.flavor} ({r.dozens:.1f})" for r in drop_tiny.itertuples()))
    runs = runs.copy()
    runs["short"] = runs["selling_days"] < SHORT_RUN_DAYS

    key = {"share": "share", "total": "dozens", "per_day": "per_day"}[RANK_BY]
    one = runs.groupby("flavor").agg(runs=("year", "size"), ran_in=("ran_in", lambda s: "/".join(dict.fromkeys(s))),
                                     dozens=("dozens", "mean"), per_day=("per_day", "mean"), share=("share", "mean"),
                                     selling_days=("selling_days", "mean"), mini_pct=("mini_pct", "mean"),
                                     start_month=("start_month", "first"), short=("short", "all"))
    one = one.sort_values(key, ascending=False)
    one["rank"] = range(1, len(one) + 1)
    if len(years) > 1:
        by_year = runs.pivot_table(index="flavor", columns="year", values=key, aggfunc="mean")
        one = one.join(by_year.rename(columns=lambda c: f"yr_{c}"))
    one.round(2).to_csv("all_monthly_flavors_ranked.csv")

    label = {"share": "% of the month's flavor sales", "dozens": "dozens in the run",
             "per_day": "dozens per selling day"}[key]
    print(f"\n{len(one)} monthly flavors, ranked by {label}"
          f"{' (average of runs)' if (one['runs'] > 1).any() else ''}. * = short run (under {SHORT_RUN_DAYS} selling days)")
    t = one[["ran_in", "runs", "share", "dozens", "per_day", "selling_days", "mini_pct"]].copy()
    t.index = [f"{n}{'*' if s else ''}" for n, s in zip(t.index, one["short"])]
    print(t.round(1).to_string())
    print(f"\nMedian monthly flavor: {one['share'].median():.1f}% of its month ({one['dozens'].median():.0f} dz). "
          f"Top quarter starts at {one['share'].quantile(.75):.1f}%. Short runs: {int(one['short'].sum())}.")
    rep = one[one["runs"] > 1]
    if not rep.empty:
        print(f"{len(rep)} flavors ran in more than one year.")

    # ---- pictures (split into pages if the list is long)
    n = len(one)
    per = PER_PAGE if PER_PAGE and PER_PAGE > 0 else n
    pages = max(1, -(-n // per))
    xmax = one[key].max()                       # same scale on every page
    yr = str(years[0]) if len(years) == 1 else f"{years[0]} to {years[-1]}"
    saved = []
    for pg in range(pages):
        sub = one.iloc[pg * per:(pg + 1) * per]
        fig, ax = plt.subplots(figsize=(12.5, max(4.5, 0.25 * len(sub) + 2.2)))
        b = sub.iloc[::-1]
        cols = [SEASON_COLOR[season(int(m))] for m in b["start_month"]]
        bars = ax.barh([f"#{int(r)}  {nm}{'*' if s else ''}" for nm, s, r in zip(b.index, b["short"], b["rank"])],
                       b[key], color=cols)
        for bar, s in zip(bars, b["short"]):
            if s:
                bar.set_alpha(0.45)
                bar.set_hatch("///")
                bar.set_edgecolor("white")
        for y, (nm_, r) in enumerate(b.iterrows()):
            extra = ""
            if len(years) > 1:
                fmt = "{:.1f}%" if key == "share" else "{:.0f}"
                extra = "  |  " + " / ".join("-" if pd.isna(r.get(f"yr_{c}")) else fmt.format(r[f"yr_{c}"]) for c in years) \
                    + f"  ({'/'.join(str(c)[2:] for c in years)})"
            ax.text(r[key] + xmax * 0.008, y,
                    f"{r['ran_in']}  |  {r['share']:.1f}%  |  {r['dozens']:.0f} dz  |  {r['per_day']:.1f}/day{extra}",
                    va="center", fontsize=7.5)
        ax.set_xlim(0, xmax * (1.75 if len(years) == 1 else 2.2))
        ax.set_xlabel(label + (" (average per run)" if (one["runs"] > 1).any() else ""))
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis="y", labelsize=8)
        ax.legend(handles=[Patch(color=c, label=s_) for s_, c in SEASON_COLOR.items()]
                          + [Patch(facecolor="#999", alpha=0.45, hatch="///", edgecolor="white", label=f"short run (<{SHORT_RUN_DAYS} days) *")],
                  frameon=False, loc="lower right", title="season it started")
        pg_txt = f"  |  ranks {int(sub['rank'].iloc[0])}-{int(sub['rank'].iloc[-1])} of {n} (page {pg + 1} of {pages})" if pages > 1 else ""
        ax.set_title(f"Every monthly flavor, ranked by {label}  |  {yr}  |  customer orders only{pg_txt}",
                     loc="left", fontsize=12)
        fig.tight_layout()
        fn = "all_monthly_flavors_ranked.png" if pages == 1 else f"all_monthly_flavors_ranked_{pg + 1}.png"
        fig.savefig(fn, dpi=150)
        plt.close(fig)
        saved.append(fn)
    print("\nSaved all_monthly_flavors_ranked.csv, all_monthly_flavors_by_year.csv, " + ", ".join(saved))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1:])