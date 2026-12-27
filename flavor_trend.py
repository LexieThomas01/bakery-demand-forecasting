"""
ONE FLAVOR'S TREND over time: how a flavor grows, peaks or fades, month by month.
Customer orders only (priced lines; store order, sampler boxes and comps left out).

Usage (same folder as load_qb_detail.py AND all_monthly_flavors_ranked.py), all the years you have:
    py flavor_trend.py --flavor "Dot Cupcake" "DetailedMini2023.xlsm" "DetailedReg2023.xlsm" ...
or let PowerShell find every export:
    py "python files\\flavor_trend.py" --flavor "Dot Cupcake" (Get-ChildItem -Recurse -Filter "Detailed*.xlsm").FullName

How far back: --months 12 (just the latest 12 months) or --from 2025-06 (start at that month). Or set
SHOW_LAST_MONTHS / SHOW_FROM at the top of this file. Default is every month in your files.

--flavor can be a piece of the name (capital letters don't matter). Every flavor whose name contains it is
printed and counted together, so check the list it prints (add --exact to match one name only). Repeat --flavor to put flavors side by side:
    --flavor "Dot Cupcake" --flavor "Butter Cup"

What you get, for each month:
    share  = % of ALL flavor dozens sold that month (fair when busy and slow months differ; the main line)
    rank   = where it placed among every flavor that month (1 = best seller)
    dozens, orders (order lines), mini %, selling days
and a printout of when it launched, its peak, and whether it is still climbing.

Writes: flavor_trend_<name>.csv (one file per flavor) and flavor_trend.png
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
MIN_ORDERS = 3            # a month with fewer order lines than this is shown faded (too few orders to trust)
RANK_MIN_DOZENS = 2.0     # flavors under this many dozens in a month are not counted when working out rank
TREND_MONTHS = 3          # "still climbing?" compares the latest this-many full months with the ones before
SHOW_LAST_MONTHS = 0      # only look at the most recent this-many months (0 = all of them). Or use --months 12 when you run it
SHOW_FROM = ""            # or start at a month, like "2025-06" ("" = from the start). Or use --from 2025-06
# ------------------------------------------

COLORS = ["#c8553d", "#2a6f97", "#66a182", "#edae49"]
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def prep(lines):
    d = lines[lines["size"].isin(["Mini", "Regular"]) & (lines["price"] > 0)].copy()
    d["flavor"] = d["flavor"].map(amf.clean_name)
    d = d[~d["flavor"].str.contains(amf.SAMPLER_WORD, case=False)]
    d["ym"] = d["date"].dt.to_period("M")
    return d


def trend_for(d, pattern, month_index, last_day, exact=False):
    if exact:
        mask = d["flavor"].str.lower() == pattern.strip().lower()
    else:
        mask = d["flavor"].str.contains(re.escape(pattern), case=False)
    names = sorted(d.loc[mask, "flavor"].unique())
    if not names:
        return None, names
    mine = d[mask]
    month_total = d.groupby("ym")["qty"].sum()
    fm = d.groupby(["ym", "flavor"])["qty"].sum().reset_index()
    fm = fm[fm["qty"] >= RANK_MIN_DOZENS]
    fm["rank"] = fm.groupby("ym")["qty"].rank(ascending=False, method="min")
    fm["n_flavors"] = fm.groupby("ym")["flavor"].transform("size")
    g = mine.groupby("ym").agg(dozens=("qty", "sum"), orders=("qty", "size"),
                               selling_days=("date", "nunique"),
                               mini_dz=("qty", lambda s: s[mine.loc[s.index, "size"] == "Mini"].sum()))
    t = pd.DataFrame(index=month_index).join(g).fillna({"dozens": 0, "orders": 0, "selling_days": 0, "mini_dz": 0})
    t["month_flavor_dz"] = month_total.reindex(month_index)
    t["share"] = 100 * t["dozens"] / t["month_flavor_dz"]
    t["mini_pct"] = 100 * t["mini_dz"] / t["dozens"].where(t["dozens"] > 0)
    # rank: combined flavor ranks by its best-selling matching name that month
    rk = fm[fm["flavor"].isin(names)].groupby("ym")["rank"].min()
    nf = fm.groupby("ym")["n_flavors"].first()
    t["rank"] = rk.reindex(month_index)
    t["n_flavors"] = nf.reindex(month_index)
    t["partial"] = [bool(p == pd.Period(last_day, "M") and last_day < p.end_time.normalize()) for p in month_index]
    return t, names


def slug(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_").lower()


def main(paths, patterns, exact=False, months=None, start=None):
    lines = amf.load_orders(paths)
    d = prep(lines)
    first, last_day = d["date"].min().normalize(), d["date"].max().normalize()
    month_index = pd.period_range(first.to_period("M"), last_day.to_period("M"), freq="M")
    months = SHOW_LAST_MONTHS if months is None else months
    start = (SHOW_FROM or None) if start is None else start
    if start:
        month_index = month_index[month_index >= pd.Period(start, "M")]
    if months and months > 0:
        month_index = month_index[-months:]
    if len(month_index) == 0:
        sys.exit("No months left with those settings. Check --from / --months.")
    print(f"Looking at {len(month_index)} months: {month_index[0]} to {month_index[-1]}")
    results = []
    for pat in patterns:
        t, names = trend_for(d, pat, month_index, last_day, exact)
        if t is None:
            near = sorted({f for f in d["flavor"].unique() if pat.lower()[:4] in f.lower()})[:15]
            print(f"\nNo flavor name contains '{pat}'." + (f" Close names: {', '.join(near)}" if near else ""))
            continue
        print(f"\n'{pat}' matches: {', '.join(names)}")
        results.append((pat, names, t))
    if not results:
        sys.exit("Nothing to show. Check the spelling.")

    fig, ax = plt.subplots(2, 1, figsize=(12.5, 8.6), gridspec_kw={"height_ratios": [1.5, 1]}, sharex=True)
    x = list(range(len(month_index)))
    labels = [f"{MONTH_NAMES[p.month - 1]}\n{p.year}" if (p.month == 1 or i == 0) else MONTH_NAMES[p.month - 1]
              for i, p in enumerate(month_index)]
    for k, (pat, names, t) in enumerate(results):
        col = COLORS[k % len(COLORS)]
        on = t["dozens"] > 0
        if not on.any():
            continue
        f_i = int(t.index[on][0].ordinal - month_index[0].ordinal)
        l_i = int(t.index[on][-1].ordinal - month_index[0].ordinal)
        xs = [i for i in range(f_i, l_i + 1)]
        ys = [t["share"].iloc[i] if t["dozens"].iloc[i] > 0 else float("nan") for i in xs]   # gap = not on sale
        ax[0].plot(xs, ys, color=col, lw=2, label=pat if len(names) == 1 else f"{pat} (+{len(names) - 1} more names)")
        for i in xs:
            if t["dozens"].iloc[i] <= 0:
                continue
            faded = (t["orders"].iloc[i] < MIN_ORDERS) or t["partial"].iloc[i]
            ax[0].plot(i, t["share"].iloc[i], "o", ms=7, color="white" if faded else col, mec=col, mew=1.6, zorder=3)
            r = t["rank"].iloc[i]
            if pd.notna(r) and len(results) == 1:       # rank labels only when one flavor is shown (they collide otherwise)
                ax[0].annotate(f"#{int(r)}", (i, t["share"].iloc[i]), textcoords="offset points", xytext=(0, 9),
                               ha="center", fontsize=8, color=col)
        ax[1].bar([i + (k - (len(results) - 1) / 2) * 0.8 / len(results) for i in x], t["dozens"],
                  width=0.8 / len(results), color=col, alpha=0.85, label=pat)
        out = t.copy()
        out.index = out.index.astype(str)
        out["rank"] = out["rank"].astype("Int64")
        out.drop(columns=["partial"]).round(2).to_csv(f"flavor_trend_{slug(pat)}.csv", index_label="month")

    ax[0].set_ylabel("% of all flavor sales that month")
    ax[0].set_title("Share of each month's flavor sales" + ("  |  #rank among all flavors" if len(results) == 1 else "")
                    + "  |  hollow dot = under 3 orders or a partial month", loc="left", fontsize=11)
    ax[0].legend(frameon=False, loc="lower right", ncol=len(results))
    ax[1].set_ylabel("dozens sold")
    ax[1].set_title("Dozens sold per month (partial months look smaller)", loc="left", fontsize=10)
    ax[1].set_xticks(x[::1])
    ax[1].set_xticklabels(labels, fontsize=7.5)
    for a in ax:
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.margins(x=0.01)
    ax[0].set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig("flavor_trend.png", dpi=150)

    # ---- plain-language summary
    for pat, names, t in results:
        on = t[t["dozens"] > 0]
        if on.empty:
            continue
        full = on[~on["partial"]]
        print(f"\n===== {pat} =====")
        print(f"First sold: {on.index[0]}.  Months on sale: {len(on)}.  Total: {on['dozens'].sum():.0f} dz.")
        show = t.loc[on.index[0]:, ["dozens", "orders", "share", "rank", "n_flavors", "mini_pct", "selling_days"]].copy()
        show.index = show.index.astype(str)
        show["rank"] = show["rank"].astype("Int64")
        print(show.round(1).to_string())
        if len(full):
            pk = full["share"].idxmax()
            print(f"Peak month: {pk} at {full.loc[pk, 'share']:.1f}% of flavor sales"
                  f"{' (rank #' + str(int(full.loc[pk, 'rank'])) + ')' if pd.notna(full.loc[pk, 'rank']) else ''}.")
            lastm = full.index[-1]
            print(f"Latest full month: {lastm} at {full.loc[lastm, 'share']:.1f}%"
                  f"{' (rank #' + str(int(full.loc[lastm, 'rank'])) + ')' if pd.notna(full.loc[lastm, 'rank']) else ''}.")
            if len(full) >= 2 * TREND_MONTHS:
                a = full["share"].iloc[-TREND_MONTHS:].mean()
                b = full["share"].iloc[-2 * TREND_MONTHS:-TREND_MONTHS].mean()
                chg = (a / b - 1) * 100 if b else float("nan")
                verdict = ("still climbing" if chg > 10 else "holding steady" if chg > -10 else "fading")
                print(f"Last {TREND_MONTHS} full months averaged {a:.1f}% vs {b:.1f}% the {TREND_MONTHS} before "
                      f"({chg:+.0f}%): {verdict}.")
                if len(full) >= 12 + TREND_MONTHS:
                    now = full["share"].iloc[-TREND_MONTHS:]
                    ago = full["share"].reindex([p - 12 for p in now.index])
                    if ago.notna().all() and ago.mean() > 0:
                        print(f"Same {TREND_MONTHS} months a year earlier: {ago.mean():.1f}% -> now {now.mean():.1f}% "
                              f"({(now.mean() / ago.mean() - 1) * 100:+.0f}%). This one ignores seasons, so trust it over the line above "
                              f"for flavors that sell more in some seasons.")
            elif len(full) >= 2:
                print(f"Only {len(full)} full months so far: first {full['share'].iloc[0]:.1f}% -> latest {full['share'].iloc[-1]:.1f}%. "
                      f"Too early to call a trend.")
        low = on[(on['orders'] < MIN_ORDERS)]
        if len(low):
            print(f"Months with under {MIN_ORDERS} orders (shown hollow, don't lean on them): " + ", ".join(map(str, low.index)))
    print("\nSaved flavor_trend.png and one flavor_trend_<name>.csv per flavor.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="One flavor's trend over time")
    ap.add_argument("--flavor", action="append", required=True, help="part of the flavor name; repeat for several")
    ap.add_argument("--months", type=int, default=None, help="only the most recent N months (e.g. 12)")
    ap.add_argument("--from", dest="start", default=None, help="start at this month, like 2025-06")
    ap.add_argument("--exact", action="store_true", help="the name must match a flavor exactly (not just contain it)")
    ap.add_argument("files", nargs="+", help="Mini and Regular QuickBooks exports")
    a = ap.parse_args()
    main(a.files, a.flavor, a.exact, a.months, a.start)