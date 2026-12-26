"""
Same-day vs. pre-orders: how much of the business has moved to same-day (walk-in) sales?
An ANALYSIS tool (not a forecast). Separate from store_order_model.py and shelf_analysis.py.

Usage (Windows):  py same_day_vs_orders.py "Updated Bakery Data Log.xlsx" daily_table_model.csv

pre-orders  = customer orders on the schedule for that day (dozens)
same-day    = what walk-in customers bought (dozens). On days that sold out or ran thin, sales understate what
              customers wanted, so we add an ESTIMATE of the missed sales (same method as store_order_model.py).
              The table also shows plain "sold" so you can see both.
share       = same-day / (pre-orders + same-day)
Everything is dozens PER OPEN DAY, so years with different numbers of days compare fairly.
"""
import sys
import numpy as np, pandas as pd

# ---------------- EDIT ME ----------------
REGULAR_ONLY = True        # True = skip holiday and lead-up days (they swing both numbers a lot)
WEEKDAYS = [2, 3, 4, 5, 6] # days to count: Wed to Sun (Mon = 0)
SHARE_AFTER_3PM = 0.2      # share of a day's walk-in sales after 3 PM (same assumption as the model)
OPEN = {2: (10, 17.5), 3: (10, 17.5), 4: (10, 17.5), 5: (10, 17), 6: (10, 14)}
MAX_UPLIFT = 1.6
THIN_DOZENS = 2.0
MIN_DAYS = 5               # a month/year cell with fewer days than this is left out (too few to trust)
SHORT_MONTHS = [1, 2, 3]   # picture 1 compares these months across every year that has them
LONG_YEARS = [2023, 2024, 2025]   # picture 2 compares these years, using the months they ALL have
FILL_MISSING_EXTRAS = True       # True = a day with leftovers written but the extras forgotten is kept, using the usual bake for that weekday
# -----------------------------------------

xlsx, calcsv = sys.argv[1], sys.argv[2]
e = pd.read_excel(xlsx, sheet_name="Computer Entry")
e["date"] = pd.to_datetime(e["date"])
need = ["extras_mini", "extras_regular", "leftover_mini", "leftover_regular"]
for c in need + ["house_regular_dozens", "house_mini_dozens"]:
    e[c] = pd.to_numeric(e[c], errors="coerce")
for c in ("rebaked_minis", "rebaked_regulars"):
    e[c] = pd.to_numeric(e[c], errors="coerce").fillna(0) if c in e else 0
# ---- forgotten EXTRAS: fill with the usual bake for that weekday (leftovers are never filled) ----
if FILL_MISSING_EXTRAS:
    _ex = ["extras_mini", "extras_regular"]
    _lf = ["leftover_mini", "leftover_regular"]
    _ok = e[need].notna().all(axis=1) & (e.extras_mini >= 30) & (e.extras_regular >= 30)
    _good = e[_ok].copy()
    _good["_wd"], _good["_yr"] = _good.date.dt.dayofweek, _good.date.dt.year
    _gap = e.index[e[_lf].notna().all(axis=1) & e[_ex].isna().any(axis=1) & e.house_regular_dozens.notna()]
    e["extras_filled"] = False
    _done = []
    for _i in _gap:
        _wd, _yr = e.at[_i, "date"].dayofweek, e.at[_i, "date"].year
        for _c in _ex:
            if pd.isna(e.at[_i, _c]):
                _same_year = _good[(_good._wd == _wd) & (_good._yr == _yr)][_c]
                _any_year = _good[_good._wd == _wd][_c]
                _pool = _same_year if len(_same_year) >= 8 else _any_year
                if len(_pool) >= 8:
                    e.at[_i, _c] = float(_pool.median())
                    e.at[_i, "extras_filled"] = True
        if e.at[_i, "extras_filled"]:
            _done.append(e.at[_i, "date"].strftime("%Y-%m-%d"))
    if _done:
        print(f"Filled forgotten extras on {len(_done)} days with the usual bake for that weekday "
              f"(typical +/- 2 dz): " + ", ".join(_done))
else:
    e["extras_filled"] = False
e = e[e[need].notna().all(axis=1)].copy()
sus = e[(e.extras_mini < 30) | (e.extras_regular < 30)]
if len(sus):
    print("WARNING: extras under 30 cupcakes (dozens typed without *12?). Skipping:",
          ", ".join(sus.date.dt.strftime("%Y-%m-%d")))
    e = e.drop(sus.index)
e["stock"] = (e.house_regular_dozens + e.house_mini_dozens) + \
             (e.extras_mini + e.extras_regular + e.rebaked_minis + e.rebaked_regulars) / 12
e["left"] = (e.leftover_mini + e.leftover_regular) / 12
e["sold"] = e.stock - e.left
e = e[e.sold >= 0]
e["so_flag"] = e.get("sold_out_early", pd.Series(index=e.index, dtype=object)).astype(str).str.upper().eq("Y")
e["so_time"] = e.get("sold_out_time", pd.Series(index=e.index, dtype=object))

def share_sold_by(t, wd):
    o, c = OPEN.get(wd, (10, 17.5))
    if wd == 6:
        return float(np.clip((t - o) / (c - o), 0.05, 1))
    before = 1 - SHARE_AFTER_3PM
    if t <= 15:
        return float(np.clip(before * (t - o) / (15 - o), 0.05, 1))
    return float(np.clip(before + SHARE_AFTER_3PM * (t - 15) / (c - 15), 0.05, 1))

def estimate_demand(r):
    wd = r.date.day_of_week
    hrs = None
    if hasattr(r.so_time, "hour"):
        hrs = r.so_time.hour + r.so_time.minute / 60
        if hrs < 8: hrs += 12                      # a typed 3:50 means 3:50 PM
    if r.so_flag or r.left < 0.5:
        mult = 1 / share_sold_by(hrs, wd) if hrs else 1.15
        return r.sold * min(mult, MAX_UPLIFT)
    if r.left < THIN_DOZENS:
        return r.sold + 0.5 * (THIN_DOZENS - r.left)
    return r.sold

e["demand"] = e.apply(estimate_demand, axis=1)
m = pd.read_csv(calcsv, parse_dates=["date"])
d = e[["date", "demand", "sold", "left"]].merge(m[m.train_ok == 1], on="date").sort_values("date").reset_index(drop=True)
hol = [h for h in m.columns if h.endswith("_day") or h.endswith("_lead")]
special = hol + ["bakery_birthday", "early_december"]
d["regular"] = (d[special].sum(axis=1) == 0)
d = d[d.date.dt.dayofweek.isin(WEEKDAYS)]
if REGULAR_ONLY:
    d = d[d.regular]
d = d.assign(year=d.date.dt.year, month=d.date.dt.month, pre=d.paid_total_dozens)
d["same_day"] = d.demand
d["share"] = d.same_day / (d.pre + d.same_day)
d["share_sold"] = d.sold / (d.pre + d.sold)
scope = "regular days only" if REGULAR_ONLY else "all days"
MN = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

def summarize(g):
    return pd.Series({"days": len(g), "pre": g.pre.mean(), "same_day": g.same_day.mean(), "sold": g.sold.mean(),
                      "share": g.same_day.sum() / (g.pre.sum() + g.same_day.sum()),
                      "share_sold": g.sold.sum() / (g.pre.sum() + g.sold.sum())})

def print_table(df, title):
    s = df.groupby("year").apply(summarize, include_groups=False)
    print(f"\n{title}")
    print(f"{'year':6s}{'days':>6s}{'pre-orders':>12s}{'same-day':>10s}{'(sold)':>8s}{'total':>8s}{'same-day share':>16s}{'(sold only)':>13s}")
    prev = None
    for y, r in s.iterrows():
        chg = ""
        if prev is not None:
            chg = f"   vs prev year: pre-orders {100*(r.pre/prev.pre-1):+.0f}%, same-day {100*(r.same_day/prev.same_day-1):+.0f}%"
        print(f"{y:<6d}{int(r.days):>6d}{r.pre:>12.1f}{r.same_day:>10.1f}{r.sold:>8.1f}{r.pre + r.same_day:>8.1f}{100*r.share:>15.0f}%{100*r.share_sold:>12.0f}%{chg}")
        prev = r
    return s

print(f"\nSAME-DAY vs PRE-ORDERS  |  {len(d)} days ({scope}, Wed to Sun)  |  dozens per open day")
print("pre-orders = customer orders on the schedule; same-day = walk-in demand (estimate adds missed sales on sold-out/thin days)")

# picture 1 group: the short months, years that have enough days in every one of them
ok_short = [y for y in sorted(d.year.unique())
            if all(((d.year == y) & (d.month == mo)).sum() >= MIN_DAYS for mo in SHORT_MONTHS)]
A = d[d.year.isin(ok_short) & d.month.isin(SHORT_MONTHS)]
labA = f"{MN[SHORT_MONTHS[0]-1]} to {MN[SHORT_MONTHS[-1]-1]}"
sA = print_table(A, f"LIKE FOR LIKE 1: {labA}, years {ok_short[0]} to {ok_short[-1]}") if ok_short else None

# picture 2 group: the years in LONG_YEARS, months they all have
LY = [y for y in LONG_YEARS if y in set(d.year)]
common = [mo for mo in range(1, 13) if all(((d.year == y) & (d.month == mo)).sum() >= MIN_DAYS for y in LY)]
B = d[d.year.isin(LY) & d.month.isin(common)]
labB = ", ".join(MN[mo - 1] for mo in common)
sB = print_table(B, f"LIKE FOR LIKE 2: {LY[0]} to {LY[-1]}, months all years have ({labB})") if common else None

# month by month, year by year
mm = d.groupby(["month", "year"]).apply(summarize, include_groups=False).reset_index()
mm = mm[mm.days >= MIN_DAYS]
mm.round(3).to_csv("same_day_by_month.csv", index=False)
yy = d.groupby("year").apply(summarize, include_groups=False).reset_index()
yy.round(3).to_csv("same_day_by_year.csv", index=False)
print("\nSAME-DAY SHARE BY MONTH AND YEAR  (% of dozens that were same-day; days in brackets; blank = fewer than "
      f"{MIN_DAYS} days)")
yrs = sorted(d.year.unique())
print(f"{'':6s}" + "".join(f"{y:>12d}" for y in yrs))
for mo in range(1, 13):
    cells = []
    for y in yrs:
        r = mm[(mm.month == mo) & (mm.year == y)]
        cells.append(f"{100*r.share.iloc[0]:.0f}% ({int(r.days.iloc[0])})".rjust(12) if len(r) else " " * 12)
    if mm[mm.month == mo].shape[0]:
        print(f"{MN[mo-1]:6s}" + "".join(cells))
print("\nWrote same_day_by_year.csv and same_day_by_month.csv")

# ---- picture: same_day_vs_orders.png ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
INK, MUTED, GRIDC = "#1a1a1a", "#666666", "#e4e4e4"
PRE, SAME = "#b8c4d6", "#2a7de1"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#bbbbbb", "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})

def stack_panel(ax, s, title):
    ys = list(s.index)
    x = np.arange(len(ys))
    ax.bar(x, s.pre, color=PRE, width=0.62, edgecolor="white", linewidth=1.6)
    ax.bar(x, s.same_day, bottom=s.pre, color=SAME, width=0.62, edgecolor="white", linewidth=1.6)
    for i, (y, r) in enumerate(s.iterrows()):
        ax.text(i, r.pre / 2, f"{r.pre:.0f}", ha="center", va="center", fontsize=11.5, color=INK, fontweight="bold")
        ax.text(i, r.pre + r.same_day / 2, f"{r.same_day:.0f}", ha="center", va="center", fontsize=11.5, color="white", fontweight="bold")
        ax.text(i, r.pre + r.same_day + 1.5, f"{100*r.share:.0f}% same-day", ha="center", va="bottom", fontsize=11, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([f"{y}\n{int(s.loc[y, 'days'])} days" for y in ys], fontsize=11)
    ax.set_ylim(0, (s.pre + s.same_day).max() * 1.2)
    ax.set_ylabel("dozens per open day", fontsize=11)
    ax.grid(axis="y", color=GRIDC, lw=1); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK)

fig, axs = plt.subplots(1, 3, figsize=(18, 6.6), gridspec_kw={"width_ratios": [1, 0.85, 1.3]})
fig.patch.set_facecolor("white")
if sA is not None: stack_panel(axs[0], sA, f"{labA}, every year")
else: axs[0].axis("off")
if sB is not None: stack_panel(axs[1], sB, f"{LY[0]} to {LY[-1]}, same months")
else: axs[1].axis("off")
ax = axs[2]
cmap = {y: c for y, c in zip(yrs, ["#bcd3f0", "#7fb0ea", "#2a7de1", "#143f7a", "#0a1f3d"][-len(yrs):] if len(yrs) <= 5 else [])}
for y in yrs:
    r = mm[mm.year == y].sort_values("month")
    if len(r):
        ax.plot(r.month, 100 * r.share, marker="o", markersize=6.5, lw=2.2, color=cmap.get(y, "#2a7de1"), label=str(y))
        ax.text(r.month.iloc[-1] + 0.15, 100 * r.share.iloc[-1], str(y), fontsize=10.5, color=cmap.get(y, INK), va="center", fontweight="bold")
ax.set_xticks(range(1, 13)); ax.set_xticklabels(MN, fontsize=10.5)
ax.set_xlim(0.6, 12.9)
ax.set_ylabel("same-day share of dozens (%)", fontsize=11)
ax.grid(axis="y", color=GRIDC, lw=1); ax.set_axisbelow(True)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
ax.set_title("Same-day share, month by month", loc="left", fontsize=13, fontweight="bold", color=INK)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(facecolor=PRE, label="pre-orders (on the schedule)"), Patch(facecolor=SAME, label="same-day (walk-in)")],
           loc="lower center", ncol=2, frameon=False, fontsize=11.5)
fig.suptitle("How much of the business has moved to same-day?", x=0.01, ha="left", fontsize=17, fontweight="bold", color=INK)
fig.text(0.01, 0.915, f"Dozens per open day, Wed to Sun, {scope}. Same-day includes an estimate of sales missed on sold-out or thin days. "
         f"Only months with {MIN_DAYS}+ days are used.", color=MUTED, fontsize=11)
fig.tight_layout(rect=(0, 0.06, 1, 0.9))
fig.savefig("same_day_vs_orders.png", dpi=150, facecolor="white")
print("Saved same_day_vs_orders.png")