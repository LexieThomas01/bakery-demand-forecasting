"""
Shelf analysis: how often did the shelf run thin, sell out, or end up way over?
This is an ANALYSIS tool, not a forecast. It does not touch store_order_model.py.

Usage (Windows):  py shelf_analysis.py "Updated Bakery Data Log.xlsx" daily_table_model.csv

Every day with all four handwritten numbers (extras and leftovers) is sorted into one of four buckets:
  sold out    = flagged sold out early, or under 0.5 dz left
  thin        = 0.5 to under THIN_DOZENS left (options were slim; could have sold more)
  comfortable = THIN_DOZENS to under OVERSHOOT_DOZENS left
  overshoot   = OVERSHOOT_DOZENS or more left over (baked a lot more than sold)
"""
import sys
import numpy as np, pandas as pd

# ---------------- EDIT ME ----------------
FROM_DATE, TO_DATE = "2023-01-01", "2026-12-31"   # which days to look at
IGNORE_LEAD_UPS = True    # True = only the holiday DAYS themselves (and bakery birthday, early December) are skipped; lead-up windows count as normal days
REGULAR_ONLY = True        # True = tables skip holiday / lead-up days (standout lists still show them, with a flag)
THIN_DOZENS = 2.0          # leftover under this = "thin"
OVERSHOOT_DOZENS = 8.0     # leftover at or above this = "overshoot" (a lot more than needed)
TARGET_LEFT = 2.0          # the leftover you are aiming for; extra beyond this counts as over-baking
TOP_N = 10                 # how many standout days to list
GRID_FROM, GRID_TO = "2026-01-01", "2026-12-31"   # the weekday-by-month grid uses only these dates (one year = a year's worth)
GRID_OVER_DOZENS = 7.0   # the grid counts a day as "overshot" when this many dozens or more were left over
SHOW_CELLS = [("Friday", 3), ("Wednesday", 1)]   # (weekday, month) cells that get a day-by-day list, e.g. all Fridays in March
FOCUS_MONTHS = [1, 12]   # months that also get their own big comparison picture (1 = January ... 12 = December)
MIN_DAYS = 5               # a cell with fewer days than this is marked with * (too few days to trust)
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

m = pd.read_csv(calcsv, parse_dates=["date"])
d = e[["date", "stock", "left", "sold", "so_flag", "so_time"]].merge(m[m.train_ok == 1], on="date").sort_values("date").reset_index(drop=True)
d = d[(d.date >= FROM_DATE) & (d.date <= TO_DATE)].reset_index(drop=True)
if d.empty:
    sys.exit(f"No days found between {FROM_DATE} and {TO_DATE}. Data in the sheet: {e.date.min():%Y-%m-%d} to {e.date.max():%Y-%m-%d}")

hol = [h for h in m.columns if (h.endswith("_day") or h.endswith("_lead"))]
special = hol + ["bakery_birthday", "early_december"]
skip_cols = [h for h in special if not (IGNORE_LEAD_UPS and h.endswith("_lead"))]
d["regular"] = (d[skip_cols].sum(axis=1) == 0)
d["flags"] = d.apply(lambda r: ", ".join(h for h in special if r[h] == 1), axis=1)

d["sold_out"] = d.so_flag | (d["left"] < 0.5)
d["outcome"] = np.select(
    [d.sold_out, d["left"] < THIN_DOZENS, d["left"] >= OVERSHOOT_DOZENS],
    ["sold out", "thin", "overshoot"], default="comfortable")
d["short"] = d.outcome.isin(["sold out", "thin"])
d["over_target"] = (d["left"] - TARGET_LEFT).clip(lower=0)
d["weekday"] = d.date.dt.day_name()
d["month"] = d.date.dt.month
d["year"] = d.date.dt.year

t = d[d.regular] if REGULAR_ONLY else d
order = [w for w in ["Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "Monday"] if w in set(t.weekday)]
MN = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

def pc(x): return f"{100 * x:.0f}%"
def table(g, rows, label):
    print(f"\n{label:12s} {'days':>5s} {'sold out':>9s} {'thin':>6s} {'SHORT':>7s} {'comfy':>7s} {'overshoot':>10s} {'avg left':>9s} {'median':>7s} {'over-baked':>11s}")
    for k in rows:
        s = g.get_group(k)
        star = "*" if len(s) < MIN_DAYS else " "
        print(f"{str(k):12s} {len(s):5d}{star}{pc((s.outcome=='sold out').mean()):>8s} {pc((s.outcome=='thin').mean()):>6s} "
              f"{pc(s.short.mean()):>7s} {pc((s.outcome=='comfortable').mean()):>7s} {pc((s.outcome=='overshoot').mean()):>10s} "
              f"{s['left'].mean():>8.1f}  {s['left'].median():>6.1f} {s.over_target.mean():>10.1f}")

scope = ("regular days only (no holiday days)" if IGNORE_LEAD_UPS else "regular days only (no holiday or lead-up days)") if REGULAR_ONLY else "all days"
print(f"\nSHELF ANALYSIS  {d.date.min():%Y-%m-%d} to {d.date.max():%Y-%m-%d}  |  {len(t)} of {len(d)} days in the tables: {scope}")
print(f"sold out = under 0.5 dz left or flagged | thin = under {THIN_DOZENS:g} dz | overshoot = {OVERSHOOT_DOZENS:g} dz or more left")
print("SHORT = sold out + thin.  over-baked = average dozens left beyond the target of "
      f"{TARGET_LEFT:g} dz.  * = fewer than {MIN_DAYS} days, don't trust.")

tot = t.outcome.value_counts()
print(f"\nALL OPEN DAYS: {pc(t.short.mean())} short ({pc((t.outcome=='sold out').mean())} sold out), "
      f"{pc((t.outcome=='overshoot').mean())} overshoot, average {t['left'].mean():.1f} dz left, "
      f"{t.over_target.mean():.1f} dz per day beyond the target")

table(t.groupby("weekday"), order, "BY WEEKDAY")
table(t.groupby("year"), sorted(t.year.unique()), "BY YEAR")
mg = t.groupby("month")
table(mg, [k for k in range(1, 13) if k in mg.groups], "BY MONTH (#)")

# Fri / Sat / Sun by month: % short, with the number of days
print("\nHOW OFTEN SHORT, BY WEEKDAY AND MONTH  (% of days short, number of days in brackets, * = too few days)")
wds = [w for w in ["Wednesday", "Thursday", "Friday", "Saturday", "Sunday"] if w in set(t.weekday)]
print(f"{'':6s}" + "".join(f"{w[:3]:>11s}" for w in wds))
for mo in range(1, 13):
    if mo not in mg.groups: continue
    cells = []
    for w in wds:
        s = t[(t.month == mo) & (t.weekday == w)]
        cells.append(f"{pc(s.short.mean()) + ' (' + str(len(s)) + ')' + ('*' if len(s) < MIN_DAYS else ''):>11s}" if len(s) else f"{'-':>11s}")
    print(f"{MN[mo-1]:6s}" + "".join(cells))

def show(df, cols, title, extra=None):
    print(f"\n{title}")
    out = df[cols].copy()
    out["date"] = out.date.dt.strftime("%a %Y-%m-%d")
    for c in ("stock", "sold", "left"):
        if c in out: out[c] = out[c].round(1)
    print(out.rename(columns={"stock": "had", "left": "left"}).to_string(index=False))

over = d.sort_values("left", ascending=False).head(TOP_N)
show(over, ["date", "stock", "sold", "left", "precip_in", "flags"], f"BIGGEST OVERSHOOTS: the {TOP_N} days with the most left over (any day; flags show holiday or lead-up)")

so = d[d.sold_out].copy()
def hrs(x):
    """sold-out time as hours on a 24h clock. A bakery closes at 5:30, so a typed 3:50 means 3:50 PM."""
    if not hasattr(x, "hour"): return np.nan
    h = x.hour + x.minute / 60
    return h + 12 if h < 8 else h
def tstr(x):
    h = hrs(x)
    if np.isnan(h): return ""
    hh, mm = int(h), int(round((h - int(h)) * 60))
    return f"{hh - 12 if hh > 12 else hh}:{mm:02d} {'PM' if hh >= 12 else 'AM'}"
so["sold_out_at"] = so.so_time.apply(tstr)
so["hour"] = so.so_time.apply(hrs)
so = so.sort_values(["hour", "left"], na_position="last").head(TOP_N)
show(so, ["date", "stock", "sold", "left", "sold_out_at", "flags"], f"EARLIEST SELL-OUTS: the {TOP_N} sold-out days with the earliest sell-out time")

# how often the same weekday is short several times in a row
print("\nSTREAKS: weeks in a row (same weekday, regular days) that ended SHORT")
for w in wds:
    s = t[t.weekday == w].sort_values("date")
    best = cur = 0
    last_end = None
    for _, r in s.iterrows():
        if r.short:
            cur = cur + 1 if (last_end is not None and (r.date - last_end).days <= 8) else 1
            best = max(best, cur)
            last_end = r.date
        else:
            cur = 0; last_end = None
    print(f"  {w:10s} longest run of short {w}s in a row: {best}")

d.drop(columns=["so_time"]).to_csv("shelf_analysis_days.csv", index=False)
print("\nWrote shelf_analysis_days.csv (every day with its bucket: sold out / thin / comfortable / overshoot)")

# ---- picture: shelf_analysis.png ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
INK, MUTED, GRIDC = "#1a1a1a", "#666666", "#e4e4e4"
COL = {"sold out": "#c0392b", "thin": "#e8a33d", "comfortable": "#cfd8e3", "overshoot": "#2a7de1"}
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#bbbbbb", "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1, 1.2]})
fig.patch.set_facecolor("white")
order_plot = [w for w in order if (t.weekday == w).sum() >= MIN_DAYS]   # skip a weekday you were almost never open
ys = np.arange(len(order_plot))[::-1]
for y, w in zip(ys, order_plot):
    s = t[t.weekday == w]
    left0 = 0
    for k in ["sold out", "thin", "comfortable", "overshoot"]:
        v = (s.outcome == k).mean()
        a1.barh(y, v * 100, left=left0, color=COL[k], edgecolor="white", linewidth=2, height=0.62)
        if v >= 0.07:
            a1.text(left0 + v * 50, y, f"{v*100:.0f}%", ha="center", va="center", fontsize=10.5,
                    color="white" if k in ("sold out", "overshoot") else INK, fontweight="bold")
        left0 += v * 100
    a1.text(101.5, y, f"{len(s)} days", va="center", fontsize=10, color=MUTED)
a1.set_yticks(ys); a1.set_yticklabels(order_plot, fontsize=12)
a1.set_xlim(0, 112); a1.set_xticks([0, 25, 50, 75, 100]); a1.set_xticklabels([f"{x}%" for x in (0, 25, 50, 75, 100)])
a1.set_title("How each weekday ended", loc="left", fontsize=13.5, fontweight="bold", color=INK)
for sp in ("top", "right"): a1.spines[sp].set_visible(False)
months = [k for k in range(1, 13) if k in mg.groups]
xs = np.arange(len(months)); wdt = 0.38
sh = [mg.get_group(k).short.mean() * 100 for k in months]
ov = [(mg.get_group(k).outcome == "overshoot").mean() * 100 for k in months]
ns = [len(mg.get_group(k)) for k in months]
a2.bar(xs - wdt / 2, sh, wdt, color=COL["sold out"], label="short (sold out or thin)")
a2.bar(xs + wdt / 2, ov, wdt, color=COL["overshoot"], label=f"overshoot ({OVERSHOOT_DOZENS:g}+ dz left)")
for x, n in zip(xs, ns):
    a2.text(x, -9, f"{n}", ha="center", fontsize=9, color=MUTED)
a2.text(-0.9, -9, "days:", ha="right", fontsize=9, color=MUTED)
a2.set_xticks(xs); a2.set_xticklabels([MN[k - 1] for k in months], fontsize=11)
a2.set_ylim(0, max(max(sh), max(ov), 10) * 1.18); a2.set_ylabel("% of days", fontsize=11)
a2.grid(axis="y", color=GRIDC, lw=1); a2.set_axisbelow(True)
for sp in ("top", "right"): a2.spines[sp].set_visible(False)
a2.set_title("Short vs. overshoot, by month (all years combined)", loc="left", fontsize=13.5, fontweight="bold", color=INK)
a2.legend(frameon=False, fontsize=11, loc="upper right")
from matplotlib.patches import Patch
fig.legend(handles=[Patch(facecolor=COL[k], label=k) for k in COL], loc="lower center", ncol=4, frameon=False, fontsize=11)
fig.suptitle(f"Shelf analysis: {d.date.min():%b %Y} to {d.date.max():%b %Y}", x=0.01, ha="left", fontsize=16, fontweight="bold", color=INK)
fig.text(0.01, 0.905, f"{len(t)} days, {scope}. Sold out = under 0.5 dz left; thin = under {THIN_DOZENS:g}; "
         f"overshoot = {OVERSHOOT_DOZENS:g}+ dz left.", color=MUTED, fontsize=11.5)
fig.tight_layout(rect=(0, 0.06, 1, 0.89))
fig.savefig("shelf_analysis.png", dpi=150, facecolor="white")
print("Saved shelf_analysis.png")


# ---- pictures 2 and 3: each month compared across years ----
# shelf_months.png      = all 12 months, one small panel each (bars = years)
# shelf_month_focus.png = the FOCUS_MONTHS, large, with the numbers
rows_out = []
for mo in range(1, 13):
    for yr in sorted(t.year.unique()):
        s_ = t[(t.month == mo) & (t.year == yr)]
        if len(s_):
            rows_out.append({"month": MN[mo - 1], "year": yr, "days": len(s_),
                             "pct_sold_out": round(100 * (s_.outcome == "sold out").mean()),
                             "pct_thin": round(100 * (s_.outcome == "thin").mean()),
                             "pct_short": round(100 * s_.short.mean()),
                             "pct_comfortable": round(100 * (s_.outcome == "comfortable").mean()),
                             "pct_overshoot": round(100 * (s_.outcome == "overshoot").mean()),
                             "avg_left_dz": round(s_["left"].mean(), 1)})
pd.DataFrame(rows_out).to_csv("shelf_month_by_year.csv", index=False)
print("Wrote shelf_month_by_year.csv (every month, year by year)")

def month_panel(ax, mo, big=False):
    yrs = [y for y in sorted(t.year.unique()) if ((t.month == mo) & (t.year == y)).any()]
    fs = 11 if big else 8
    for i, y in enumerate(yrs):
        s_ = t[(t.month == mo) & (t.year == y)]
        bottom = 0
        few = len(s_) < MIN_DAYS
        for k in ["sold out", "thin", "comfortable", "overshoot"]:
            v = 100 * (s_.outcome == k).mean()
            ax.bar(i, v, bottom=bottom, color=COL[k], edgecolor="white", linewidth=1.6, width=0.68, alpha=0.45 if few else 1)
            if v >= (9 if big else 14):
                ax.text(i, bottom + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=fs,
                        color="white" if k in ("sold out", "overshoot") else INK, fontweight="bold")
            bottom += v
    ax.set_xticks(range(len(yrs)))
    ax.set_xticklabels([f"{y}\n{len(t[(t.month == mo) & (t.year == y)])} days{'*' if len(t[(t.month == mo) & (t.year == y)]) < MIN_DAYS else ''}\n{t[(t.month == mo) & (t.year == y)]['left'].mean():.1f} dz left"
                        for y in yrs], fontsize=10.5 if big else 7.5)
    ax.set_ylim(0, 100); ax.set_xlim(-0.6, max(len(yrs), 3) - 0.4)
    ax.set_yticks([0, 25, 50, 75, 100]); ax.set_yticklabels([f"{v}%" for v in (0, 25, 50, 75, 100)], fontsize=10 if big else 8)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color=GRIDC, lw=0.8); ax.set_axisbelow(True)
    return yrs

LEG = [Patch(facecolor=COL[k], label=k) for k in COL]
fig3, axs = plt.subplots(3, 4, figsize=(16, 11.5))
fig3.patch.set_facecolor("white")
for mo, ax in zip(range(1, 13), axs.ravel()):
    if (t.month == mo).any():
        month_panel(ax, mo)
        ax.set_title(MN[mo - 1], loc="left", fontsize=12.5, fontweight="bold", color=INK)
    else:
        ax.axis("off")
fig3.legend(handles=LEG, loc="lower center", ncol=4, frameon=False, fontsize=11)
fig3.suptitle("Each month, year by year: how the shelf ended", x=0.01, ha="left", fontsize=16, fontweight="bold", color=INK)
fig3.text(0.01, 0.945, f"{scope}. Under each bar: days counted and average dozens left. * = fewer than {MIN_DAYS} days (faded, don't trust). "
          f"Red + amber = ran short.", color=MUTED, fontsize=11)
fig3.tight_layout(rect=(0, 0.04, 1, 0.935), h_pad=2.2)
fig3.savefig("shelf_months.png", dpi=150, facecolor="white")
print("Saved shelf_months.png")

fm = [m_ for m_ in FOCUS_MONTHS if (t.month == m_).any()]
if fm:
    fig4, axs4 = plt.subplots(1, len(fm), figsize=(7.4 * len(fm), 7.4), squeeze=False)
    fig4.patch.set_facecolor("white")
    for mo, ax in zip(fm, axs4[0]):
        yrs = month_panel(ax, mo, big=True)
        short_by_year = "  ->  ".join(f"{pc(t[(t.month == mo) & (t.year == y)].short.mean())}" for y in yrs)
        ax.set_title(f"{pd.Timestamp(2000, mo, 1):%B}", loc="left", fontsize=15, fontweight="bold", color=INK, pad=30)
        ax.text(0, 1.02, f"ran short (sold out + thin), {yrs[0]} to {yrs[-1]}:  {short_by_year}", transform=ax.transAxes, fontsize=10.5, color=MUTED)
    fig4.legend(handles=LEG, loc="lower center", ncol=4, frameon=False, fontsize=11.5)
    fig4.suptitle("Month by month, year over year", x=0.01, ha="left", fontsize=17, fontweight="bold", color=INK)
    fig4.tight_layout(rect=(0, 0.05, 1, 0.94))
    fig4.savefig("shelf_month_focus.png", dpi=150, facecolor="white")
    print("Saved shelf_month_focus.png")


# ---- weekday x month grid for ONE stretch of time (GRID_FROM to GRID_TO) ----
g = t[(t.date >= GRID_FROM) & (t.date <= GRID_TO)]
if g.empty:
    print(f"\nNo days between {GRID_FROM} and {GRID_TO} for the weekday-by-month grid.")
else:
    g = g.assign(over=g["left"] >= GRID_OVER_DOZENS)
    wdg = [w for w in ["Wednesday", "Thursday", "Friday", "Saturday", "Sunday"] if w in set(g.weekday)]
    mog = [mo for mo in range(1, 13) if mo in set(g.month)]
    print(f"\nWEEKDAY x MONTH, {GRID_FROM} to {GRID_TO}  ({len(g)} days, {scope})")
    print(f"each cell: % short (sold out + thin) | % overshot ({GRID_OVER_DOZENS:g}+ dz left) | days.  * = fewer than "
          f"{MIN_DAYS} days.")
    print(f"{'':6s}" + "".join(f"{w[:3]:>22s}" for w in wdg))
    cells = []
    for mo in mog:
        line = f"{MN[mo-1]:6s}"
        for w in wdg:
            c = g[(g.month == mo) & (g.weekday == w)]
            if len(c):
                line += f"{pc(c.short.mean()) + ' | ' + pc(c.over.mean()) + ' over | ' + str(len(c)) + ('*' if len(c) < MIN_DAYS else ''):>22s}"
                cells.append({"month": MN[mo - 1], "weekday": w, "days": len(c),
                              "pct_sold_out": round(100 * (c.outcome == "sold out").mean()),
                              "pct_thin": round(100 * (c.outcome == "thin").mean()),
                              "pct_short": round(100 * c.short.mean()),
                              "pct_comfortable": round(100 * (c.outcome == "comfortable").mean()),
                              "pct_overshoot": round(100 * (c.outcome == "overshoot").mean()),
                              "pct_overshot": round(100 * c.over.mean()),
                              "avg_left_dz": round(c["left"].mean(), 1),
                              "days_listed": "; ".join(f"{r.date:%m/%d} {r['left']:.1f}dz" for _, r in c.iterrows())})
            else:
                line += f"{'-':>22s}"
        print(line)
    pd.DataFrame(cells).to_csv("shelf_weekday_by_month.csv", index=False)
    print("Wrote shelf_weekday_by_month.csv (one row per weekday and month, with every day listed)")
    for wk, mo in SHOW_CELLS:
        c = g[(g.month == mo) & (g.weekday == wk)]
        print(f"\nALL {wk.upper()}S IN {MN[mo-1].upper()} ({GRID_FROM[:4]}..{GRID_TO[:4]}):")
        if c.empty: print("  (none)"); continue
        for _, r in c.iterrows():
            print(f"  {r.date:%a %Y-%m-%d}   had {r.stock:5.1f}   sold {r.sold:5.1f}   left {r['left']:5.1f}   {r.outcome}")

    # picture: shelf_weekday_month.png  (left: how often short; right: average dozens left)
    fig5, (b1, b2) = plt.subplots(1, 2, figsize=(15, 7.6))
    fig5.patch.set_facecolor("white")
    from matplotlib.colors import LinearSegmentedColormap
    cm_short = LinearSegmentedColormap.from_list("s", ["#f6f1ee", "#e4a89c", "#b02f23"])
    cm_left = LinearSegmentedColormap.from_list("l", ["#eef3fa", "#8db6ea", "#1b5cb3"])
    for ax_, kind in ((b1, "short"), (b2, "left")):
        for i, mo in enumerate(mog):
            for j, w in enumerate(wdg):
                c = g[(g.month == mo) & (g.weekday == w)]
                if not len(c):
                    ax_.add_patch(plt.Rectangle((j, i), 1, 1, facecolor="#fafafa", edgecolor="white", linewidth=2)); continue
                v = c.short.mean() if kind == "short" else c.over.mean()
                col = (cm_short if kind == "short" else cm_left)(v)
                ax_.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=col, edgecolor="white", linewidth=2, alpha=0.55 if len(c) < MIN_DAYS else 1))
                txt = pc(c.short.mean()) if kind == "short" else pc(c.over.mean())
                dark = v > 0.55 and len(c) >= MIN_DAYS      # faded cells keep dark text so it stays readable
                ax_.text(j + 0.5, i + 0.42, txt, ha="center", va="center", fontsize=12.5, fontweight="bold", color="white" if dark else INK)
                ax_.text(j + 0.5, i + 0.78, f"{len(c)} day{'s' if len(c) != 1 else ''}" + ("*" if len(c) < MIN_DAYS else ""), ha="center", va="center", fontsize=8.5,
                         color="white" if dark else MUTED)
        ax_.set_xlim(0, len(wdg)); ax_.set_ylim(len(mog), 0)
        ax_.set_xticks(np.arange(len(wdg)) + 0.5); ax_.set_xticklabels(wdg, fontsize=11.5)
        ax_.xaxis.tick_top()
        ax_.set_yticks(np.arange(len(mog)) + 0.5); ax_.set_yticklabels([MN[mo - 1] for mo in mog], fontsize=11.5)
        for sp in ax_.spines.values(): sp.set_visible(False)
        ax_.tick_params(length=0)
    b1.set_title("How often the shelf ran short (sold out or thin)", loc="left", fontsize=13.5, fontweight="bold", color=INK, pad=34)
    b2.set_title(f"How often the shelf overshot ({GRID_OVER_DOZENS:g}+ dozens left)", loc="left", fontsize=13.5, fontweight="bold", color=INK, pad=34)
    fig5.suptitle(f"Each weekday, each month: {GRID_FROM[:7]} to {GRID_TO[:7]}", x=0.01, ha="left", fontsize=16, fontweight="bold", color=INK)
    fig5.text(0.01, 0.925, f"{len(g)} days, {scope}. Number under each value = days in that cell. * and faded = fewer than {MIN_DAYS} days, so a rough guide only.",
              color=MUTED, fontsize=11)
    fig5.tight_layout(rect=(0, 0, 1, 0.91))
    fig5.savefig("shelf_weekday_month.png", dpi=150, facecolor="white")
    print("Saved shelf_weekday_month.png")