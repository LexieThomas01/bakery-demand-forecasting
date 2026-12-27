"""
Sunshine impact: do sunny days (and sunny + warm days) change WALK-IN sales?
This is an ANALYSIS tool, not a forecast. It does not touch store_order_model.py.

Usage (Windows):  py sunshine_impact.py "Updated Bakery Data Log.xlsx" daily_table_model.csv sunshine_san_mateo.csv

How it works
  1. Walk-in sold = stock - leftovers (stock = store order + extras + rebaked), from your handwritten counts.
  2. Only DRY days are used (rain and sun are separate questions). Sunshine = hours of direct sun divided by
     hours of daylight, from sunshine_san_mateo.csv (make it first with add_sunshine.py).
     Each day gets a "normal dry day" yardstick: the average walk-in sold on DRY, regular days with the same
     weekday within +/- WINDOW_DAYS (the day itself is left out). That removes weekday, season and the sales level changing over the years.
  3. ratio = that day's sold / its yardstick.   1.00 = a normal dry day.   1.08 = 8% above.
  4. Days are grouped by how sunny they were and compared, with a 95% range from resampling the days.
     A correlation number (Spearman r) with a "could this be chance?" check is printed too.

Honest limits (printed again at the bottom of the run)
  * Days that sold out are capped at the stock, so dry-day demand is slightly UNDER-counted. That makes
    the rain effect look a little SMALLER than it really is. Read the result as "at least this much".
  * Sunshine comes from a weather model, not a sensor on your roof. Fog on the coast side can be missed.
  * Temperature is the day's high. Warm days are mostly summer and early fall, so the yardstick only looks at
    nearby weeks (same weekday) to compare a warm day with ordinary days from the same time of year.
  * Weekday-by-weekday and heavy-rain groups have few days. A wide range = not enough days to be sure.
"""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------- EDIT ME ----------------
FROM_DATE, TO_DATE = "2023-01-01", "2026-12-31"   # which days to look at
IGNORE_LEAD_UPS = True     # True = only holiday DAYS (and bakery birthday, early December) are skipped; lead-up days count as normal
DRY_BELOW = 0.05           # inches. under this = a dry day (the only days used)
SUN_EDGES = [0, 0.25, 0.60, 0.85, 1.01]   # share of daylight with direct sun: grey / mixed / mostly sunny / very sunny
QUARTILES = True           # True = four equal-sized groups (least sunny 25% of days ... sunniest 25%), so no group is tiny.
                           # False = fixed cut-offs from SUN_EDGES above. The weather model calls most dry days very sunny,
                           # so fixed cut-offs can leave the grey groups with only a handful of days.
SUNNY_AT = 0.85            # "sunny" for the sunny-AND-warm test
WARM_AT = 70               # "warm" (F) for the sunny-AND-warm test
PERMUTATIONS = 5000        # shuffles for the "could this be chance?" check
WINDOW_DAYS = 35           # yardstick looks at same-weekday dry days within this many days either side
MIN_YARDSTICK_DAYS = 3     # need at least this many dry days for a yardstick, or the day is skipped
BOOT = 2000                # resamples for the 95% range
FILL_MISSING_EXTRAS = True # same fix as the other scripts: forgotten extras filled with the usual bake for that weekday
# -----------------------------------------

xlsx, calcsv = sys.argv[1], sys.argv[2]
sunfile = sys.argv[3] if len(sys.argv) > 3 else "sunshine_san_mateo.csv"
e = pd.read_excel(xlsx, sheet_name="Computer Entry")
e["date"] = pd.to_datetime(e["date"])
need = ["extras_mini", "extras_regular", "leftover_mini", "leftover_regular"]
for c in need + ["house_regular_dozens", "house_mini_dozens"]:
    e[c] = pd.to_numeric(e[c], errors="coerce")
for c in ("rebaked_minis", "rebaked_regulars"):
    e[c] = pd.to_numeric(e[c], errors="coerce").fillna(0) if c in e else 0

if FILL_MISSING_EXTRAS:
    _ex = ["extras_mini", "extras_regular"]
    _lf = ["leftover_mini", "leftover_regular"]
    _ok = e[need].notna().all(axis=1) & (e.extras_mini >= 30) & (e.extras_regular >= 30)
    _good = e[_ok].copy()
    _good["_wd"], _good["_yr"] = _good.date.dt.dayofweek, _good.date.dt.year
    _gap = e.index[e[_lf].notna().all(axis=1) & e[_ex].isna().any(axis=1) & e.house_regular_dozens.notna()]
    for _i in _gap:
        _wd, _yr = e.at[_i, "date"].dayofweek, e.at[_i, "date"].year
        for _c in _ex:
            if pd.isna(e.at[_i, _c]):
                _same_year = _good[(_good._wd == _wd) & (_good._yr == _yr)][_c]
                _any_year = _good[_good._wd == _wd][_c]
                _pool = _same_year if len(_same_year) >= 8 else _any_year
                if len(_pool) >= 8:
                    e.at[_i, _c] = float(_pool.median())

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
e = e[e.sold > 0]
e["so_flag"] = e.get("sold_out_early", pd.Series(index=e.index, dtype=object)).astype(str).str.upper().eq("Y")

m = pd.read_csv(calcsv, parse_dates=["date"])
if "precip_in" not in m.columns:
    sys.exit("daily_table_model.csv has no precip_in column. Run add_weather.py first.")
d = e[["date", "stock", "left", "sold", "so_flag"]].merge(m[m.train_ok == 1], on="date").sort_values("date")
d = d[(d.date >= FROM_DATE) & (d.date <= TO_DATE)].reset_index(drop=True)
d = d[d.precip_in.notna()].reset_index(drop=True)
if d.empty:
    sys.exit("No days with both counts and weather in that date range.")

hol = [h for h in m.columns if (h.endswith("_day") or h.endswith("_lead"))]
special = hol + ["bakery_birthday", "early_december"]
skip_cols = [h for h in special if not (IGNORE_LEAD_UPS and h.endswith("_lead"))]
d["regular"] = (d[skip_cols].sum(axis=1) == 0)
d["wd"] = d.date.dt.dayofweek
d["dry"] = d.precip_in < DRY_BELOW
d["thin"] = (d["left"] < 2.0) | d.so_flag      # shelf ran thin or sold out = sales were capped

sun = pd.read_csv(sunfile, parse_dates=["date"])
d = d.merge(sun[["date", "sunshine_frac", "sunshine_hours"]], on="date", how="left")
d = d[d.sunshine_frac.notna()].reset_index(drop=True)
if d.empty:
    sys.exit("No days matched the sunshine file. Run add_sunshine.py first (same folder).")

# ---- the yardstick: average sold on dry, regular days, same weekday, nearby weeks ----
pool = d[d.dry & d.regular]
yard = np.full(len(d), np.nan)
for i, r in d.iterrows():
    p = pool[(pool.wd == r.wd) & ((pool.date - r.date).abs().dt.days <= WINDOW_DAYS) & (pool.date != r.date)]
    if len(p) >= MIN_YARDSTICK_DAYS:
        yard[i] = p.sold.mean()
d["yard"] = yard
d["ratio"] = d.sold / d.yard
t = d[d.dry & d.regular & d.ratio.notna()].copy()
t["ratio"] = t.ratio / t.ratio.mean()      # the average dry day is exactly 1.00
print(f"\nDays used: {len(t)} dry, regular days with counts + weather + sunshine "
      f"({t.date.min():%Y-%m-%d} to {t.date.max():%Y-%m-%d}).  Rainy days and holiday days are left out.")

if QUARTILES:
    qs = np.quantile(t.sunshine_frac, [0, .25, .5, .75, 1.0])
    edges = list(qs[:-1]) + [1.0001]
    edges[0] = -0.0001
    names = ["Least sunny 25%", "Below middle", "Above middle", "Sunniest 25%"]
else:
    edges = SUN_EDGES
    names = ["Grey", "Mixed", "Mostly sunny", "Very sunny"][:len(edges) - 1]
labs = [f"{max(lo,0)*100:.0f}-{min(hi,1)*100:.0f}% sun" for lo, hi in zip(edges[:-1], edges[1:])]
t["group"] = pd.cut(t.sunshine_frac, bins=edges, labels=labs, right=False)

rng = np.random.default_rng(1)
def boot_mean(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (np.nan, np.nan)
    bs = rng.choice(x, size=(BOOT, len(x)), replace=True).mean(axis=1)
    return np.percentile(bs, [2.5, 97.5])

rows = []
for g, nm in zip(labs, names):
    x = t[t.group == g]
    if x.empty:
        continue
    lo, hi = boot_mean(x.ratio)
    rows.append(dict(group=f"{nm}\n({g})", days=len(x), avg_sold_dz=x.sold.mean(), typical_dry_dz=x.yard.mean(),
                     pct_vs_avg_dry=(x.ratio.mean() - 1) * 100, low=(lo - 1) * 100, high=(hi - 1) * 100,
                     pct_thin_or_soldout=x.thin.mean() * 100, avg_left_dz=x["left"].mean()))
res = pd.DataFrame(rows)
pd.set_option("display.width", 200)
show = res.copy(); show["group"] = show.group.str.replace("\n", " ")
print("\nWALK-IN SALES BY SUNSHINE, DRY DAYS ONLY (vs the average dry day, same weekday, nearby weeks)")
print("(pct_vs_avg_dry: 0 = same as the average dry day, +8 = 8% higher.  low/high = 95% range)\n")
print(show.round(1).to_string(index=False))

# ---- is there a correlation at all? ----
x = t.sunshine_frac.values; yv = t.ratio.values
r = pd.Series(x).corr(pd.Series(yv), method="spearman")
perm = np.array([pd.Series(rng.permutation(x)).corr(pd.Series(yv), method="spearman") for _ in range(PERMUTATIONS)])
pval = (np.abs(perm) >= abs(r)).mean()
print(f"\nCORRELATION (sunshine share vs sales, dry days): Spearman r = {r:+.3f}, "
      f"chance of seeing this by luck alone = {pval*100:.0f}%")
print("  (r runs -1 to +1. Around 0.1 is very weak, 0.3 is moderate. Under ~5% 'chance' means unlikely to be luck.)")
if pval < 0.05:
    print("  -> this looks like a real, if small, link." if abs(r) < 0.2 else "  -> this looks like a real link.")
else:
    print("  -> can't tell this apart from noise.")

# ---- the nice-day test ----
t["nice"] = (t.sunshine_frac >= SUNNY_AT) & (t.temp_max_f >= WARM_AT)
nice, rest = t[t.nice], t[~t.nice]
if len(nice) > 1:
    lo, hi = boot_mean(nice.ratio)
    print(f"\nSUNNY ({SUNNY_AT*100:.0f}%+ of daylight) AND {WARM_AT}F+  ({len(nice)} days): "
          f"{(nice.ratio.mean()-1)*100:+.1f}% vs the average dry day  (95% range {(lo-1)*100:+.1f}% to {(hi-1)*100:+.1f}%)")
    print(f"ALL OTHER DRY DAYS ({len(rest)} days): {(rest.ratio.mean()-1)*100:+.1f}%")
    typ = nice.yard.mean()
    print(f"  In dozens: about {typ*(nice.ratio.mean()-1):+.1f} dz on a typical {typ:.0f} dz day.")
    if lo > 1:
        print("  -> the whole range is above an average dry day: nice days really do sell more.")
    elif hi < 1:
        print("  -> the whole range is below an average dry day.")
    else:
        print("  -> the range includes 0%, so the days alone can't rule out 'no effect'.")

print("\nBY YEAR (very sunny vs the average dry day)")
for yv_, xx in t.groupby(t.date.dt.year):
    w = xx[xx.sunshine_frac >= SUNNY_AT]
    if len(w) >= 2:
        print(f"  {yv_}: {len(w)} very sunny days, {(w.ratio.mean()-1)*100:+.1f}%")

print("\nBY SEASON (very sunny vs the average dry day)")
seasons = {"Dec-Feb": [12, 1, 2], "Mar-May": [3, 4, 5], "Jun-Aug": [6, 7, 8], "Sep-Nov": [9, 10, 11]}
for nm, ms in seasons.items():
    w = t[(t.sunshine_frac >= SUNNY_AT) & t.date.dt.month.isin(ms)]
    if len(w) >= 2:
        print(f"  {nm}: {len(w)} very sunny days, {(w.ratio.mean()-1)*100:+.1f}%")

print("\nHOW THIS MIGHT BE WRONG")
print("  * We've now looked at rain, temperature and sunshine. Test enough things and one will look like a")
print("    link by luck. A single result near the 5% line is a hint, not proof. Results that line up")
print("    (similar across years and seasons) count for more.")
print("  * Sunshine is a model estimate for the area, not what happened at the shop.")
print("  * Days that sold out are capped at the stock, so a really busy sunny day can look smaller than it was.")
print("  * Groups with few days (see 'days') have wide ranges. Don't lean on them.")

res.to_csv("sunshine_impact.csv", index=False)
t[["date", "sold", "yard", "ratio", "sunshine_frac", "temp_max_f", "thin"]].to_csv("sunshine_impact_days.csv", index=False)

# ---------------- picture ----------------
fig, a = plt.subplots(figsize=(8.4, 5.8))
cols = ["#9aa5b1", "#c9b27a", "#e8b13a", "#e07b1a"]
y = res.pct_vs_avg_dry.values
errs = np.vstack([y - res.low.values, res.high.values - y])
xs = np.arange(len(res))
a.bar(xs, y, color=cols[:len(res)], width=0.55)
a.errorbar(xs, y, yerr=np.nan_to_num(errs), fmt="none", ecolor="#333333", capsize=5, lw=1.3)
a.axhline(0, color="#333333", lw=1)
a.set_xticks(xs)
a.set_xticklabels([f"{g}\n{n} days" for g, n in zip(res.group, res.days)], fontsize=9.5)
for xi, yi, lo_, hi_ in zip(xs, y, res.low.values, res.high.values):
    if yi >= 0:
        a.text(xi, np.nan_to_num(hi_) + 1.0, f"{yi:+.1f}%", ha="center", va="bottom", fontsize=12, fontweight="bold")
    else:
        a.text(xi, np.nan_to_num(lo_) - 1.2, f"{yi:+.1f}%", ha="center", va="top", fontsize=12, fontweight="bold")
a.set_ylabel("Walk-in dozens sold vs the average dry day (%)")
a.set_title("Do sunny days sell more?  Dry, regular days only (holiday days left out)\n"
            f"bars = average, whiskers = 95% range   |   correlation r = {r:+.2f}", fontsize=11)
a.set_ylim(min(-5, np.nanmin(res.low.values) - 6), max(5, np.nanmax(res.high.values) + 7))
for sp in ("top", "right"):
    a.spines[sp].set_visible(False)
fig.tight_layout()
fig.savefig("sunshine_impact.png", dpi=150)
print("\nSaved: sunshine_impact.png, sunshine_impact.csv, sunshine_impact_days.csv")