"""
Rain impact: how much does rain change WALK-IN sales?
This is an ANALYSIS tool, not a forecast. It does not touch store_order_model.py.

Usage (Windows):  py rain_impact.py "Updated Bakery Data Log.xlsx" daily_table_model.csv

How it works
  1. Walk-in sold = stock - leftovers (stock = store order + extras + rebaked), from your handwritten counts.
  2. Each day gets a "normal dry day" yardstick: the average walk-in sold on DRY, regular days with the same
     weekday within +/- WINDOW_DAYS (the day itself is left out). That removes weekday, season and the sales level changing over the years.
  3. ratio = that day's sold / its yardstick.   1.00 = a normal dry day.   0.92 = 8% below.
  4. Days are grouped by rain (inches that day) and compared, with a 95% range from resampling the days.

Honest limits (printed again at the bottom of the run)
  * Days that sold out are capped at the stock, so dry-day demand is slightly UNDER-counted. That makes
    the rain effect look a little SMALLER than it really is. Read the result as "at least this much".
  * The weather is the whole day's total. Rain that fell at 3 a.m. counts the same as rain at noon.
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
DRY_BELOW = 0.05           # inches. under this = a dry day (also builds the yardstick)
LIGHT_BELOW = 0.25         # DRY_BELOW up to this = light rain; this or more = steady/heavy rain
WINDOW_DAYS = 35           # yardstick looks at same-weekday dry days within this many days either side
MIN_YARDSTICK_DAYS = 3     # need at least this many dry days for a yardstick, or the day is skipped
BOOT = 2000                # resamples for the 95% range
FILL_MISSING_EXTRAS = True # same fix as the other scripts: forgotten extras filled with the usual bake for that weekday
# -----------------------------------------

xlsx, calcsv = sys.argv[1], sys.argv[2]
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

# ---- the yardstick: average sold on dry, regular days, same weekday, nearby weeks ----
pool = d[d.dry & d.regular]
yard = np.full(len(d), np.nan)
for i, r in d.iterrows():
    p = pool[(pool.wd == r.wd) & ((pool.date - r.date).abs().dt.days <= WINDOW_DAYS) & (pool.date != r.date)]
    if len(p) >= MIN_YARDSTICK_DAYS:
        yard[i] = p.sold.mean()
d["yard"] = yard
d["ratio"] = d.sold / d.yard
t = d[d.regular & d.ratio.notna()].copy()
# make the average dry day exactly 1.00, so every % below is "vs the average dry day"
t["ratio"] = t.ratio / t[t.dry].ratio.mean()
print(f"\nDays used: {len(t)} regular days with counts + weather "
      f"({t.date.min():%Y-%m-%d} to {t.date.max():%Y-%m-%d}).  Holiday days are left out.")

def bucket(p):
    if p < DRY_BELOW:
        return "Dry"
    if p < LIGHT_BELOW:
        return f"Light rain ({DRY_BELOW:g}-{LIGHT_BELOW:g} in)"
    return f"Steady/heavy ({LIGHT_BELOW:g}+ in)"
t["group"] = t.precip_in.apply(bucket)
order = ["Dry", f"Light rain ({DRY_BELOW:g}-{LIGHT_BELOW:g} in)", f"Steady/heavy ({LIGHT_BELOW:g}+ in)"]

rng = np.random.default_rng(1)
def boot_mean(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (np.nan, np.nan)
    bs = rng.choice(x, size=(BOOT, len(x)), replace=True).mean(axis=1)
    return np.percentile(bs, [2.5, 97.5])

rows = []
for g in order:
    x = t[t.group == g]
    if x.empty:
        continue
    lo, hi = boot_mean(x.ratio)
    rows.append(dict(group=g, days=len(x), avg_sold_dz=x.sold.mean(), typical_dry_dz=x.yard.mean(),
                     pct_vs_dry=(x.ratio.mean() - 1) * 100, low=(lo - 1) * 100, high=(hi - 1) * 100,
                     median_pct=(x.ratio.median() - 1) * 100,
                     pct_thin_or_soldout=x.thin.mean() * 100, avg_left_dz=x["left"].mean()))
res = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print("\nWALK-IN SALES ON RAINY DAYS vs A NORMAL DRY DAY (same weekday, nearby weeks)")
print("(pct_vs_dry: 0 = same as the average dry day, -8 = 8% lower.  low/high = 95% range; Dry is 0 by design)\n")
print(res.round(1).to_string(index=False))

# any rain at all vs dry
wet = t[~t.dry]
if len(wet) > 1:
    lo, hi = boot_mean(wet.ratio)
    print(f"\nANY RAIN (>= {DRY_BELOW:g} in), {len(wet)} days: {(wet.ratio.mean()-1)*100:+.1f}%  "
          f"(95% range {(lo-1)*100:+.1f}% to {(hi-1)*100:+.1f}%)")
    if hi < 1:
        print("  -> the whole range is below dry-day sales: rain really does cut walk-in sales.")
    elif lo > 1:
        print("  -> the whole range is above dry-day sales (surprising; check the data).")
    else:
        print("  -> the range includes 0%, so the days alone can't rule out 'no effect'.")

# finer bins by inches
bins = [-0.001, DRY_BELOW, 0.1, 0.25, 0.5, 99]
labs = [f"<{DRY_BELOW:g}", f"{DRY_BELOW:g}-0.1", "0.1-0.25", "0.25-0.5", "0.5+"]
t["bin"] = pd.cut(t.precip_in, bins=bins, labels=labs)
fine = t.groupby("bin", observed=True).agg(days=("ratio", "size"), pct_vs_dry=("ratio", lambda s: (s.mean() - 1) * 100))
print("\nBY HOW MUCH RAIN FELL (inches that day)")
print(fine.round(1).to_string())

# weekdays vs weekends
t["kind"] = np.where(t.wd >= 5, "Sat/Sun", "Mon-Fri")
print("\nWEEKDAY vs WEEKEND (any rain vs dry)")
for k, x in t.groupby("kind"):
    w = x[~x.dry]
    if len(w) >= 2:
        lo, hi = boot_mean(w.ratio)
        print(f"  {k}: {len(w)} rainy days, {(w.ratio.mean()-1)*100:+.1f}%  (95% range {(lo-1)*100:+.1f}% to {(hi-1)*100:+.1f}%)")

# by year, to see if it is steady
print("\nBY YEAR (any rain vs dry)")
for y, x in t.groupby(t.date.dt.year):
    w = x[~x.dry]
    if len(w) >= 2:
        print(f"  {y}: {len(w)} rainy days, {(w.ratio.mean()-1)*100:+.1f}%")

# how many dozens is that
if len(wet):
    typ = wet.yard.mean()
    print(f"\nIN DOZENS: on a rainy day the typical dry-day yardstick is about {typ:.0f} dz, "
          f"so {(wet.ratio.mean()-1)*100:+.1f}% is about {typ*(wet.ratio.mean()-1):+.1f} dz.")

print("\nHOW THIS MIGHT BE WRONG")
n_thin_dry = int(t[t.dry].thin.sum())
print(f"  * {n_thin_dry} dry days ran thin or sold out, so their sales were capped by the stock; the real dry-day level")
print(  "    is a bit higher and the real rain drop a bit bigger than shown. Treat the result as 'at least this much'.")
print(  "  * Rain is the whole day's total; timing within the day isn't known.")
print(  "  * Groups with few days (see 'days') have wide ranges. Don't lean on them.")

res.to_csv("rain_impact.csv", index=False)
d[["date", "sold", "yard", "ratio", "precip_in", "regular", "thin"]].to_csv("rain_impact_days.csv", index=False)

# ---------------- picture ----------------
fig, a = plt.subplots(figsize=(8, 5.6))
cols = ["#9aa5b1", "#4c8fbd", "#1f4e79"]
y = res.pct_vs_dry.values
errs = np.vstack([y - res.low.values, res.high.values - y])
xs = np.arange(len(res))
a.bar(xs, y, color=cols[:len(res)], width=0.55)
a.errorbar(xs, y, yerr=np.nan_to_num(errs), fmt="none", ecolor="#333333", capsize=5, lw=1.3)
a.axhline(0, color="#333333", lw=1)
a.set_xticks(xs)
a.set_xticklabels([f"{g}\n{n} days".replace(" (", "\n(") for g, n in zip(res.group, res.days)], fontsize=10)
for xi, yi, lo_, hi_ in zip(xs, y, res.low.values, res.high.values):
    if abs(yi) < 0.05:
        a.text(xi, hi_ + 1.0, "normal dry day", ha="center", va="bottom", fontsize=10, color="#444444")
    else:
        a.text(xi, np.nan_to_num(lo_) - 1.2, f"{yi:+.1f}%", ha="center", va="top", fontsize=12, fontweight="bold")
a.set_ylabel("Walk-in dozens sold vs a normal dry day (%)")
a.set_title("Does rain cut walk-in sales?\nRegular days only (holiday days left out)  |  bars = average, whiskers = 95% range", fontsize=11)
a.set_ylim(min(-5, np.nanmin(res.low.values) - 9), max(8, np.nanmax(res.high.values) + 6))
for sp in ("top", "right"):
    a.spines[sp].set_visible(False)
fig.tight_layout()
fig.savefig("rain_impact.png", dpi=150)
print("\nSaved: rain_impact.png, rain_impact.csv, rain_impact_days.csv")