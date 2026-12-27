"""
Store-order model v2: learns from EVERY day, including sold-out / thin days.
Predicts same-day walk-in demand (dozens) the DAY BEFORE, adds a cushion, and scores how often
the recommendation would have been enough.  Three methods are compared on the same days:
  A) weekday rule   B) model on demand   C) model on share-of-recent-demand

Usage (Windows):  py store_order_model.py "Updated Bakery Data Log.xlsx" daily_table_model.csv

Never uses the store order as an input (that is what it recommends).
'Demand' on a thin day is an ESTIMATE (see estimate_demand) - assumptions are in EDIT ME.
Do NOT tune on FINAL_TEST_FROM onward.
"""
import sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB

# ---------------- EDIT ME ----------------
CUSHION = 3.0                    # dozens you want left over at close
AIMS = [0.7, 0.8, 0.9]           # how safe to aim (0.9 = enough on ~9 days in 10)
DETAIL_AIM = 0.8                 # the aim used in the day-by-day file (day_by_day.csv) and the monthly bars in the picture
GRID_AIMS = [0.6, 0.7, 0.8, 0.9, 0.95]   # aims drawn on the accuracy picture
TRAIN_THROUGH = "2026-03-31"     # train on days up to here
DEV_FROM, DEV_TO = "2026-04-01", "2026-04-30"   # practice set (already looked at)
FINAL_TEST_FROM = "2026-04-01"   # final test: look ONCE, don't tune on it
OPEN = {2: (10, 17.5), 3: (10, 17.5), 4: (10, 17.5), 5: (10, 17), 6: (10, 14)}  # weekday: (open, close) hours; Mon=0
SHARE_AFTER_3PM = 0.15           # share of a day's walk-in sales after 3 PM (Sunday closes at 2, so it ignores this)
USE_SEASON_WINDOW = True        # True = a graduation/wedding season window replaces the Mother's Day lead-up flag
SEASON_DAYS_BEFORE = 21         # season starts this many days before Mother's Day
SEASON_DAYS_AFTER = 28          # ...and ends this many days after it
RAIN_MIN_INCH = 0.05            # what counts as a rainy day for the rule: 0.05 = any rain, 0.25 = heavier rain only
RAIN_ON_HOLIDAYS = False        # False = rain only trims regular days (holiday and lead-up days are planned purchases)
USE_WEATHER = False             # True = also use rain and temperature (actual weather, so a little optimistic)
RAIN_RULE = "fixed"           # "learned" = the rain effect is measured from the training days (needs USE_WEATHER = True)
                                # "fixed"   = you set the drops below; they trim the weekday rule AND models A, B and C on rainy regular days
RAIN_LIGHT_DROP = 0.05          # fixed rule: light rain (RAIN_MIN_INCH up to RAIN_HEAVY_INCH) trims walk-in demand by this much
RAIN_HEAVY_DROP = 0.08          # fixed rule: heavy rain (RAIN_HEAVY_INCH or more) trims it by this much
RAIN_HEAVY_INCH = 0.25          # where "light" turns into "heavy"
SELLOUT_LEAD_HOURS = 2.0         # sold out at 4 but already thin at 2? set 2.0: a sell-out time is treated as this many hours earlier
MAX_UPLIFT = 1.6                 # never scale a sold-out day's sales up by more than this
THIN_DOZENS = 3.0                # leftover under this = "thin" day
FILL_MISSING_EXTRAS = True       # True = a day with leftovers written but the extras forgotten is kept, using the usual bake for that weekday
SCORE_FILLED_DAYS = False        # False = days with a filled-in bake still TRAIN the model, but are not used to score it (keeps the test honest)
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
    """share of the day's walk-in sales that happen before hour t (a simple assumed curve)."""
    o, c = OPEN.get(wd, (10, 17.5))
    if wd == 6:                                   # Sunday: even through the short day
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
        hrs = max(hrs - SELLOUT_LEAD_HOURS, OPEN.get(wd, (10, 17.5))[0] + 0.5)
    if r.so_flag or r.left < 0.5:                 # sold out
        mult = 1 / share_sold_by(hrs, wd) if hrs else 1.15
        return r.sold * min(mult, MAX_UPLIFT), True
    if r.left < THIN_DOZENS:                      # thin shelf, not sold out: small uplift
        return r.sold + 0.5 * (THIN_DOZENS - r.left), True
    return r.sold, False

est = e.apply(estimate_demand, axis=1, result_type="expand")
e["demand"], e["estimated"] = est[0], est[1]

m = pd.read_csv(calcsv, parse_dates=["date"])
d = e[["date", "demand", "estimated", "sold", "left", "stock", "extras_filled"]].merge(m[m.train_ok == 1], on="date").sort_values("date").reset_index(drop=True)

hol = [h for h in m.columns if (h.endswith("_day") or h.endswith("_lead")) and d[h].sum() > 0]
# graduation / wedding season: runs well past Mother's Day, so it gets its own window instead of a short lead-up
d["grad_season"] = 0
for _md in m.loc[m.mothers_day_day == 1, "date"]:
    d.loc[(d.date >= _md - pd.Timedelta(days=SEASON_DAYS_BEFORE)) & (d.date <= _md + pd.Timedelta(days=SEASON_DAYS_AFTER)), "grad_season"] = 1
if USE_SEASON_WINDOW:
    hol = [h for h in hol if h != "mothers_day_lead"]
    if d.grad_season.sum() > 0:
        hol = hol + ["grad_season"]
special = hol + ["bakery_birthday", "early_december"]
# a "regular" day has no holiday, no lead-up window, no special date: only these set the weekday baselines
d["regular"] = (d[special].sum(axis=1) == 0)
# the trend level may also use season days (a long season would otherwise leave no regular days to average)
d["lvl_ok"] = (d[[h for h in special if h != "grad_season"]].sum(axis=1) == 0)

# trend: average demand over the previous 28 days, REGULAR days only (needs >= 5 days)
lvl = []
for _, r in d.iterrows():
    w = d[(d.date < r.date) & (d.date >= r.date - pd.Timedelta(days=28)) & d.lvl_ok]
    lvl.append(w.demand.mean() if len(w) >= 5 else np.nan)
d["level"] = lvl
X = pd.get_dummies(d.day_of_week, dtype=float)
X["paid"] = d.paid_total_dozens; X["paid_mini"] = d.paid_mini_dozens; X["paid_reg"] = d.paid_regular_dozens
X["month"] = d.date.dt.month
for h in hol + ["bakery_birthday", "early_december"]:
    X[h] = d[h]

Xw = X.copy()
Xw["rain_in"] = d.precip_in
Xw["temp_f"] = d.temp_max_f
XM = Xw if USE_WEATHER else X          # features used for the charts and the main table

# fixed rain rule: one factor per day (1.0 = no change). Rain only trims regular days unless RAIN_ON_HOLIDAYS.
_wet = d.precip_in >= RAIN_MIN_INCH
d["rain_f"] = 1.0
d.loc[_wet & (d.precip_in < RAIN_HEAVY_INCH), "rain_f"] = 1.0 - RAIN_LIGHT_DROP
d.loc[_wet & (d.precip_in >= RAIN_HEAVY_INCH), "rain_f"] = 1.0 - RAIN_HEAVY_DROP
if not RAIN_ON_HOLIDAYS:
    d.loc[~d.regular, "rain_f"] = 1.0
FIXED = (RAIN_RULE == "fixed")
if FIXED and USE_WEATHER:
    print("NOTE: RAIN_RULE is 'fixed' and USE_WEATHER is True, so models B and C ALSO get learned rain/temperature columns. "
          "For a clean test of the fixed rule set USE_WEATHER = False.")

tr = d.date <= TRAIN_THROUGH
ev = (d.date >= DEV_FROM) & (d.date <= DEV_TO)
if not SCORE_FILLED_DAYS:
    ev = ev & ~d.extras_filled
ev = ev & d.level.notna()
trl = tr & d.level.notna()
print(f"train days {tr.sum()} ({int(d.estimated[tr].sum())} estimated) | practice days {ev.sum()} ({int(d.estimated[ev].sum())} estimated)")
if ev.sum() == 0:
    in_range = (d.date >= DEV_FROM) & (d.date <= DEV_TO)
    print("\nNo practice days found. Here is why:")
    print(f"  practice range asked for : {DEV_FROM} to {DEV_TO}")
    print(f"  data in the sheet covers  : {d.date.min():%Y-%m-%d} to {d.date.max():%Y-%m-%d} ({len(d)} usable days)")
    print(f"  usable days in that range : {int(in_range.sum())}")
    if in_range.sum() > 0:
        print(f"  ...but only {int((in_range & d.level.notna()).sum())} have 5+ regular days in the 28 days before them (needed for the trend).")
    elif d.date.max() < pd.Timestamp(DEV_FROM):
        print("  -> your sheet has no days that late yet. Pick a month your sheet already has.")
    else:
        print("  -> no usable days (all four handwritten numbers filled in) fall in that range. Check the dates are quoted and in YYYY-MM-DD form.")
    sys.exit(1)

def report(name, rec):
    need_ = d.demand[ev]
    left = rec - need_
    print(f"{name:34s} no sell-out {100*(left>=0).mean():3.0f}% | 2+ dz left {100*(left>=2).mean():3.0f}% | avg left {left.mean():+5.1f} dz")

print(f"regular days: train {int(d.regular[tr].sum())} of {tr.sum()} | practice {int(d.regular[ev].sum())} of {ev.sum()}")

def holiday_multipliers(q):
    """For each holiday/lead-up flag: how much busier than a regular same-weekday day (median of past ratios)."""
    base = d[tr & d.regular].groupby("day_of_week").demand.mean()
    ratio = d.demand / d.day_of_week.map(base)
    out = {}
    for h in special:
        rows = tr & (d[h] == 1)
        if rows.sum() >= 2:
            out[h] = (float(ratio[rows].median()), int(rows.sum()))
    return out

def rain_multiplier():
    """Walk-in demand on rainy days (RAIN_MIN_INCH+) vs dry days, same weekday, regular days only (median ratio)."""
    base = d[tr & d.regular].groupby("day_of_week").demand.mean()
    ratio = d.demand / d.day_of_week.map(base)
    wet = tr & d.regular & (d.precip_in >= RAIN_MIN_INCH)
    dry = tr & d.regular & (d.precip_in < 0.05)
    if wet.sum() < 5:
        return 1.0
    return float(ratio[wet].median() / ratio[dry].median())

def holiday_rule(q, mult, rainm=1.0, rain_on=True):
    base = d[tr & d.regular].groupby("day_of_week").demand.quantile(q)
    base_all = d[tr].groupby("day_of_week").demand.quantile(q)      # fallback if a weekday has no regular days
    rec, notes = [], []
    for _, r in d[ev].iterrows():
        b = base.get(r.day_of_week, np.nan)
        if np.isnan(b):
            b = base_all.get(r.day_of_week, d[tr].demand.quantile(q))
        flags = [h for h in special if r[h] == 1]
        day_f = [h for h in flags if h.endswith("_day") or h in ("bakery_birthday", "early_december")]
        use = day_f if day_f else flags
        ms = [mult[h][0] for h in use if h in mult]
        if flags and not ms:
            notes.append(f"{r.date:%Y-%m-%d} {flags}: no history, no adjustment")
        if FIXED:
            wet = r.rain_f if rain_on else 1.0
        else:
            wet = rainm if (r.precip_in >= RAIN_MIN_INCH and (RAIN_ON_HOLIDAYS or not flags)) else 1.0
        rec.append(b * (np.mean(ms) if ms else 1.0) * wet + CUSHION)
    return np.array(rec), notes

print(f"\n(aim = how safe; cushion {CUSHION:.0f} dz added on top)")
detail = {}
for q in AIMS:
    print(f"--- aim {q:.0%}")
    base = d[tr].groupby("day_of_week").demand.quantile(q)
    report("A0 weekday rule, all days", d.loc[ev, "day_of_week"].map(base).values + CUSHION)
    recA, notes = holiday_rule(q, holiday_multipliers(q), rain_multiplier() if USE_WEATHER else 1.0)
    report("A weekday rule, regular days + holiday x", recA)
    if q == DETAIL_AIM: detail["rec_A"] = recA
    B = HGB(loss="quantile", quantile=q, max_iter=150, learning_rate=0.05, min_samples_leaf=8, random_state=0)
    B.fit(XM[trl].assign(level=d.level[trl]), d.demand[trl])
    recB = B.predict(XM[ev].assign(level=d.level[ev])) * (d.rain_f[ev].values if FIXED else 1.0) + CUSHION
    report("B model on demand", recB)
    if q == DETAIL_AIM: detail["rec_B"] = recB
    C = HGB(loss="quantile", quantile=q, max_iter=150, learning_rate=0.05, min_samples_leaf=8, random_state=0)
    C.fit(XM[trl], d.demand[trl] / d.level[trl])
    recC = C.predict(XM[ev]) * d.level[ev] * (d.rain_f[ev] if FIXED else 1.0) + CUSHION
    report("C share of recent demand", recC)
    if q == DETAIL_AIM: detail["rec_C"] = recC
for n in sorted(set(notes)):
    print("note:", n)
print("holiday multipliers (x a regular same-weekday day, days of history):")
for h, (mu, n) in sorted(holiday_multipliers(0.8).items()):
    print(f"   {h:24s} x{mu:4.2f}  ({n})")

# ---- does weather change anything?  (same days, same aims, with and without) ----
rm = rain_multiplier()
if FIXED:
    _n_l = int(((d.rain_f < 1) & (d.rain_f == 1 - RAIN_LIGHT_DROP) & ev).sum())
    _n_h = int(((d.rain_f < 1) & (d.rain_f == 1 - RAIN_HEAVY_DROP) & ev).sum())
    print(f"\nRAIN CHECK (fixed rule): light rain {RAIN_MIN_INCH}-{RAIN_HEAVY_INCH} in trims demand {RAIN_LIGHT_DROP:.0%}, "
          f"heavy rain {RAIN_HEAVY_INCH}+ in trims it {RAIN_HEAVY_DROP:.0%}.  Rainy test days: {_n_l} light, {_n_h} heavy "
          f"(only these days differ between 'without' and 'with').")
    print("  Uses the ACTUAL rain that day; at the shelf you will only have a forecast, so a real result would be a bit worse.")
else:
    print(f"\nWEATHER CHECK: rainy days ({RAIN_MIN_INCH} in+) run about {100*(rm-1):+.0f}% vs dry days on the training data")
print(f"{'':32s} {'no sell-out':>20s} {'avg left (dz)':>20s}")
print(f"{'':32s} {'without':>9s} {'with':>10s} {'without':>9s} {'with':>10s}")
def _fit(q, Xs, ratio, f=1.0):
    m_ = HGB(loss="quantile", quantile=q, max_iter=150, learning_rate=0.05, min_samples_leaf=8, random_state=0)
    if ratio:
        m_.fit(Xs[trl], d.demand[trl] / d.level[trl]); return m_.predict(Xs[ev]) * d.level[ev].values * f + CUSHION
    m_.fit(Xs[trl].assign(level=d.level[trl]), d.demand[trl]); return m_.predict(Xs[ev].assign(level=d.level[ev])) * f + CUSHION
for q in AIMS:
    hm = holiday_multipliers(q)
    if FIXED:
        F = d.rain_f[ev].values
        rows = {"A weekday rule": (holiday_rule(q, hm, rain_on=False)[0], holiday_rule(q, hm)[0]),
                "B model": (_fit(q, X, False), _fit(q, X, False, F)),
                "C share of recent": (_fit(q, X, True), _fit(q, X, True, F))}
    else:
        rows = {"A weekday rule": (holiday_rule(q, hm)[0], holiday_rule(q, hm, rm)[0]),
                "B model": (_fit(q, X, False), _fit(q, Xw, False)),
                "C share of recent": (_fit(q, X, True), _fit(q, Xw, True))}
    print(f"aim {q:.0%}")
    for k, (r0, r1) in rows.items():
        l0, l1 = r0 - d.demand[ev].values, r1 - d.demand[ev].values
        print(f"  {k:30s} {100*(l0>=0).mean():8.0f}% {100*(l1>=0).mean():9.0f}% {l0.mean():+9.1f} {l1.mean():+9.1f}")

# ---- day-by-day file: open in Excel (close it before re-running) ----
out = d.loc[ev, ["date", "day_of_week", "paid_total_dozens", "stock", "left", "sold", "demand", "estimated"]].copy()
out.columns = ["date", "weekday", "customer_orders_dz", "had_on_shelf_dz", "left_over_dz", "sold_dz", "demand_dz", "demand_is_estimate"]
out["demand_is_estimate"] = out.demand_is_estimate.map({True: "Y", False: ""})
out["special_flags"] = d.loc[ev, special].apply(lambda r: ", ".join(k for k in special if r[k] == 1), axis=1)
for k, v in detail.items():
    out[k + "_stock_dz"] = np.round(v, 1)
out["A_vs_had"] = (out.rec_A_stock_dz - out.had_on_shelf_dz).round(1)
out["C_vs_had"] = (out.rec_C_stock_dz - out.had_on_shelf_dz).round(1)
num = out.select_dtypes("number").columns
out[num] = out[num].round(1)
out.to_csv("day_by_day.csv", index=False)
print(f"\nWrote day_by_day.csv ({len(out)} days, aim {DETAIL_AIM:.0%}). Columns: what you had vs. what A/B/C would have recommended.")

# ---- picture: forecast_accuracy.png ----
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit("matplotlib not installed: run  py -m pip install matplotlib  to get the picture.")

BLUE, ORANGE, AQUA, GREY, INK, MUTED, GRIDC = "#257de0", "#f47230", "#00b894", "#6b6b6b", "#191919", "#666666", "#e6e6e6"
dem = d.demand[ev].values
def recs_at(q):
    rA, _ = holiday_rule(q, holiday_multipliers(q), rain_multiplier() if USE_WEATHER else 1.0)
    Bm = HGB(loss="quantile", quantile=q, max_iter=150, learning_rate=0.05, min_samples_leaf=8, random_state=0)
    Bm.fit(XM[trl].assign(level=d.level[trl]), d.demand[trl])
    Cm = HGB(loss="quantile", quantile=q, max_iter=150, learning_rate=0.05, min_samples_leaf=8, random_state=0)
    Cm.fit(XM[trl], d.demand[trl] / d.level[trl])
    _f = d.rain_f[ev].values if FIXED else 1.0
    return {"A": rA, "B": Bm.predict(XM[ev].assign(level=d.level[ev])) * _f + CUSHION,
            "C": Cm.predict(XM[ev]) * d.level[ev].values * _f + CUSHION}
curves = {"A": [], "B": [], "C": []}
for q in GRID_AIMS:
    r = recs_at(q)
    for k in curves:
        left = r[k] - dem
        curves[k].append((left.mean(), 100 * (left >= 0).mean(), q))
you_left = d.stock[ev].values - dem
you = (you_left.mean(), 100 * (you_left >= 0).mean())

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#bbbbbb", "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.2), gridspec_kw={"width_ratios": [1.05, 1]})
fig.patch.set_facecolor("white")
names = {"A": "A weekday rule", "B": "B model", "C": "C share of recent"}
cols = {"A": BLUE, "B": ORANGE, "C": AQUA}
for k in curves:
    xs = [c[0] for c in curves[k]]; ys = [c[1] for c in curves[k]]
    ax1.plot(xs, ys, color=cols[k], lw=2, marker="o", ms=7, mec="white", mew=1.5, zorder=3, label=names[k])
for x, y, q in curves["A"]:
    ax1.annotate(f"{q:.0%}", (x, y), xytext=(0, -15), textcoords="offset points", color=MUTED, fontsize=8, ha="center")
ax1.scatter([you[0]], [you[1]], marker="D", s=90, color=INK, zorder=4, edgecolor="white", linewidth=1.5, label="what you actually had")
ax1.legend(frameon=False, fontsize=9.5, loc="lower right")
ax1.set_xlabel("average leftover (dozens): more is more waste  →")
ax1.set_ylabel("share of days the shelf was enough")
ax1.set_ylim(0, 100); ax1.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
ax1.grid(axis="y", color=GRIDC, lw=1); ax1.set_axisbelow(True)
ax1.set_title("Safer costs more leftovers", loc="left", fontsize=13, fontweight="bold", color=INK)
ax1.text(0.02, 0.04, "small labels = how safe each method aimed", transform=ax1.transAxes, color=MUTED, fontsize=8.5)
ax1.margins(x=0.08)

mon = d.loc[ev, "date"].dt.to_period("M").values
months = sorted(set(mon))
shelf = {"You": d.stock[ev].values, "A": detail["rec_A"], "B": detail["rec_B"], "C": detail["rec_C"]}
series = [("You (what you had)", "You", "#9b9b9b"), ("A weekday rule", "A", BLUE), ("B model", "B", ORANGE), ("C share of recent", "C", AQUA)]
w = 0.2
for i, (lab, key, col) in enumerate(series):
    vals = []
    for mth in months:
        mk = mon == mth
        vals.append(100 * ((shelf[key][mk] - dem[mk]) >= 0).mean())
    ax2.bar(np.arange(len(months)) + (i - 1.5) * w, vals, width=w - 0.02, color=col, label=lab, edgecolor="white", linewidth=1.2)
ax2.set_xticks(range(len(months)))
ax2.set_xticklabels([f"{m.strftime('%b')}\n{m.year}\n({int((mon == m).sum())} days)" for m in months], fontsize=9)
ax2.set_ylim(0, 100); ax2.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
ax2.grid(axis="y", color=GRIDC, lw=1); ax2.set_axisbelow(True)
ax2.set_title(f"By month, aiming {DETAIL_AIM:.0%}", loc="left", fontsize=13, fontweight="bold", color=INK)
ax2.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4)
for ax in (ax1, ax2):
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
est = 100 * d.estimated[ev].mean()
fig.suptitle(f"How often would the shelf have been enough?  Practice days {DEV_FROM} to {DEV_TO} ({int(ev.sum())} days)",
             x=0.01, ha="left", fontsize=15, fontweight="bold", color=INK)
fig.text(0.01, 0.925, f"Trained through {TRAIN_THROUGH}. Demand on {est:.0f}% of days is an estimate (thin or sold-out days). Cushion {CUSHION:.0f} dz. "
         "Higher and further left is better.", color=MUTED, fontsize=9.5)
fig.tight_layout(rect=(0, 0, 1, 0.91))
fig.savefig("forecast_accuracy.png", dpi=150, facecolor="white")
print("Saved forecast_accuracy.png")

# ---- picture 2 (easier to read): forecast_by_day.png ----
# Each dot = one day. Dark dot = what customers wanted. Gray line = what you had on the shelf.
# Blue line = what the weekday rule says to have. A dot ABOVE a line means that line was short that day.
dd = d.loc[ev, ["date", "day_of_week", "demand", "estimated", "stock", "precip_in"]].reset_index(drop=True)
dd["rule"] = detail["rec_A"]
dd["flag"] = (d.loc[ev, special].sum(axis=1) > 0).values
n = len(dd)
PER_ROW = 21                      # days per row of the picture (3 weeks of Wed to Sun)
rows = max(1, int(np.ceil(n / PER_ROW)))
fig2, axes = plt.subplots(rows, 1, figsize=(15, 4.6 * rows + 1.4), squeeze=False)
fig2.patch.set_facecolor("white")
RAIN_BG, HOL_BG = "#e3eefb", "#fbf0d9"
for r_i in range(rows):
    ax = axes[r_i][0]
    part = dd.iloc[r_i * PER_ROW:(r_i + 1) * PER_ROW]
    x = np.arange(len(part))
    for xi, (_, r) in zip(x, part.iterrows()):
        if r.flag:
            ax.axvspan(xi - 0.5, xi + 0.5, color=HOL_BG, zorder=0, lw=0)
        elif r.precip_in >= RAIN_MIN_INCH:
            ax.axvspan(xi - 0.5, xi + 0.5, color=RAIN_BG, zorder=0, lw=0)
    ax.plot(x, part.stock, linestyle="none", marker="_", markersize=24, markeredgewidth=3.2, color="#8f8f8f", zorder=2)
    ax.plot(x, part.rule, linestyle="none", marker="_", markersize=24, markeredgewidth=3.2, color=BLUE, zorder=3)
    solid = ~part.estimated.values
    ax.scatter(x[solid], part.demand[solid], s=70, color=INK, zorder=4)
    ax.scatter(x[~solid], part.demand[~solid], s=76, facecolor="white", edgecolor=INK, linewidth=1.8, zorder=4)
    for xi, v in zip(x, part.demand):
        ax.annotate(f"{v:.0f}", (xi, v), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.5, color=INK, zorder=5)
    labels = []
    for _, r in part.iterrows():
        extra = f"rain {r.precip_in:.1f}" if r.precip_in >= RAIN_MIN_INCH else ""
        labels.append(f"{r.date:%a}\n{r.date.month}/{r.date.day}\n{extra}")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10)
    ax.set_xlim(-0.6, PER_ROW - 0.4)
    lo = min(part.demand.min(), part.stock.min(), part.rule.min()); hi = max(part.demand.max(), part.stock.max(), part.rule.max())
    ax.set_ylim(lo - 4, hi + 5)
    ax.set_ylabel("dozens (walk-in)", fontsize=11)
    ax.tick_params(axis="y", labelsize=11)
    ax.grid(axis="y", color=GRIDC, lw=1); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
short_you = (dd.stock < dd.demand).mean() * 100
short_rule = (dd.rule < dd.demand).mean() * 100
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
handles = [Line2D([], [], linestyle="none", marker="_", markersize=18, markeredgewidth=3, color="#8f8f8f", label="what you had on the shelf"),
           Line2D([], [], linestyle="none", marker="_", markersize=18, markeredgewidth=3, color=BLUE,
                  label=f"what the rule says (aiming {DETAIL_AIM:.0%}{', with rain' if USE_WEATHER else ''})"),
           Line2D([], [], linestyle="none", marker="o", markersize=8, color=INK, label="what customers wanted (number shown)"),
           Line2D([], [], linestyle="none", marker="o", markersize=8, markerfacecolor="white", markeredgecolor=INK, markeredgewidth=1.6, label="wanted: estimate (ran thin or sold out)"),
           Patch(facecolor=RAIN_BG, label="rainy day"), Patch(facecolor=HOL_BG, label="holiday or lead-up day")]
fig2.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=11)
fig2.suptitle("Each day: what customers wanted vs. what you had vs. what the rule says", x=0.01, ha="left",
              fontsize=16, fontweight="bold", color=INK)
fig2.text(0.01, 1 - 0.80 / (4.6 * rows + 1.4), f"A dot above a dash = that amount was too low that day.   "
          f"Enough on {100 - short_you:.0f}% of days with what you had, {100 - short_rule:.0f}% with the rule.   ({n} days)",
          color=MUTED, fontsize=11.5)
fig2.tight_layout(rect=(0, 0.08 if rows == 1 else 0.05, 1, 1 - 1.05 / (4.6 * rows + 1.4)))
fig2.savefig("forecast_by_day.png", dpi=150, facecolor="white")
print("Saved forecast_by_day.png")