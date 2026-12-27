# Bakery Demand Forecasting

Recommends how many cupcakes to have on the walk-in shelf each day, so the shelf doesn't sell out and a small cushion is left over at close.

Built from my work managing a small independent bakery. Leftovers are donated, the bakery never discounts, and prices can't be raised, so the only lever is how much to bake. This project asks whether data can improve that decision.

> **Data note:** the real sales and production data is private and is not in this repository. The repo contains the code only. Any sample data is fake or scaled.

## The problem

Each day, a store order is placed the day before, and bakers add extra product on top. Bake too little and the shelf sells out early. Bake too much and product is wasted. The goal is to recommend a total stock level that:

- keeps the shelf from selling out on most days,
- leaves about 2 dozen or more at close,
- uses only information known the day before (weekday, month, holidays, customer orders already placed, optional weather forecast).

## Data

About 3 years of daily records: handwritten stock and leftover counts, plus QuickBooks order exports. Customer orders are separated from the store's own order by price (customer orders are priced lines).

A key issue is **censored demand**: on days the shelf sells out, sales understate real demand. The model estimates demand on those days instead of treating sales as the truth.

## Method

1. **Weekday rule (baseline).** A high percentile of past demand for each weekday.
2. **Weekday rule with adjustments.** Multipliers for holidays, lead-up days, the graduation season and rain.
3. **Gradient-boosted quantile models** (scikit-learn `HistGradientBoostingRegressor`), predicting a high quantile of demand plus a cushion.

### Testing

- Walk-forward testing: train on earlier data, test on the next block, never tune on a block after seeing it.
- A final test period was locked and run once, with settings frozen and recorded beforehand.
- Compared against the weekday baseline and against what was actually stocked.

## Analyses

- **Shelf analysis:** how often the shelf runs thin, by weekday and month.
- **Same-day vs. pre-orders:** how much of each day's demand is known ahead.
- **Weather and social media:** tested for any link to sales, reported either way.
- **Flavors:** popularity, monthly (rotating) flavors, least popular, sampler boxes.

## Results

_To be filled in after the final test._

| | No sell-out | 2+ dozen left | Avg. left |
|---|---|---|---|
| What was stocked | | | |
| Weekday rule | | | |
| Model | | | |

## Limitations

- About 1,000 days of data, so results are noisy.
- Demand on sold-out days is an estimate.
- Holidays occur only a few times in the data.
- The tool recommends a total stock level and does not control the bakers' extras.

## Files

| File | Purpose |
|---|---|
| `load_qb_detail.py`, `build_daily_table.py`, `Combine_years.py` | Build the daily table from QuickBooks exports |
| `add_calendar.py`, `add_weather.py` | Add holidays and weather |
| `store_order_model.py` | Forecast model and testing |
| `train_orders_model.py` | Practice model that predicts daily customer order volume, testing whether holidays, seasons and weather beat a simple weekday-and-month guess |
| `shelf_analysis.py`, `same_day_vs_orders.py` | Shelf and pre-order analyses |
| `popular_flavors.py`, `monthly_flavors.py`, `least_popular_flavors.py`, `flavors_by_month.py`, `all_monthly_flavors_ranked.py`, `sampler_boxes.py` | Flavor analyses |
| `rain_impact.py`, `warm_day_impact.py`, `add_sunshine.py`, `sunshine_impact.py` | Weather analyses: how rain, temperature and sunshine relate to walk-in sales |
|`flavor_trend.py`, `flavor_years.py` | Flavor analyses: limited-time flavors, one flavor over time, one flavor year vs year |

## Tech

## Tech

Python, pandas, scikit-learn, matplotlib. A Streamlit app is planned.

Weather data by [Open-Meteo.com](https://open-meteo.com/), used under CC BY 4.0.

## Status

Analysis tools complete. Final forecast test in progress.
