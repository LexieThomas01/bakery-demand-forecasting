"""
Turn one year of QuickBooks exports into the columns for the Computer Entry tab.

Usage (same folder as load_qb_detail.py):
    python build_daily_table.py "DetailedMini2023.xlsm" "DetailedReg2023.xlsm" "samplers2023.xlsx"

Give it, in this order: the all-sales MINIS file, the all-sales REGULARS file,
and the SAMPLERS (store order) file. It saves daily_table_<year>.csv with one
row per day and these columns, all in DOZENS:

    date, paid_regular_dozens, paid_mini_dozens, house_regular_dozens,
    house_mini_dozens, giveaway_regular_dozens, giveaway_mini_dozens

How each number is worked out (per day, per size):
    paid     = lines QuickBooks priced above $0
    house    = the SAMPLERS file (the store order)
    giveaway = everything else that was not paid  (total - paid - house)
Jumbos and "Note" lines are ignored.
"""
import sys
from pathlib import Path

import pandas as pd

from load_qb_detail import load_detail


def by_day(lines, size, mask=None):
    sel = lines[lines["size"] == size]
    if mask is not None:
        sel = sel[mask(sel)]
    return sel.groupby("date")["qty"].sum()


def main(mini_path, reg_path, sampler_path):
    mini, mini_total = load_detail(mini_path)
    reg, reg_total = load_detail(reg_path)
    sam, sam_total = load_detail(sampler_path)

    # "paid" = priced above $0. Blank prices and $0 lines both count as not paid.
    paid = lambda d: d["price"] > 0

    table = pd.DataFrame({
        "paid_regular_dozens": by_day(reg, "Regular", paid),
        "paid_mini_dozens": by_day(mini, "Mini", paid),
        "house_regular_dozens": by_day(sam, "Regular"),
        "house_mini_dozens": by_day(sam, "Mini"),
        "total_regular": by_day(reg, "Regular"),
        "total_mini": by_day(mini, "Mini"),
    }).fillna(0)

    table["giveaway_regular_dozens"] = (table["total_regular"]
                                        - table["paid_regular_dozens"]
                                        - table["house_regular_dozens"])
    table["giveaway_mini_dozens"] = (table["total_mini"]
                                     - table["paid_mini_dozens"]
                                     - table["house_mini_dozens"])

    # A negative giveaway would mean SAMPLERS has more than QuickBooks shows that day.
    for col in ("giveaway_regular_dozens", "giveaway_mini_dozens"):
        bad = table[table[col] < -1e-9]
        if not bad.empty:
            print(f"WARNING: {len(bad)} day(s) with negative {col}:")
            print(bad[[col]].to_string())

    out_cols = ["paid_regular_dozens", "paid_mini_dozens", "house_regular_dozens",
                "house_mini_dozens", "giveaway_regular_dozens", "giveaway_mini_dozens"]
    table = table.sort_index()
    table.index.name = "date"

    year = table.index.min().year
    out = Path(mini_path).with_name(f"daily_table_{year}.csv")
    table[out_cols].to_csv(out)

    print(f"{len(table)} days, {table.index.min().date()} to {table.index.max().date()}")
    print("Yearly totals (dozens):")
    print(table[out_cols].sum().round(1).to_string())
    print("Saved", out)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)
    main(*sys.argv[1:4])
    