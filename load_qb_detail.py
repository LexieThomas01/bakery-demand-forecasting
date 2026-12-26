"""
Load a QuickBooks "Sales by Item Detail" or "Sales by Customer Detail" export
into a clean table and daily totals by size.

Usage (in the VS Code terminal, from the folder that holds this file):
    python load_qb_detail.py "DetailedMini2023.xlsm"
    python load_qb_detail.py "samplers2023.xlsx"

It prints a check against QuickBooks' own grand total, then saves
<name>_daily.csv next to the file you gave it. The data never leaves your computer.
"""
import sys
from pathlib import Path

import pandas as pd

NEEDED = ["Date", "Item", "Qty", "Sales Price", "Amount"]


def load_detail(path, sheet="Sheet1"):
    """Return (lines, grand_total_qty).

    These exports are laid out like a printed report: group headers, one row per
    sale, then "Total ..." rows. The two report types also put the columns in
    different places, so we find the header row by name instead of by position.
    A real sale row is the only kind that has a date, so we keep rows with a
    valid date and drop everything else.
    """
    raw = pd.read_excel(path, sheet_name=sheet, header=None)

    # 1. Find the header row (the row that says Date / Item / Qty ...)
    header_row = None
    for i, row in raw.iterrows():
        labels = [str(v).strip() for v in row if pd.notna(v)]
        if all(name in labels for name in NEEDED):
            header_row = i
            col_of = {str(v).strip(): j for j, v in enumerate(row) if pd.notna(v)}
            break
    if header_row is None:
        raise ValueError(f"Could not find a header row with {NEEDED} in {path}")

    # 2. Keep just the columns we need, under clean names
    lines = raw.iloc[header_row + 1:, [col_of[n] for n in NEEDED]].copy()
    lines.columns = ["date", "item", "qty", "price", "amount"]
    lines["date"] = pd.to_datetime(lines["date"], errors="coerce", format="mixed")
    lines = lines.dropna(subset=["date", "item"]).reset_index(drop=True)
    lines["qty"] = pd.to_numeric(lines["qty"])
    lines["price"] = pd.to_numeric(lines["price"])

    # 3. "Mini:Banana Cream Pie" -> size "Mini", flavor "Banana Cream Pie".
    #    Items with no colon (like "Note") get the size "Other".
    parts = lines["item"].str.split(":", n=1, expand=True)
    has_colon = lines["item"].str.contains(":")
    lines["size"] = parts[0].where(has_colon, "Other")
    lines["flavor"] = parts[1].where(has_colon, parts[0])

    # 4. QuickBooks prints its own grand total on the row whose first cell says TOTAL
    total_row = raw[raw[0] == "TOTAL"]
    grand_total = float(total_row[col_of["Qty"]].iloc[0]) if not total_row.empty else None
    return lines, grand_total


def daily_by_size(lines):
    """One row per day, one column per size (Mini, Regular, ...), plus the total."""
    daily = lines.pivot_table(index="date", columns="size", values="qty",
                              aggfunc="sum", fill_value=0)
    daily["total"] = daily.sum(axis=1)
    return daily


if __name__ == "__main__":
    path = Path(sys.argv[1])
    lines, grand_total = load_detail(path)
    daily = daily_by_size(lines)

    mine = lines["qty"].sum()
    print(f"{len(lines)} sale lines, {daily.shape[0]} days with sales")
    print("By size:", lines.groupby("size")["qty"].sum().to_dict())
    print(f"My total: {mine}   QuickBooks total: {grand_total}")
    if grand_total is not None and abs(mine - grand_total) > 1e-6:
        print("WARNING: totals do not match - some rows were missed.")
    else:
        print("Totals match.")

    out = path.with_name(path.stem + "_daily.csv")
    daily.to_csv(out)
    print("Saved", out)