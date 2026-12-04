# Data

## `processed/` (included)

| File | Rows | What it is |
|------|-----:|-----------|
| `department_categories.csv` | 36 | One row per department for Nov 2025 – Oct 2026: booked hours, person-hours, available hours, time-based and capacity-based utilization, and the four-group category. Input to notebooks 03 and 04. |
| `department_period_utilization.csv` | 36 | The same period with the earlier combined utilization measure. Input to `src/department_scaling.py` and its tests. |

Utilization values are percentages: `20` means 20%.

## `raw/` (not included)

The raw exports are room bookings, Google Calendar resource events, and the space occupancy and building tables from Rice's Snowflake warehouse. They belong to Rice University. They include meeting titles and organiser details, so they are not published. Notebooks 01–02 and the scripts in `src/` expect them in `data/raw/`. Those notebooks are shown with their saved outputs.
