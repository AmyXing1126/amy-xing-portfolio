# Space Matters: How Rice University Departments Use Their Meeting Rooms

**Data Science Capstone (DSCI 435, D2K Lab), Rice University, Fall 2026**
Sponsor: Rice Facilities and Capital Planning · Team of five students · Status: analysis complete, final report in progress

![Departments by time-based and capacity-based utilization](figures/01_department_categories.png)

## The question

Rice assigns floor space to departments, but nobody had measured how much of that space is actually used. The Facilities team asked two things:

1. **Utilization.** Which departments use their allocated space heavily, and which use it lightly?
2. **Outliers.** Which departments behave unusually, either compared with other departments or compared with their own past?

## Why this was hard

The data lived in three systems that were never designed to be joined:

- **Room bookings** (Google Calendar and the reservation system, about 160,000 raw rows). These identify a room only by a text label such as `BRC-10-Room 1042 (Capacity 6)`.
- **Space occupancy.** Which department holds what share of each floor.
- **Building details.** These map full building names to the short codes used in bookings.

Rooms are booked one at a time, but space is assigned by floor. Times arrived in a mix of UTC and local offsets. About 76% of floor-days had no bookings at all, and they had to count as zero use, not as missing data. Getting these details right mattered more than the choice of model.

## What we did

1. **Join and clean** (`src/improve_reservation_join.py`, `src/merge_calendar_reservations.py`). We matched bookings to floors through normalised building codes and floor numbers, then dropped cancelled, duplicate and all-day records. All times were converted to Central Time. Rows go through many-to-one validation, so a booking is never counted twice.
2. **Measure utilization** (`notebooks/01_department_utilization.ipynb`). Each meeting is clipped to the 8 a.m. to 5 p.m. working day. Floor activity is split among departments by their share of the floor. Two measures come out of this:
   - *time-based*: booked room-hours ÷ available room-hours
   - *capacity-based*: person-hours ÷ available person-hours

   The final dataset covers November 2025 to October 2026: 36 departments, 4 buildings, 16 floors and 3,993 floor-days.
3. **Find unusual days** (`notebooks/02_daily_outliers_iqr_mad.ipynb`). This step compares each department-day with two references: the same department's previous 180 days, and other departments on the same date. It uses two robust rules, IQR fences and MAD z-scores. A day is scored only when at least 8 reference values exist.
4. **Find unusual departments** using three methods, compared side by side:
   - **kNN distance** (`src/department_scaling.py`). Tests four feature scalings, because the two measures sit on very different ranges (0–20% vs 0–93%).
   - **DBSCAN** (`notebooks/03_dbscan_outliers.ipynb`). The radius comes from a k-distance plot. A sensitivity grid over `eps` and `min_samples` shows which flags are stable.
   - **Isolation Forest** (`notebooks/04_model_comparison.ipynb`). Scores are averaged over 20 seeds. The cutoff is the median + 3 × MAD.

## Results

| Model | Departments flagged | Share of 36 |
|-------|--------------------:|------------:|
| kNN distance | 8 | 22% |
| Isolation Forest | 5 | 14% |
| DBSCAN | 4 | 11% |

![Agreement between the three outlier models](figures/04_model_agreement.png)

- All three models flag **two departments**: one books its rooms for many hours but fills very few seats, and the other is low on both measures. These are the strongest findings.
- **Isolation Forest is the final model.** It is designed for anomaly detection, flags the fewest departments, has no neighbourhood size to tune, and every department it flags is also flagged by kNN.
- **Disagreements are informative.** Two departments flagged only by DBSCAN share a floor and therefore have identical values. DBSCAN marks such tied points as noise. That is a quirk of the method, not a real finding, and the sensitivity grid makes it visible.

**Limits I would state to the sponsor.** Bookings measure reserved use, not who actually turned up. Departments on the same floor share one measurement. With 36 departments and no ground-truth labels, a flag means "worth a closer look", not "space is being wasted".

## My contributions

The project was a team effort with Naomi Saenger, Claire Wang, Kairi Mano and Mustafa Vejlani. My parts were:

- the improved reservation join and the calendar-reservation merge (`src/`)
- the department utilization notebook, which builds on Naomi's utilization formulas and adds the floor inventory and the four-group classification
- the IQR/MAD daily outlier analysis
- the kNN scaling comparison, with its unit tests
- the DBSCAN analysis and the three-model comparison

## Reproduce

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v   # checks the published kNN results and edge cases
python src/department_scaling.py          # writes outputs/scaling/
cd notebooks && jupyter notebook          # 03 and 04 run from data/processed/
```

| Folder | Contents |
|--------|----------|
| `data/processed/` | Department-level aggregates (36 rows). Enough to rerun notebooks 03–04 and `department_scaling.py` |
| `notebooks/` | 01–02 need the private raw data. They are shown with their saved outputs |
| `src/` | Data joining and the kNN scaling script |
| `tests/` | Unit tests for the kNN scoring |
| `figures/`, `results/` | Saved plots and tables |
| `report/` | Final report and poster (in progress) |

**Data.** The raw booking records belong to Rice University and contain personal information, so they are not published here. This repository is shared with the course instructor's permission.
