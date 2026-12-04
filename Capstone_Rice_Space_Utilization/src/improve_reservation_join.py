from pathlib import Path
from zipfile import ZipFile
import re
import pandas as pd


# 1. Read the reservation, room, and research-group files
# Based on the room-matching approach in arima_1028.ipynb.
# Run with Anaconda Python. This joins ROOM ALLOCATIONS, not event users.
root = Path(__file__).resolve().parents[1] / "data/raw"  # private, not included
space_folder = root / "Data Extracts from Snowflake"
zip_path = root / "reservations_export.zip"
output_folder = Path(__file__).resolve().parents[1] / "outputs/reservation_join"
output_folder.mkdir(parents=True, exist_ok=True)

with ZipFile(zip_path) as archive:
    with archive.open("cap_reservation2.csv") as file:
        legacy = pd.read_csv(file, dtype="string", usecols=["building", "room", "UID", "start", "end", "status_x", "calendarId"])
    with archive.open("reservations.csv") as file:
        bookings = pd.read_csv(file, dtype="string", usecols=["building", "room", "UID", "start", "end", "status"])
resources = pd.read_csv(root / "Resources.csv", dtype="string", encoding="utf-8-sig")
spaces = pd.read_csv(space_folder / "V_SPACE_DETAIL.csv", dtype="string", encoding="utf-8-sig")
buildings = pd.read_csv(space_folder / "V_SPACE_BUILDING_DETAIL.csv", dtype="string", encoding="utf-8-sig")
groups = pd.read_csv(space_folder / "V_SPACE_CHARGEBACK.csv", dtype="string", encoding="utf-8-sig")


# Inspect the earlier notebook's starting table. Counts here cover its FULL export.
legacy = legacy.dropna(subset=["start", "end"])
legacy = legacy[legacy["status_x"] != "cancelled"].copy()
legacy_email = legacy["room"].str.extract(r"_((?:rice\.edu_|c_).+@resource\.calendar\.google\.com)$")[0]
legacy_key = ["building", "room", "UID", "start", "end"]
legacy_audit = pd.Series({
    "rows_after_original_cleaning": len(legacy),
    "distinct_booking_keys": len(legacy.drop_duplicates(legacy_key)),
    "extra_rows_with_repeated_booking_keys": int(legacy.duplicated(legacy_key).sum()),
    "calendar_different_from_reserved_room": int((legacy_email != legacy["calendarId"]).sum()),
}, name="count")
legacy_audit.to_csv(output_folder / "original_table_audit.csv")
print("Original merged-table audit (full export):")
print(legacy_audit)


# 2. Use the same study year as the utilization analysis
for column in ["start", "end"]:
    original = bookings[column].copy()
    date_only = original.str.fullmatch(r"\d{4}-\d{2}-\d{2}", na=False)
    bookings[column] = pd.to_datetime(original, format="mixed", utc=True, errors="coerce").dt.tz_convert("America/Chicago")
    bookings.loc[date_only, column] = pd.to_datetime(original[date_only]).dt.tz_localize("America/Chicago")

bookings = bookings[(bookings["status"] == "CONFIRMED") & (bookings["end"] > bookings["start"])].copy()
bookings = bookings.drop_duplicates(["building", "room", "UID", "start", "end"])
bookings = bookings[
    (bookings["start"] < pd.Timestamp("2026-10-01", tz="America/Chicago")) &
    (bookings["end"] > pd.Timestamp("2025-10-01", tz="America/Chicago"))
].copy()
bookings["reservation_room_name"] = bookings["room"].str.split("_").str[0]
non_room = bookings["reservation_room_name"].str.contains(
    r"cart|group calendar|events support|support schedule|event schedule|school of engineering events",
    case=False, na=False,
)
bookings = bookings[~non_room].copy()
bookings["resourceEmail"] = bookings["room"].str.extract(r"_((?:rice\.edu_|c_).+@resource\.calendar\.google\.com)$")[0]


# 3. Match ORIGINAL calendar events at the reservation-occurrence level
# Matching only UID can attach many occurrences or other rooms to one booking.
calendar = pd.read_csv(root / "rice.edu - Calendar Events.csv", dtype="string", encoding="utf-8-sig", usecols=[
    "calendarId", "id", "iCalUID", "status", "start.dateTime", "start.date", "end.dateTime", "end.date"
])
calendar = calendar[calendar["status"] == "confirmed"].copy()
for column in ["start", "end"]:
    time_values = calendar[column + ".dateTime"]
    date_values = calendar[column + ".date"]
    calendar[column] = pd.to_datetime(time_values, format="mixed", utc=True, errors="coerce").dt.tz_convert("America/Chicago")
    all_day = time_values.isna() & date_values.notna()
    calendar.loc[all_day, column] = pd.to_datetime(date_values[all_day]).dt.tz_localize("America/Chicago")
calendar = calendar.rename(columns={"calendarId": "resourceEmail", "iCalUID": "UID", "id": "calendar_event_id"})
calendar_key = ["resourceEmail", "UID", "start", "end"]
calendar = calendar.dropna(subset=calendar_key + ["calendar_event_id"])
calendar = calendar.drop_duplicates(calendar_key + ["calendar_event_id"])
ambiguous_keys = calendar.loc[calendar.duplicated(calendar_key, keep=False), calendar_key].drop_duplicates()
unique_calendar = calendar.drop_duplicates(calendar_key, keep=False)
bookings = bookings.merge(unique_calendar[calendar_key + ["calendar_event_id"]], on=calendar_key, how="left", validate="many_to_one")
bookings = bookings.merge(ambiguous_keys.assign(ambiguous_calendar=True), on=calendar_key, how="left", validate="many_to_one")
bookings["calendar_match_status"] = "no_exact_match"
bookings.loc[bookings["calendar_event_id"].notna(), "calendar_match_status"] = "exact_unique_match"
bookings.loc[bookings["ambiguous_calendar"] == True, "calendar_match_status"] = "multiple_calendar_events"
# Do not delete unmatched reservations or pick an arbitrary calendar event.
print("\nExact calendar matches (study year):")
print(bookings["calendar_match_status"].value_counts())


# 4. Match room calendars to Resources using their exact resource email
room_map = bookings[["building", "resourceEmail", "reservation_room_name"]].drop_duplicates()
room_map = room_map.merge(
    resources[["resourceEmail", "resourceName", "floorName"]],
    on="resourceEmail", how="left", validate="many_to_one",
)
# Reservation codes and the building reference use two different abbreviations.
room_map["building_abbr"] = room_map["building"].replace({"Fondren": "FON", "MAX": "MXF"})
room_map = room_map.merge(
    buildings[["FEP_BUILDING", "FEP_BUILDING_ABBR"]],
    left_on="building_abbr", right_on="FEP_BUILDING_ABBR", how="left", validate="many_to_one",
)


# 5. Propose a physical-room match using building, floor, and room number
# These are CANDIDATES for review: Resources has no separate official room-number field.
# Normalize numeric floors such as 1 and 01. Keep B and B1 distinct.
# Maxfield uses floor B and room numbers B-10, B-11, and B-12.
spaces["floor_key"] = spaces["FLOOR"].str.upper().str.strip().str.lstrip("0")
spaces["room_key"] = spaces["ROOM"].str.upper().str.strip().str.lstrip("0")
room_map["candidate_LOC_PATH"] = ""
room_map["candidate_room_number"] = ""
room_map["mapping_status"] = "needs_room_review"
room_map["mapping_method"] = "unresolved"

for index, row in room_map.iterrows():
    if pd.isna(row["floorName"]) or pd.isna(row["resourceName"]):
        continue
    floor = row["floorName"].upper().strip().lstrip("0")
    # Remove numeric parentheses such as Procedure (1) or (Capacity 6).
    name = re.sub(r"\((?:capacity\s*)?\d+\)", "", row["resourceName"], flags=re.IGNORECASE)
    tokens = re.findall(r"\b[A-Z]?\d{1,4}[A-Z]?\b", name.upper())
    candidates = []
    for token in tokens:
        candidates.append(token.lstrip("0"))
        if row["FEP_BUILDING"] == "102" and floor == "B":
            candidates.append("B-" + token.lstrip("0"))
    matches = spaces[
        (spaces["BUILDING"] == row["FEP_BUILDING"]) &
        (spaces["floor_key"] == floor) &
        spaces["room_key"].isin(candidates)
    ].drop_duplicates("LOC_PATH")
    method = "building_floor_room_number"
    # A named room such as Kyle Morrow Room may have no number in Resources.
    # Accept an exact name only when it identifies one room on the same floor.
    if len(matches) == 0:
        matches = spaces[
            (spaces["BUILDING"] == row["FEP_BUILDING"]) &
            (spaces["floor_key"] == floor) &
            (spaces["ROOM_NAME"].str.strip().str.upper() == row["resourceName"].strip().upper())
        ].drop_duplicates("LOC_PATH")
        method = "building_floor_exact_room_name"
    if len(matches) == 1:
        room_map.loc[index, "mapping_method"] = method
        room_map.loc[index, "candidate_LOC_PATH"] = matches.iloc[0]["LOC_PATH"]
        room_map.loc[index, "candidate_room_number"] = matches.iloc[0]["ROOM"]
        room_map.loc[index, "mapping_status"] = "unique_room_candidate_not_manually_verified"


# 6. Keep every allocated research group for a shared room
# Do not choose the first group or duplicate a booking once per group.
allocations = groups[["LOC_PATH", "BUILDING", "FLOOR", "SPACE", "ALLOCANT_WORK_GROUP", "ALLOCANT_PERCENT", "ALLOCANT_AREA"]].copy()
allocations.to_csv(output_folder / "research_group_allocations.csv", index=False)
group_lists = []
for location, rows in groups.groupby("LOC_PATH"):
    names = sorted(rows["ALLOCANT_WORK_GROUP"].dropna().str.strip().unique())
    named_groups = []
    unassigned_groups = []
    for name in names:
        if name.lower().startswith("unassigned research group"):
            unassigned_groups.append(name)
        else:
            named_groups.append(name)
    group_lists.append([location, "; ".join(names), len(names), "; ".join(named_groups), "; ".join(unassigned_groups)])
group_lookup = pd.DataFrame(group_lists, columns=["candidate_LOC_PATH", "candidate_room_allocated_groups", "allocated_group_count", "named_allocated_groups", "unassigned_group_labels"])
room_map = room_map.merge(group_lookup, on="candidate_LOC_PATH", how="left", validate="many_to_one")
room_map["allocation_status"] = "no_allocation_found"
room_map.loc[room_map["allocated_group_count"].notna(), "allocation_status"] = "allocation_found_for_candidate_room"
room_map.loc[room_map["candidate_LOC_PATH"] == "", "allocation_status"] = "room_not_mapped"
room_map.to_csv(output_folder / "room_mapping_review.csv", index=False)


# 7. Keep one output row per reservation
# Missing groups remain missing. Never infer them from building or department alone.
result = bookings.merge(
    room_map[["building", "resourceEmail", "resourceName", "floorName", "candidate_room_number", "candidate_LOC_PATH", "candidate_room_allocated_groups", "allocated_group_count", "mapping_status", "mapping_method", "allocation_status", "named_allocated_groups", "unassigned_group_labels"]],
    on=["building", "resourceEmail"], how="left", validate="many_to_one",
)
assert len(result) == len(bookings)
result["booking_research_group"] = pd.NA
result = result[[
    "UID", "start", "end", "building", "reservation_room_name", "resourceName", "floorName",
    "candidate_room_number", "candidate_LOC_PATH", "candidate_room_allocated_groups", "allocated_group_count",
    "booking_research_group", "calendar_event_id", "calendar_match_status", "mapping_status", "mapping_method", "allocation_status", "named_allocated_groups", "unassigned_group_labels",
]]
result.to_csv(output_folder / "reservations_with_room_groups.csv", index=False)

summary = result.groupby("building").agg(
    reservations=("UID", "size"),
    reservations_with_group_candidates=("candidate_room_allocated_groups", "count"),
)
summary["exact_calendar_matches"] = result[result["calendar_match_status"] == "exact_unique_match"].groupby("building").size()
summary["room_calendars"] = room_map.groupby("building").size()
summary["room_calendars_with_group_candidates"] = room_map.groupby("building")["candidate_room_allocated_groups"].count()
summary.to_csv(output_folder / "join_coverage.csv")
print(summary.to_string())
assert not result.duplicated(["UID", "start", "end", "building", "reservation_room_name"]).any()
print("\nReview the room mapping before treating the candidate groups as confirmed room allocations.")
print("Room allocations do not identify the group that actually booked or used an event.")
print("The source has no allocation validity dates, so historical group membership is not established.")
print("Saved to:", output_folder)

notes = """Improved data preparation based on arima_1028.ipynb.
The supplied notebook ends at join diagnostics; it does not yet fit ARIMA.
Original-table audit covers the full cap_reservation2 export. Improved results use the 2025-10-01 to 2026-09-30 study year; their percentages are not directly comparable.
Use reservations.csv as the base to preserve bookings absent from the calendar-side combined table.
Join original calendar events by room calendar, UID, start, and end, with a many-to-one validation.
Match Resources using the reservation's own resource email, not an unverified calendar match.
Normalize building aliases; keep basement floor B distinct from B1. Validate room-number or exact-name candidates against the space table.
All physical-room matches remain candidates requiring review. Never fuzzy-match names or silently override conflicting room numbers.
Aggregate allocation groups by LOC_PATH before the join, keeping one output row per reservation.
Keep named groups separate from Unassigned Research Group labels.
Room-allocated groups do not identify the lab that booked an event. booking_research_group remains blank.
The source does not provide historical allocation validity dates.
For later ARIMA work, construct a complete daily utilization series for each room, including weekends and zero-booking days under a completeness assumption. Merge overlapping bookings before summing time.
Use chronological train/validation/test periods. Compare ARIMA or weekly seasonal ARIMA with a last-week baseline. Do not train on the duplicated joined rows, or count a shared reservation once for every allocated group.
No ARIMA model or forecast is produced by this notebook; this improvement is to its existing data-preparation work.
"""
(output_folder / "README.txt").write_text(notes, encoding="utf-8")
