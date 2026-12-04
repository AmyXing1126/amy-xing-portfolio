import collections
import csv
import datetime
import io
import pathlib
import re
import unicodedata
import zipfile

# Private Rice Facilities export, not included in this repo.
ARCHIVE = pathlib.Path(__file__).resolve().parents[1] / "data/raw/reservations_export.zip"
OUTPUT = pathlib.Path("ns_calendar_clean_merged_reservations_room_time.csv")
SOURCE_FIXED_OFFSET = datetime.timezone(datetime.timedelta(hours=-5))


def central_created(value):
    parsed = datetime.datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    return parsed.astimezone(SOURCE_FIXED_OFFSET).replace(tzinfo=None).strftime(
        "%Y-%m-%d %H:%M:%S"
    )


def resource_calendar_id(room):
    match = re.search(
        r"_((?:rice\.edu_|c_).+@resource\.calendar\.google\.com)$", room.strip()
    )
    return match.group(1) if match else ""


def room_label(room):
    return re.sub(
        r"_((?:rice\.edu_|c_).+@resource\.calendar\.google\.com)$", "", room.strip()
    )


def normalized(value):
    value = unicodedata.normalize("NFKD", value or "").encode("ascii", "ignore").decode()
    return "".join(character.lower() for character in value if character.isalnum())


def main():
    with zipfile.ZipFile(ARCHIVE) as archive:
        with archive.open("reservations.csv") as source:
            reservations_reader = csv.DictReader(
                io.TextIOWrapper(source, encoding="utf-8-sig", newline="")
            )
            reservation_fields = reservations_reader.fieldnames
            reservations = list(reservations_reader)

        by_uid_time = collections.defaultdict(list)
        by_calendar_time = collections.defaultdict(list)
        by_time = collections.defaultdict(list)
        reservation_meta = []

        for index, row in enumerate(reservations):
            local_time = central_created(row["created"])
            calendar_id = resource_calendar_id(row["room"])
            label = room_label(row["room"])
            label_normalized = normalized(label)
            reservation_meta.append((local_time, calendar_id, label, label_normalized))
            by_time[local_time].append(index)
            if row["UID"].strip():
                by_uid_time[(row["UID"].strip(), local_time)].append(index)
            if calendar_id:
                by_calendar_time[(calendar_id, local_time)].append(index)

        with archive.open("ns_calendar_clean.csv") as source, OUTPUT.open(
            "w", encoding="utf-8", newline=""
        ) as destination:
            calendar_reader = csv.DictReader(
                io.TextIOWrapper(source, encoding="utf-8-sig", newline="")
            )
            calendar_fields = calendar_reader.fieldnames
            shared = (set(calendar_fields) & set(reservation_fields)) - {"created"}
            calendar_names = {
                field: field + "_calendar" if field in shared else field
                for field in calendar_fields
            }
            reservation_names = {
                field: field + "_reservation" if field in shared else field
                for field in reservation_fields
                if field != "created"
            }
            output_fields = (
                list(calendar_names.values())
                + ["created_reservation_utc", "match_method", "matched_room_label"]
                + list(reservation_names.values())
            )
            writer = csv.DictWriter(destination, fieldnames=output_fields)
            writer.writeheader()

            method_counts = collections.Counter()
            matched_calendar_rows = 0
            output_rows = 0
            matched_reservation_indexes = set()

            for calendar_row in calendar_reader:
                created = calendar_row["created"].strip()
                if not created:
                    continue

                uid_candidates = by_uid_time.get(
                    (calendar_row["iCalUID"].strip(), created), []
                )
                calendar_candidates = by_calendar_time.get(
                    (calendar_row["calendarId"].strip(), created), []
                )

                if uid_candidates:
                    same_room = [
                        index
                        for index in uid_candidates
                        if reservation_meta[index][1]
                        and reservation_meta[index][1] == calendar_row["calendarId"].strip()
                    ]
                    location = normalized(calendar_row["location"])
                    same_room_text = [
                        index
                        for index in uid_candidates
                        if reservation_meta[index][3]
                        and len(reservation_meta[index][3]) >= 8
                        and reservation_meta[index][3] in location
                    ]
                    if same_room:
                        candidates = same_room
                        method = "iCalUID + created + room resource calendar"
                    elif same_room_text:
                        candidates = same_room_text
                        method = "iCalUID + created + building/floor/room text"
                    elif len(uid_candidates) == 1:
                        candidates = uid_candidates
                        method = "unique iCalUID + created"
                    else:
                        candidates = []
                        method = ""
                elif calendar_candidates:
                    candidates = calendar_candidates
                    method = "room resource calendar + created"
                else:
                    location = normalized(calendar_row["location"])
                    candidates = []
                    for index in by_time.get(created, []):
                        room_normalized = reservation_meta[index][3]
                        if room_normalized and len(room_normalized) >= 8 and room_normalized in location:
                            candidates.append(index)
                    method = "building/floor/room text + created"

                if not candidates:
                    continue

                # Recurring events can repeat the same UID and creation timestamp.
                # Pair them one-to-one in reservation start-time order instead of
                # producing a Cartesian product.
                available = [
                    index for index in dict.fromkeys(candidates)
                    if index not in matched_reservation_indexes
                ]
                if not available:
                    continue
                candidates = [
                    min(
                        available,
                        key=lambda index: (
                            reservations[index]["start"],
                            reservations[index]["end"],
                            index,
                        ),
                    )
                ]

                matched_calendar_rows += 1
                method_counts[method] += 1
                for index in dict.fromkeys(candidates):
                    reservation = reservations[index]
                    output = {
                        calendar_names[field]: value
                        for field, value in calendar_row.items()
                    }
                    output["created_reservation_utc"] = reservation["created"]
                    output["match_method"] = method
                    output["matched_room_label"] = reservation_meta[index][2]
                    output.update(
                        {
                            reservation_names[field]: reservation[field]
                            for field in reservation_names
                        }
                    )
                    writer.writerow(output)
                    output_rows += 1
                    matched_reservation_indexes.add(index)

    print("output={}".format(OUTPUT.resolve()))
    print("matched_calendar_rows={}".format(matched_calendar_rows))
    print("matched_reservation_rows={}".format(len(matched_reservation_indexes)))
    print("output_rows={}".format(output_rows))
    for method, count in method_counts.items():
        print("{}={}".format(method, count))


if __name__ == "__main__":
    main()
