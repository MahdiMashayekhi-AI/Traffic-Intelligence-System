import csv
from pathlib import Path


def write_manifest(
    rows: list[dict],
    path: Path,
    class_names: list[str],
) -> None:
    base_fields = [
        "source",
        "group_id",
        "raw_split",
        "split",
        "n_images",
    ]

    fieldnames = base_fields + class_names

    expected_keys = set(fieldnames)

    for row in rows:
        keys = set(row.keys())
        missing_keys = expected_keys - keys
        extra_keys = keys - expected_keys

        if keys != expected_keys:
            raise ValueError(
                f"Row {row} has missing keys {missing_keys} and extra keys {extra_keys}"
            )

    destination_dir = path.parent
    destination_dir.mkdir(parents=True, exist_ok=True)

    with open(path, mode="w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_split_map(
    path: Path,
) -> dict[tuple[str, str], str]:
    split_map = {}

    allowed_splits = {"train", "val", "test"}
    required_cols = {"source", "group_id", "split"}

    with open(path, mode="r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or not required_cols.issubset(reader.fieldnames):
            raise ValueError(f"Invalid header: {reader.fieldnames}")

        for row in reader:
            source = row.get("source").strip()
            if not source:
                raise ValueError(f"Invalid source: {source}")

            group_id = row.get("group_id").strip()
            if not group_id:
                raise ValueError(f"Invalid group_id: {group_id}")

            split = row.get("split").strip()
            if split not in allowed_splits:
                raise ValueError(f"Invalid split: {split}")

            key = (source, group_id)
            if key in split_map:
                raise ValueError(f"Duplicate key: {key}")

            split_map[key] = split

    return split_map
