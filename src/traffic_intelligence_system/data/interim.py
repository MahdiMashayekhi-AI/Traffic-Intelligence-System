from collections import Counter
from pathlib import Path

from traffic_intelligence_system.data.naming import make_unique_stem, relative_stem
from traffic_intelligence_system.data.remap import apply_map_to_counts, remap_label_file
from traffic_intelligence_system.data.stats import count_instances


def ensure_inside(path: Path, parent: Path) -> None:
    if not path.resolve().is_relative_to(parent.resolve()):
        raise ValueError(f"Path: {path} is not relative to {parent}")


def convert_split(
    raw_labels_dir: Path, out_dir: Path, prefix: str, class_map: dict[int, int]
) -> dict[int, int]:
    if not raw_labels_dir.is_dir():
        raise ValueError(f"Directory {raw_labels_dir} does not exist.")

    raw_labels = sorted(raw_labels_dir.rglob("*.txt"))

    seen: dict[str, Path] = {}
    counters = Counter()
    for path in raw_labels:
        if not path.is_file():
            raise ValueError(f"Path {path} is not a file.")

        stem = make_unique_stem(prefix, relative_stem(path, raw_labels_dir))

        if stem in seen:
            raise ValueError(f"Duplicate stem {stem!r}: {seen[stem]} and {path}")

        seen[stem] = path

        counters.update(remap_label_file(path, out_dir / f"{stem}.txt", class_map))

    return dict(counters)


def verify_conservation(
    raw_labels_dir: Path, interim_dir: Path, class_map: dict[int, int]
) -> list[str]:
    raw_counts = count_instances(raw_labels_dir)
    expected = apply_map_to_counts(raw_counts, class_map)
    actual = count_instances(interim_dir)

    messages = []
    for class_id in sorted(actual.keys() | expected.keys()):
        if actual.get(class_id, 0) != expected.get(class_id, 0):
            messages.append(
                f"class {class_id}: expected {expected.get(class_id, 0)},"
                f" got {actual.get(class_id, 0)}"
            )

    n_raw_labels = sum(1 for label in raw_labels_dir.rglob("*.txt") if label.is_file())
    n_interim_labels = sum(1 for label in interim_dir.rglob("*.txt") if label.is_file())

    if n_raw_labels != n_interim_labels:
        messages.append(f"files: expected {n_raw_labels}, got {n_interim_labels}")

    return messages
