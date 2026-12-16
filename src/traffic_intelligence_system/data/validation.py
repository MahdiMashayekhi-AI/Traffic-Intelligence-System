from collections import Counter
from itertools import combinations
from pathlib import Path

from traffic_intelligence_system.data.grouping import group_id_from_unique_stem
from traffic_intelligence_system.data.stats import count_instances
from traffic_intelligence_system.data.yolo_io import (
    match_images_to_labels,
    read_label_file,
)

SPLITS = ("train", "val", "test")


def check_group_isolation(
    dataset_dir: Path,
    split_map: dict,
    prefix_to_source: dict[str, str],
) -> list[str]:
    problems = []
    group_split = {}

    for split in SPLITS:
        images_dir = dataset_dir / "images" / split
        if not images_dir.is_dir():
            problems.append(f"Missing images dir: {images_dir}")
            continue

        for image in images_dir.glob("*.*"):
            stem = image.stem
            prefix, separator, remaining = stem.partition("__")
            source = prefix_to_source.get(prefix)

            if not separator or not remaining:
                problems.append(f"Invalid unique stem: {stem!r}")
                continue

            try:
                group_id = group_id_from_unique_stem(stem, prefix_to_source)
            except ValueError:
                problems.append(f"Invalid unique stem: {stem!r}")
                continue

            if not source or not group_id:
                problems.append(f"Invalid prefix: {prefix!r}")
                continue

            key = (source, group_id)

            group_split.setdefault(key, set()).add(split)

            if key not in split_map:
                problems.append(f"Group missing from manifest: {key!r}")
                continue

            expected_split = split_map[key]
            if split != expected_split:
                problems.append(
                    f"Split mismatch for group {key!r}: "
                    f"actual {split!r}, manifest {expected_split!r}"
                )

    for key, splits in group_split.items():
        if len(splits) != 1:
            problems.append(
                f"Data leakage for group {key!r} in splits: {', '.join(sorted(splits))}"
            )

    return problems


def check_classes_present(
    dataset_dir: Path,
    n_classes: int,
) -> list[str]:
    problems = []

    for split in SPLITS:
        labels_dir = dataset_dir / "labels" / split
        if not labels_dir.is_dir():
            problems.append(f"Missing labels directory: {labels_dir}")
            continue

        counts = count_instances(labels_dir)

        for class_id in range(n_classes):
            if counts.get(class_id, 0) <= 0:
                problems.append(f"Split {split} is missing class {class_id}")

    return problems


def check_conservation(
    dataset_dir: Path,
    interim_dirs: list[Path],
) -> list[str]:
    problems = []

    interim_counts = Counter()
    processed_counts = Counter()

    for interim_dir in interim_dirs:
        interim_counts.update(count_instances(interim_dir))

    for split in SPLITS:
        labels_dir = dataset_dir / "labels" / split
        processed_counts.update(count_instances(labels_dir))

    class_ids = set(interim_counts.keys()) | set(processed_counts.keys())

    for class_id in sorted(class_ids):
        expected = interim_counts[class_id]
        actual = processed_counts[class_id]
        if expected != actual:
            problems.append(f"Class {class_id}: interim {expected}, processed {actual}")

    if (len(set(interim_counts.keys()) - set(processed_counts.keys()))) != 0:
        problems.append(
            f"Classes in interim but not in processed: "
            f"{len(set(interim_counts.keys()) - set(processed_counts.keys()))}"
        )

    return problems


def check_pairing(
    dataset_dir: Path,
) -> list[str]:
    problems = []

    for split in SPLITS:
        images_dir = dataset_dir / "images" / split
        labels_dir = dataset_dir / "labels" / split

        if not images_dir.is_dir():
            problems.append(f"Missing images directory: {images_dir}")
            continue

        if not labels_dir.is_dir():
            problems.append(f"Missing labels directory: {labels_dir}")
            continue

        match = match_images_to_labels(images_dir, labels_dir)

        if match.images_without_label:
            problems.append(
                f"{split}: {len(match.images_without_label)} images without labels"
            )

        if match.labels_without_image:
            problems.append(
                f"{split}: {len(match.labels_without_image)} labels without images"
            )

    return problems


def check_unique_stems(
    dataset_dir: Path,
) -> list[str]:
    problems = []

    stems_by_split = {}

    for split in SPLITS:
        images_dir = dataset_dir / "images" / split
        if not images_dir.is_dir():
            problems.append(f"Missing images directory: {images_dir}")
            continue

        stems = set()
        for image_path in images_dir.rglob("*.*"):
            stems.add(image_path.stem)

        stems_by_split[split] = stems

    # TODO 4:
    # با combinations تمام جفت split ها را بساز.
    for split_a, split_b in combinations(stems_by_split, 2):
        common = stems_by_split[split_a] & stems_by_split[split_b]
        for stem in sorted(common):
            problems.append(f"Split {split_a} and {split_b} have a common stem {stem}")

    return problems


def check_symlinks(
    dataset_dir: Path,
) -> list[str]:
    problems = []

    for split in SPLITS:
        images_dir = dataset_dir / "images" / split
        if not images_dir.is_dir():
            problems.append(f"Missing images directory: {images_dir}")
            continue

        for image_path in images_dir.iterdir():
            if image_path.is_symlink() and not image_path.exists():
                problems.append(f"Broken symlink: {image_path}")

    return problems


def check_label_values(
    dataset_dir: Path,
    n_classes: int,
) -> list[str]:
    problems = []

    for split in SPLITS:
        labels_dir = dataset_dir / "labels" / split
        if not labels_dir.is_dir():
            problems.append(f"Missing labels directory: {labels_dir}")
            continue

        for label_path in labels_dir.rglob("*.txt"):
            boxes, errors = read_label_file(label_path)

            for error in errors:
                problems.append(f"Invalid line in {label_path}: {error}")

            for box in boxes:
                if box.class_id < 0 or box.class_id >= n_classes:
                    problems.append(f"Invalid class_id in {label_path}: {box.class_id}")

    return problems


def validate_dataset(
    dataset_dir: Path,
    split_map: dict,
    prefix_to_source: dict[str, str],
    interim_dirs: list[Path],
    n_classes: int,
) -> list[str]:

    problems = []

    problems.extend(check_group_isolation(dataset_dir, split_map, prefix_to_source))
    problems.extend(check_classes_present(dataset_dir, n_classes))
    problems.extend(check_conservation(dataset_dir, interim_dirs))
    problems.extend(check_pairing(dataset_dir))
    problems.extend(check_unique_stems(dataset_dir))
    problems.extend(check_symlinks(dataset_dir))
    problems.extend(check_label_values(dataset_dir, n_classes))

    return problems
