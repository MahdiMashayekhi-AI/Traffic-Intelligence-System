from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

from traffic_intelligence_system.data.grouping import group_id_from_unique_stem
from traffic_intelligence_system.data.yolo_io import read_label_file


def rarest_class(class_ids: list[int], priority: list[int]) -> int:
    for class_id in priority:
        if class_id in class_ids:
            return class_id

    return -1


def choose_val_groups(
    groups: list[str],
    labels: list[int],
    n_splits: int,
    seed: int,
) -> set[str]:
    if len(groups) != len(labels):
        raise ValueError("groups and labels must have the same length")

    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")

    n_unique_groups = len(set(groups))
    if n_unique_groups < n_splits:
        raise ValueError("n_unique_groups must be at least n_splits")

    X = np.zeros(len(labels), dtype=int)

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    _, validation_indices = next(sgkf.split(X, y=labels, groups=groups))

    return {groups[indice] for indice in validation_indices}


def make_group_splits(
    source_name: str,
    source_cfg: dict,
    interim_root: Path,
    final_classes: list[str],
    rare_priority: list[str],
    seed: int,
) -> list[dict]:
    prefix = source_cfg.get("prefix")
    split_policy = source_cfg.get("split_policy")

    train_from = split_policy.get("train_from")
    test_from = split_policy.get("test_from")
    val_n_splits = split_policy.get("val_n_splits")

    prefix_to_source = {prefix: source_name}

    priority_ids = [final_classes.index(name) for name in rare_priority]

    record_list = []
    for raw_split in (train_from, test_from):
        interim_dir = interim_root / source_name / raw_split
        if not interim_dir.is_dir():
            raise ValueError(f"{interim_dir}: not found")

        label_files = sorted(interim_dir.glob("*.txt"))
        if not label_files:
            raise ValueError(f"{interim_dir}: no label files found")

        for label in tqdm(
            label_files,
            desc=f"{source_name}/{raw_split}",
            unit="file",
            ncols=90,
            colour="cyan",
        ):
            unique_stem = label.stem
            group_id = group_id_from_unique_stem(unique_stem, prefix_to_source)
            boxes, errors = read_label_file(label)
            if errors:
                raise ValueError(f"{label}: " + "\n".join(errors))

            record_list.append(
                {
                    "raw_split": raw_split,
                    "group_id": group_id,
                    "class_ids": [box.class_id for box in boxes],
                }
            )

    train_group = {
        record["group_id"] for record in record_list if record["raw_split"] == train_from
    }
    test_group = {
        record["group_id"] for record in record_list if record["raw_split"] == test_from
    }

    if train_group & test_group:
        raise ValueError("Train and test groups have common elements")

    train_record = [record for record in record_list if record["raw_split"] == train_from]

    groups = []
    labels = []
    for record in train_record:
        groups.append(record["group_id"])
        labels.append(rarest_class(record["class_ids"], priority_ids))

    val_groups = choose_val_groups(groups, labels, val_n_splits, seed)

    group_to_split = {}
    all_groups = train_group | test_group
    for group_id in all_groups:
        if group_id in test_group:
            group_to_split[group_id] = "test"
        elif group_id in val_groups:
            group_to_split[group_id] = "val"
        else:
            group_to_split[group_id] = "train"

    group_stats = {}
    for record in record_list:
        group_id = record["group_id"]
        if group_id not in group_stats:
            group_stats[group_id] = {
                "source": source_name,
                "group_id": group_id,
                "raw_split": record["raw_split"],
                "split": group_to_split[group_id],
                "n_images": 0,
            }
            for class_name in final_classes:
                group_stats[group_id][class_name] = 0

        group_stats[group_id]["n_images"] += 1

        for class_id in record["class_ids"]:
            class_name = final_classes[class_id]
            group_stats[group_id][class_name] += 1

    rows = list(group_stats.values())

    split_order = {
        "train": 0,
        "val": 1,
        "test": 2,
    }

    rows.sort(key=lambda row: (split_order[row["split"]], row["group_id"]))
    return rows
