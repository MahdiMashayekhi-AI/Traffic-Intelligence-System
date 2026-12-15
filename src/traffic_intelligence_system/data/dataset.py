import shutil
import warnings
from dataclasses import dataclass
from pathlib import Path

import yaml

from traffic_intelligence_system.data.grouping import get_group_id
from traffic_intelligence_system.data.naming import make_unique_stem, relative_stem
from traffic_intelligence_system.data.yolo_io import (
    get_split_dirs,
    match_images_to_labels,
)


@dataclass(frozen=True)
class PlanItem:
    split: str
    stem: str
    image_path: Path
    label_path: Path


def plan_dataset(
    cfg: dict,
    raw_root: Path,
    interim_root: Path,
    split_map: dict[tuple[str, str], str],
) -> list[PlanItem]:
    items = []
    seen_stems = set()
    n_unlabelled = 0

    for source_name, source_cfg in cfg["sources"].items():
        layout = source_cfg["layout"]
        prefix = source_cfg["prefix"]
        raw_splits = source_cfg["splits"]

        for raw_split in raw_splits:
            images_dir, labels_dir = get_split_dirs(
                raw_root / source_name, raw_split, layout
            )
            match = match_images_to_labels(images_dir, labels_dir)

            n_unlabelled += len(match.images_without_label)

            for image_path, raw_label_path in match.pairs:
                rel_stem = relative_stem(raw_label_path, labels_dir)
                stem = make_unique_stem(prefix, rel_stem)
                group = get_group_id(source_name, rel_stem)

                key = (source_name, group)
                if key not in split_map:
                    raise ValueError(
                        f"Group {group!r} from source {source_name!r} "
                        "not found in split map"
                    )

                split = split_map.get(key)

                interim_label_path = (
                    interim_root / source_name / raw_split / f"{stem}.txt"
                )

                if not interim_label_path.is_file():
                    raise ValueError(
                        f"Intermediate label file {interim_label_path} does not exist"
                    )

                if stem in seen_stems:
                    raise ValueError(f"Duplicate stem {stem}")

                seen_stems.add(stem)

                plan_item = PlanItem(
                    split=split,
                    stem=stem,
                    image_path=image_path,
                    label_path=interim_label_path,
                )
                items.append(plan_item)

    if n_unlabelled > 0:
        warnings.warn(
            f"Skipped {n_unlabelled} unlabelled images",
            stacklevel=2,
        )

    return items


SPLITS = ("train", "val", "test")


def materialize_dataset(
    items: list[PlanItem],
    out_dir: Path,
    class_names: list[str],
) -> dict[str, int]:
    if out_dir.exists() or out_dir.is_symlink():
        raise FileExistsError(f"Output directory {out_dir} already exists")

    for folder_name in ("images", "labels"):
        for split in SPLITS:
            output_path = out_dir / folder_name / split
            output_path.mkdir(parents=True, exist_ok=True)

    counts = {
        "train": 0,
        "val": 0,
        "test": 0,
    }

    for item in items:
        image_extension = item.image_path.suffix

        image_filename = f"{item.stem}{image_extension}"
        image_destination = out_dir / "images" / item.split / image_filename

        image_destination.symlink_to(item.image_path.resolve())

        label_filename = f"{item.stem}.txt"
        label_destination = out_dir / "labels" / item.split / label_filename

        shutil.copyfile(item.label_path, label_destination)

        counts[item.split] += 1

    write_data_yaml(out_dir, class_names)

    return counts


def write_data_yaml(
    out_dir: Path,
    class_names: list[str],
) -> None:
    absolute_path = out_dir.resolve().as_posix()

    data = {
        "path": absolute_path,
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(class_names),
        "names": class_names,
    }

    yaml_path = out_dir / "data.yaml"
    with open(yaml_path, mode="w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)
