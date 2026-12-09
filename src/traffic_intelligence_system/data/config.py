import re
from pathlib import Path

from yaml import safe_load

ALLOWED_LAYOUTS = {"split-first", "type-first"}
REQUIRED_SOURCE_KEYS = ("layout", "splits", "prefix", "class_map")


def load_data_config(path: Path | str) -> dict:
    with open(path, mode="r", encoding="utf-8") as f:
        config = safe_load(f)

    if not isinstance(config, dict):
        raise ValueError(f"Invalid config file: {path}")

    for top_key in ("classes", "paths", "sources"):
        if top_key not in config:
            raise ValueError(f"Missing '{top_key}' key in config file: {path}")

    classes = config["classes"]
    if not isinstance(classes, list) or not classes:
        raise ValueError(f"'classes' must be a non-empty list in {path}")

    for class_name in classes:
        if not isinstance(class_name, str):
            raise ValueError(f"'classes' must be a list of strings in {path}")

        if class_name == "":
            raise ValueError(f"'classes' must be a list of strings in {path}")

    if len(set(classes)) != len(classes):
        raise ValueError(f"'classes' must be a list of unique strings in {path}")

    sources = config["sources"]
    if not isinstance(sources, dict) or not sources:
        raise ValueError(f"'sources' must be a non-empty mapping in {path}")

    num_classes = len(classes)
    seen_prefixes: dict[str, str] = {}

    for source_name, source_config in sources.items():
        if not isinstance(source_config, dict):
            raise ValueError(f"Source '{source_name}' must be a mapping in {path}")

        for key in REQUIRED_SOURCE_KEYS:
            if key not in source_config:
                raise ValueError(
                    f"Missing '{key}' key in source '{source_name}' of {path}"
                )

        layout = source_config["layout"]
        if layout not in ALLOWED_LAYOUTS:
            raise ValueError(
                f"Invalid layout {layout!r} for source '{source_name}' "
                f"of {path}; allowed: {sorted(ALLOWED_LAYOUTS)}"
            )

        prefix = source_config["prefix"]
        if not isinstance(prefix, str) or prefix.strip() == "":
            raise ValueError(
                f"Invalid prefix {prefix!r} in source '{source_name}' of {path}"
            )
        if prefix in seen_prefixes:
            raise ValueError(
                f"Duplicate prefix {prefix!r} used by sources "
                f"'{seen_prefixes[prefix]}' and '{source_name}' of {path}"
            )
        seen_prefixes[prefix] = source_name

        splits = source_config["splits"]
        if (
            not isinstance(splits, list)
            or not splits
            or not all(isinstance(s, str) and s for s in splits)
        ):
            raise ValueError(
                f"'splits' in source '{source_name}' must be a non-empty "
                f"list of strings in {path}"
            )

        class_map = source_config["class_map"]
        if not isinstance(class_map, dict):
            raise ValueError(
                f"'class_map' in source '{source_name}' must be a mapping in {path}"
            )

        normalized_class_map: dict[int, int] = {}
        for raw_key, value in class_map.items():
            if isinstance(raw_key, bool):
                raise ValueError(
                    f"Class map key {raw_key!r} in source '{source_name}' "
                    f"must be an integer, not a bool"
                )
            try:
                new_key = int(raw_key)
            except (ValueError, TypeError):
                raise ValueError(
                    f"Class map key {raw_key!r} in source '{source_name}' "
                    f"is not an integer"
                ) from None

            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(
                    f"Class map value {value!r} for key {raw_key!r} "
                    f"in source '{source_name}' must be an integer"
                )
            if not (0 <= value < num_classes):
                raise ValueError(
                    f"Class map value {value} for key {raw_key!r} in source "
                    f"'{source_name}' is out of range [0, {num_classes - 1}]"
                )

            if new_key in normalized_class_map:
                raise ValueError(
                    f"Class map key {new_key} appears multiple times "
                    f"(after int conversion) in source '{source_name}'"
                )
            normalized_class_map[new_key] = value

        source_config["class_map"] = normalized_class_map

    validate_split_config(config)

    return config


def validate_split_config(config: dict) -> None:
    if "split" not in config:
        raise ValueError("Missing 'split' key in config.")

    if "dataset" not in config:
        raise ValueError("Missing 'dataset' key in config.")

    split = config.get("split")
    dataset = config.get("dataset")

    if not isinstance(split, dict):
        raise ValueError("'split' must be a mapping.")

    if not isinstance(dataset, dict):
        raise ValueError("'dataset' must be a mapping.")

    if type(split.get("seed")) is not int:
        raise ValueError("Seed must be an integer.")

    if not isinstance(split.get("manifest"), str) or not split.get("manifest").strip():
        raise ValueError("Manifest must be a non-empty string.")

    class_name = config.get("classes")

    rare_class_priority = split.get("rare_class_priority")

    if not isinstance(rare_class_priority, list) or not rare_class_priority:
        raise ValueError("rare_class_priority must be a non-empty list.")

    for rare_concept in rare_class_priority:
        if not isinstance(rare_concept, str) or not rare_concept.strip():
            raise ValueError("rare_class_priority must be a list of non-empty strings.")

    if sorted(class_name) != sorted(rare_class_priority):
        raise ValueError(
            "rare_class_priority must be a permutation of the final class list."
        )

    dataset_name = dataset.get("name")
    if not isinstance(dataset_name, str) or not dataset_name.strip():
        raise ValueError("Dataset name must be a non-empty string.")

    if not re.fullmatch(r"[a-zA-Z0-9_-]+", dataset_name):
        raise ValueError(
            "Dataset name must be a valid string containing only letters, numbers, "
            "underscores, and hyphens."
        )

    for source_name, source_config in config["sources"].items():
        if (
            not isinstance(source_config.get("split_policy"), dict)
            or len(source_config.get("split_policy")) <= 0
        ):
            raise ValueError(
                f"Source '{source_name}' must have a valid 'split_policy' value."
            )

        splits = source_config.get("splits")
        split_policy = source_config.get("split_policy")

        if split_policy.get("train_from") not in splits:
            raise ValueError(
                f"Source '{source_name}' must have a valid 'train_from' value."
            )

        if split_policy.get("test_from") not in splits:
            raise ValueError(
                f"Source '{source_name}' must have a valid 'test_from' value."
            )

        if split_policy.get("train_from") == split_policy.get("test_from"):
            raise ValueError(
                f"Source '{source_name}' has the same 'train_from' "
                "and 'test_from' values."
            )

        if (
            type(split_policy.get("val_n_splits")) is not int
            or split_policy["val_n_splits"] < 2
        ):
            raise ValueError(
                f"Source '{source_name}' has an invalid 'val_n_splits' value. "
                "It must be an integer >= 2."
            )
