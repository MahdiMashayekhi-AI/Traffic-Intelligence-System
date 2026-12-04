from pathlib import Path

from yaml import safe_load

ALLOWED_LAYOUTS = {"split-first", "type-first"}
REQUIRED_SOURCE_KEYS = ("layout", "splits", "prefix", "class_map")


def load_data_config(path: Path | str) -> dict:
    with open(path, mode="r", encoding="utf-8") as f:
        data = safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Invalid data config file: {path}")

    for top_key in ("classes", "paths", "sources"):
        if top_key not in data:
            raise ValueError(f"Missing '{top_key}' key in data config file: {path}")

    classes = data["classes"]
    if not isinstance(classes, list) or not classes:
        raise ValueError(f"'classes' must be a non-empty list in {path}")

    sources = data["sources"]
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

    return data
