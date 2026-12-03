import argparse
import shutil
import sys
from pathlib import Path

from traffic_intelligence_system.data.config import load_data_config
from traffic_intelligence_system.data.interim import (
    convert_split,
    ensure_inside,
    verify_conservation,
)
from traffic_intelligence_system.data.yolo_io import get_split_dirs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create an interim dataset")

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data.yaml"),
        help="Path to the YAML file containing dataset configuration",
    )

    parser.add_argument(
        "--source",
        type=str,
        default="all",
        help="Source of the dataset to process; use 'all' to process all sources",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Whether to overwrite existing interim dataset files",
    )

    return parser.parse_args()


def select_source(config: dict, source: str) -> list[str]:
    if source == "all":
        return list(config["sources"].keys())
    else:
        if source not in config["sources"]:
            raise ValueError(f"Source {source} not found in configuration.")
        return [source]


def preflight_check(config: dict, sources: list[str], overwrite: bool) -> None:
    raw_dir = Path(config["paths"]["raw"]).resolve()
    interim_dir = Path(config["paths"]["interim"]).resolve()

    if raw_dir == interim_dir:
        raise ValueError(
            f"Raw directory {raw_dir} and interim directory {interim_dir} are the same."
        )

    if raw_dir.is_relative_to(interim_dir):
        raise ValueError(
            f"Raw directory {raw_dir} is inside interim directory {interim_dir}."
        )

    if interim_dir.is_relative_to(raw_dir):
        raise ValueError(
            f"Interim directory {interim_dir} is inside raw directory {raw_dir}."
        )

    for source_name in sources:
        splits = config["sources"][source_name]["splits"]

        for split in splits:
            output_dir = interim_dir / source_name / split

            if output_dir.is_symlink():
                raise ValueError(
                    f"Output directory {output_dir} is a symbolic link, "
                    "which is not allowed."
                )

            if interim_dir.is_symlink():
                raise ValueError(
                    f"Interim directory {interim_dir} is a symbolic link, "
                    "which is not allowed."
                )

            ensure_inside(output_dir, interim_dir)

            if output_dir.resolve() == interim_dir:
                raise ValueError(
                    f"Output directory {output_dir} cannot be the same as the "
                    "interim root "
                    f"{Path(config['paths']['interim'])}."
                )

            if output_dir.exists() and not overwrite:
                raise ValueError(
                    f"Output directory {output_dir} already exists "
                    "and overwrite is not enabled."
                )


def process_split(config: dict, source: str, split: str, overwrite: bool) -> bool:
    raw_root = Path(config["paths"]["raw"])
    interim_root = Path(config["paths"]["interim"])

    layout = config["sources"][source]["layout"]
    prefix = config["sources"][source]["prefix"]
    class_map = config["sources"][source]["class_map"]

    dataset_root = raw_root / source

    _, raw_labels_dir = get_split_dirs(dataset_root, split, layout)
    output_dir = interim_root / source / split

    if not raw_labels_dir.is_dir():
        print(
            f"Warning: Labels directory {raw_labels_dir} does not exist for "
            f"source '{source}' and split '{split}'. Skipping this split.",
            file=sys.stderr,
        )
        return True

    ensure_inside(output_dir, interim_root)

    if output_dir.exists() and not overwrite:
        raise ValueError(
            f"Output directory {output_dir} already exists and overwrite is not enabled."
        )

    if output_dir.exists() and overwrite:
        if not output_dir.is_dir():
            raise ValueError(f"Output path {output_dir} exists but is not a directory.")
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    converted_counts = convert_split(raw_labels_dir, output_dir, prefix, class_map)

    verification_messages = verify_conservation(raw_labels_dir, output_dir, class_map)
    if verification_messages:
        for message in verification_messages:
            print(f"Verification issue: {message}", file=sys.stderr)
        return False

    print(
        f"Processed source '{source}', split '{split}': "
        f"converted {sum(converted_counts.values())} boxes."
    )

    return True


def main() -> int:
    args = parse_args()

    try:
        config = load_data_config(args.config)
        sources = select_source(config, args.source)

        preflight_check(config, sources, args.overwrite)

        failed = False
        for source_name in sources:
            splits = config["sources"][source_name]["splits"]

            for split in splits:
                result = process_split(config, source_name, split, args.overwrite)

                if not result:
                    failed = True

        return 1 if failed else 0

    except (ValueError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
