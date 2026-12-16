import argparse
import sys
from pathlib import Path

from traffic_intelligence_system.data.config import load_data_config
from traffic_intelligence_system.data.manifest import read_split_map
from traffic_intelligence_system.data.validation import validate_dataset


def args_parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate dataset")

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data.yaml"),
        help="Path to config file",
    )

    return parser.parse_args()


def main() -> int:
    args = args_parse()

    config = load_data_config(args.config)

    manifest_path = Path(config["split"]["manifest"])
    split_map = read_split_map(manifest_path)

    dataset_dir = Path(config["paths"]["processed"]) / config["dataset"]["name"]

    prefix_to_source = {
        source_config["prefix"]: source_name
        for source_name, source_config in config["sources"].items()
    }
    interim_root = Path(config["paths"]["interim"])
    interim_dirs = [
        interim_root / source_name / split
        for source_name, source_config in config["sources"].items()
        for split in source_config["splits"]
    ]
    n_classes = len(config["classes"])

    problems = validate_dataset(
        dataset_dir, split_map, prefix_to_source, interim_dirs, n_classes
    )
    if problems:
        for problem in problems:
            print(problem)
        return 1

    print("OK: 7 checks passed")

    return 0


if __name__ == "__main__":
    sys.exit(main())
