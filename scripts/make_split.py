import argparse
import sys
from pathlib import Path

from traffic_intelligence_system.data.config import load_data_config
from traffic_intelligence_system.data.manifest import write_manifest
from traffic_intelligence_system.data.split import make_group_splits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a split on dataset")

    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"))

    return parser.parse_args()


def print_summary(
    rows: list[dict],
    class_names: list[str],
) -> None:
    print("\nDATASET SPLIT SUMMARY")
    print("=" * 100)

    print(
        f"{'Source':<14}"
        f"{'Split':<8}"
        f"{'Groups':>8}"
        f"{'Images':>10}" + "".join(f"{name:>10}" for name in class_names)
    )

    print("-" * 100)

    sources = {row["source"] for row in rows}

    for source in sorted(sources):
        for split in ("train", "val", "test"):
            filtered_rows = [
                row for row in rows if row["source"] == source and row["split"] == split
            ]

            n_groups = len(filtered_rows)
            n_images = sum(row["n_images"] for row in filtered_rows)

            class_counts = {}
            for class_name in class_names:
                class_counts[class_name] = sum(row[class_name] for row in filtered_rows)

            print(
                f"{source:<14}"
                f"{split:<8}"
                f"{n_groups:>8,}"
                f"{n_images:>10,}"
                + "".join(f"{class_counts[name]:>10,}" for name in class_names)
            )
            print("\n")


def main() -> int:
    args = parse_args()
    config = load_data_config(args.config)

    final_classes = config["classes"]
    interim_root = Path(config["paths"]["interim"])
    manifest_path = Path(config["split"]["manifest"])
    rare_priority = config["split"]["rare_class_priority"]
    seed = config["split"]["seed"]
    sources = config["sources"]

    all_rows = []
    for source_name, source_config in sources.items():
        print("-" * 60)
        print(f"Processing {source_name}...")
        print()

        source_rows = make_group_splits(
            source_name, source_config, interim_root, final_classes, rare_priority, seed
        )

        all_rows.extend(source_rows)

    write_manifest(all_rows, manifest_path, final_classes)
    print(f"Manifest saved to {manifest_path}")

    print_summary(all_rows, final_classes)

    return 0


if __name__ == "__main__":
    sys.exit(main())
