import argparse
import shutil
import sys
from pathlib import Path

from traffic_intelligence_system.data.config import load_data_config
from traffic_intelligence_system.data.dataset import materialize_dataset, plan_dataset
from traffic_intelligence_system.data.interim import ensure_inside
from traffic_intelligence_system.data.manifest import read_split_map


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="build dataset")

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data.yaml"),
        help="Path to the YAML file containing dataset configuration",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="overwrite the existing dataset",
    )

    return parser.parse_args()


def validate_output_path(
    out_dir: Path,
    processed_root: Path,
    raw_root: Path,
    interim_root: Path,
    manifest_path: Path,
    config_path: Path,
) -> None:
    for path in (out_dir, processed_root):
        if path.is_symlink() or path.is_junction():
            raise ValueError(f"Symlink or junction is not allowed: {path}")

    ensure_inside(out_dir, processed_root)

    destination = out_dir.resolve()
    if destination == processed_root.resolve():
        raise ValueError("Destination cannot be the processed root itself")

    for root in (raw_root, interim_root):
        protected = root.resolve()
        if destination.is_relative_to(protected) or protected.is_relative_to(destination):
            raise ValueError(f"Destination {destination} overlaps protected {protected}")

    if manifest_path.resolve().is_relative_to(destination):
        raise ValueError(
            f"Manifest path {manifest_path} overlaps destination {destination}"
        )

    if config_path.resolve().is_relative_to(destination):
        raise ValueError(f"Config path {config_path} overlaps destination {destination}")


def print_summary(counts: dict[str, int]) -> None:
    print("\nDataset summary")
    print(f"{'Split':<12} {'Images':>10}")
    for split, count in counts.items():
        print(f"{split:<12} {count:>10,}")
    print(f"{'Total':<12} {sum(counts.values()):>10,}")


def main() -> int:
    args = parse_args()

    config = load_data_config(args.config)

    dataset_name = config["dataset"]["name"]
    classes_name = config["classes"]

    raw_root = Path(config["paths"]["raw"])
    interim_root = Path(config["paths"]["interim"])
    processed_root = Path(config["paths"]["processed"])
    manifest_path = Path(config["split"]["manifest"])

    out_dir = processed_root / dataset_name

    validate_output_path(
        out_dir=out_dir,
        processed_root=processed_root,
        raw_root=raw_root,
        interim_root=interim_root,
        manifest_path=manifest_path,
        config_path=args.config,
    )

    if out_dir.exists() and not args.overwrite:
        print("overwrite option is disable. destination already exsist.")
        return 1

    split_map = read_split_map(manifest_path)

    items = plan_dataset(config, raw_root, interim_root, split_map)
    print(f"Planning completed: {len(items):,} items")

    if not items:
        raise ValueError("Dataset plan is empty. Nothing to build.")

    if out_dir.exists() and args.overwrite:
        validate_output_path(
            out_dir, processed_root, raw_root, interim_root, manifest_path, args.config
        )

        if not out_dir.is_dir():
            raise ValueError(f"Output path is not a directory: {out_dir}")

        shutil.rmtree(out_dir)

    counts = materialize_dataset(items, out_dir, classes_name)
    if sum(counts.values()) != len(items):
        raise ValueError("Dataset build count does not match planned items")

    print_summary(counts)

    print(f"Dataset saved to: {out_dir}")
    print("\nNext step: Validate the dataset.")
    print("Run: uv run --no-sync python scripts/validate_dataset.py")

    return 0


if __name__ == "__main__":
    sys.exit(main())
