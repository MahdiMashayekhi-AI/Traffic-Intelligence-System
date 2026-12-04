import argparse
import random
import sys
from pathlib import Path

from PIL import Image

from traffic_intelligence_system.data.config import load_data_config
from traffic_intelligence_system.data.naming import make_unique_stem, relative_stem
from traffic_intelligence_system.data.visualization import render_sample, save_sample_grid
from traffic_intelligence_system.data.yolo_io import (
    get_split_dirs,
    match_images_to_labels,
    read_label_file,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize samples from the dataset")

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data.yaml"),
        help="Path to the YAML file containing dataset configuration",
    )

    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Source of the dataset to visualize",
    )

    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="Dataset split to visualize (train, val, test)",
    )

    parser.add_argument(
        "--class-name",
        type=str,
        required=True,
        help="Class name to visualize",
    )

    parser.add_argument(
        "--n",
        type=int,
        default=6,
        help="Number of samples to visualize",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for reproducibility",
    )

    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output JPEG file for the visualized samples",
    )

    return parser.parse_args()


def validate_args(config: dict, args: argparse.Namespace) -> int:
    if args.source not in config["sources"]:
        raise ValueError(f"Source {args.source} not found in configuration.")

    splits = config["sources"][args.source]["splits"]
    if args.split not in splits:
        raise ValueError(f"Split {args.split} not found in source {args.source}.")

    class_names = config["classes"]

    if args.class_name not in class_names:
        raise ValueError(f"Class {args.class_name} not found in source {args.source}.")

    class_id = class_names.index(args.class_name)

    if args.n <= 0:
        raise ValueError(
            f"Number of samples to visualize must be greater than zero, got {args.n}."
        )

    if args.out.suffix.lower() not in [".jpg", ".jpeg"]:
        raise ValueError(
            f"Output file must have a .jpg or .jpeg extension, got {args.out.suffix}."
        )

    out_path = args.out.resolve()
    if out_path.is_relative_to(Path(config["paths"]["raw"]).resolve()):
        raise ValueError(f"Output path {out_path} is inside the raw data directory.")

    if out_path.is_relative_to(Path(config["paths"]["interim"]).resolve()):
        raise ValueError(f"Output path {out_path} is inside the interim data directory.")

    if args.out.is_symlink():
        raise ValueError(
            f"Output path {out_path} is a symbolic link, which is not allowed."
        )

    if args.out.exists() and not args.out.is_file():
        raise ValueError(f"Output path {out_path} exists and is not a file.")

    return class_id


def collect_samples(
    config: dict, source: str, split: str, class_id: int, n: int, seed: int
) -> list[Image.Image]:
    raw_root = Path(config["paths"]["raw"]).resolve()
    interim_root = Path(config["paths"]["interim"]).resolve()

    layout = config["sources"][source]["layout"]
    prefix = config["sources"][source]["prefix"]

    class_names = config["classes"]

    dataset_root = raw_root / source

    images_dir, labels_dir = get_split_dirs(dataset_root, split, layout)

    interim_labels_dir = interim_root / source / split

    if not images_dir.is_dir():
        raise ValueError(f"Images directory {images_dir} does not exist.")

    if not labels_dir.is_dir():
        raise ValueError(f"Labels directory {labels_dir} does not exist.")

    if not interim_labels_dir.is_dir():
        raise ValueError(f"Interim labels directory {interim_labels_dir} does not exist.")

    result = match_images_to_labels(images_dir, labels_dir)
    valid_pairs = sorted(result.pairs, key=lambda x: x[0].as_posix())

    random.Random(seed).shuffle(valid_pairs)

    samples: list[Image.Image] = []
    for image, label in valid_pairs:
        relative_label_stem = relative_stem(label, labels_dir)

        unique_stem = make_unique_stem(prefix, relative_label_stem)

        interim_label_path = interim_labels_dir / f"{unique_stem}.txt"

        if not interim_label_path.is_file():
            continue

        boxes, errors = read_label_file(interim_label_path)
        if errors:
            raise ValueError(f"Errors found in label file {interim_label_path}: {errors}")

        if not any(box.class_id == class_id for box in boxes):
            continue

        rendered_image = render_sample(image, interim_label_path, class_names)
        samples.append(rendered_image)

        if len(samples) >= n:
            break

    return samples


def main() -> int:
    args = parse_args()

    try:
        config = load_data_config(args.config)

        class_id = validate_args(config, args)

        samples = collect_samples(
            config, args.source, args.split, class_id, args.n, args.seed
        )

        if not samples:
            print(
                f"Warning: No samples found for class '{args.class_name}' "
                f"in source '{args.source}' and split '{args.split}'.",
                file=sys.stderr,
            )
            return 1

        if len(samples) < args.n:
            print(
                f"Warning: Only {len(samples)} samples found for class "
                f"'{args.class_name}' in source '{args.source}' and split "
                f"'{args.split}', which is less than the requested {args.n} samples.",
                file=sys.stderr,
            )

        save_sample_grid(samples, args.out)

        print(
            f"Successfully visualized {len(samples)} samples for class "
            f"'{args.class_name}' from source '{args.source}' and split '{args.split}'. "
            f"Output saved to {args.out}.",
            file=sys.stdout,
        )

        return 0

    except (ValueError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
