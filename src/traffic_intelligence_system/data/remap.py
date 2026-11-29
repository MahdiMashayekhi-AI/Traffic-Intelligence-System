from collections import Counter
from pathlib import Path


def remap_label_line(line: str, class_map: dict[int, int]) -> tuple[str, int]:
    class_id, *tokens = line.split(maxsplit=1)

    if len(tokens) != 1:
        raise ValueError(f"Invalid label line: {line.strip()}")

    try:
        class_id = int(class_id)
    except ValueError:
        raise ValueError(f"Invalid class id: {class_id}") from None

    if class_id not in class_map:
        raise ValueError(f"Unknown class id {class_id}") from None

    new_class_id = class_map[class_id]

    return f"{new_class_id} {' '.join(tokens)}", new_class_id


def remap_label_file(src: Path, des: Path, class_map: dict[int, int]) -> Counter:
    with open(src, mode="r", encoding="utf-8") as f:
        lines = f.readlines()

    counts = Counter()

    des.parent.mkdir(parents=True, exist_ok=True)
    with open(des, mode="w", encoding="utf-8", newline="\n") as f:
        for i, line in enumerate(lines, start=1):
            if line.strip() == "":
                continue

            try:
                line, class_id = remap_label_line(line, class_map)
            except ValueError as e:
                raise ValueError(f"{src.name} in line {i} -> {e} ") from e

            counts[class_id] += 1
            f.write(line)

    return counts


def apply_map_to_counts(
    counts: dict[int, int], class_map: dict[int, int]
) -> dict[int, int]:
    new_counts: dict[int, int] = {}

    for class_id, count in counts.items():
        if class_id not in class_map:
            raise ValueError(f"Unknown class id {class_id}") from None

        new_id = class_map[class_id]
        new_counts[new_id] = new_counts.get(new_id, 0) + count

    return new_counts
