"""Task 3: group-aware split contracts. All labels are synthetic."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.model_selection import StratifiedGroupKFold

from traffic_intelligence_system.data.split import (
    choose_val_groups,
    make_group_splits,
    rarest_class,
)

CLASSES = ["car", "van", "bus", "others", "person"]
PRIORITY_NAMES = ["others", "bus", "van", "person", "car"]
PRIORITY_IDS = [3, 2, 1, 4, 0]


@pytest.mark.parametrize(
    ("class_ids", "expected"),
    [
        ([0, 0, 1], 1),
        ([0, 3, 2], 3),
        ([4], 4),
        ([0], 0),
        ([], -1),
        ([99], -1),
        ([0, 0, 0, 3], 3),
    ],
)
def test_rarest_class(class_ids: list[int], expected: int) -> None:
    assert rarest_class(class_ids, PRIORITY_IDS) == expected


def test_rarest_class_respects_supplied_priority() -> None:
    assert rarest_class([0, 3], [0, 3]) == 0


@pytest.fixture
def grouped_samples() -> tuple[list[str], list[int]]:
    groups = [f"G{i}" for i in range(10) for _ in range(5)]
    labels = [0, 1, 3, 0, 1] * 10
    return groups, labels


def test_choose_val_groups_returns_known_groups(grouped_samples) -> None:
    groups, labels = grouped_samples
    result = choose_val_groups(groups, labels, 5, 42)
    assert isinstance(result, set)
    assert result
    assert result < set(groups)
    assert 1 <= len(result) <= 3


def test_choose_val_groups_is_reproducible(grouped_samples) -> None:
    groups, labels = grouped_samples
    assert choose_val_groups(groups, labels, 5, 42) == choose_val_groups(
        groups, labels, 5, 42
    )


def test_choose_val_groups_uses_first_stratified_group_fold(grouped_samples) -> None:
    groups, labels = grouped_samples
    # Compare against the library in this environment, not hardcoded group IDs.
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(splitter.split(np.zeros(len(labels)), labels, groups))
    selected = choose_val_groups(groups, labels, 5, 42)
    assert selected == {groups[i] for i in val_idx}
    assert selected.isdisjoint({groups[i] for i in train_idx})
    assert {i for i, group in enumerate(groups) if group in selected} == set(val_idx)


@pytest.mark.parametrize(
    ("groups", "labels", "n_splits"),
    [
        (["A", "B"], [0], 2),
        (["A", "B"], [0, 1], 1),
        (["A", "A", "B", "B"], [0, 1, 0, 1], 3),
        ([], [], 2),
    ],
)
def test_choose_val_groups_rejects_invalid_input(groups, labels, n_splits) -> None:
    with pytest.raises(ValueError):
        choose_val_groups(groups, labels, n_splits, 42)


def _write_label(path: Path, ids: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{cid} 0.5 0.5 0.2 0.2\n" for cid in ids), encoding="utf-8")


@pytest.fixture
def interim(tmp_path: Path) -> Path:
    root = tmp_path / "interim"
    samples = {
        "train/ua__MVI_1_frame000001.txt": [0, 0, 1],
        "train/ua__MVI_1_frame000002.txt": [],
        "train/ua__MVI_2_frame000001.txt": [0, 1],
        "train/ua__MVI_2_frame000002.txt": [],
        "train/ua__MVI_3_frame000001.txt": [0, 2, 3],
        "train/ua__MVI_3_frame000002.txt": [3],
        "test/ua__MVI_9_frame000001.txt": [0, 4],
    }
    for name, ids in samples.items():
        _write_label(root / "ua_detrac" / name, ids)
    return root


def _make_rows(interim: Path) -> list[dict]:
    cfg = {
        "prefix": "ua",
        "split_policy": {
            "train_from": "train",
            "test_from": "test",
            "val_n_splits": 2,
        },
    }
    return make_group_splits("ua_detrac", cfg, interim, CLASSES, PRIORITY_NAMES, 42)


def test_make_group_splits_preserves_raw_test(interim: Path) -> None:
    rows = _make_rows(interim)
    test_rows = [r for r in rows if r["split"] == "test"]
    assert len(test_rows) == 1
    assert test_rows[0]["group_id"] == "MVI_9"
    assert test_rows[0]["raw_split"] == "test"


def test_make_group_splits_assigns_whole_training_groups(interim: Path) -> None:
    rows = _make_rows(interim)
    train_pool = [r for r in rows if r["raw_split"] == "train"]
    assert len(train_pool) == 3
    assert {r["group_id"] for r in train_pool} == {"MVI_1", "MVI_2", "MVI_3"}
    assert {r["split"] for r in train_pool} == {"train", "val"}
    assert all(r["n_images"] == 2 for r in train_pool)


def test_make_group_splits_counts_every_label_file(interim: Path) -> None:
    rows = _make_rows(interim)
    assert sum(r["n_images"] for r in rows) == len(list(interim.rglob("*.txt"))) == 7


def test_make_group_splits_counts_boxes_per_class(interim: Path) -> None:
    rows = _make_rows(interim)
    # Count from the actual fixture files, independently of split.py.
    expected = dict.fromkeys(CLASSES, 0)
    for label in interim.rglob("*.txt"):
        for line in label.read_text(encoding="utf-8").splitlines():
            if line.strip():
                expected[CLASSES[int(line.split()[0])]] += 1
    assert {c: sum(row[c] for row in rows) for c in CLASSES} == expected


def test_make_group_splits_row_schema_and_per_group_counts(interim: Path) -> None:
    rows = _make_rows(interim)
    keys = {"source", "group_id", "raw_split", "split", "n_images", *CLASSES}
    assert all(set(row) == keys for row in rows)
    assert all(row["source"] == "ua_detrac" for row in rows)
    assert len(rows) == len({row["group_id"] for row in rows}) == 4
    group = next(row for row in rows if row["group_id"] == "MVI_1")
    assert group["n_images"] == 2
    assert [group[c] for c in CLASSES] == [2, 1, 0, 0, 0]


def test_make_group_splits_rejects_raw_group_leakage(interim: Path) -> None:
    _write_label(interim / "ua_detrac/test/ua__MVI_1_frame000099.txt", [0])
    with pytest.raises(ValueError):
        _make_rows(interim)


def test_make_group_splits_rejects_invalid_label(interim: Path) -> None:
    (interim / "ua_detrac/train/ua__MVI_1_frame000001.txt").write_text(
        "not a valid YOLO label\n", encoding="utf-8"
    )
    with pytest.raises(ValueError):
        _make_rows(interim)


def test_make_group_splits_is_reproducible(interim: Path) -> None:
    assert _make_rows(interim) == _make_rows(interim)


def test_make_group_splits_orders_rows(interim: Path) -> None:
    rows = _make_rows(interim)
    order = {"train": 0, "val": 1, "test": 2}
    keys = [(order[row["split"]], row["group_id"]) for row in rows]
    assert keys == sorted(keys)


def test_make_group_splits_citypersons_uses_official_val_as_test(tmp_path: Path) -> None:
    root = tmp_path / "interim"
    for city in ("aachen", "bochum", "bremen"):
        for i in range(2):
            _write_label(root / f"citypersons/train/city__{city}__image{i}.txt", [4])
    _write_label(root / "citypersons/val/city__frankfurt__image0.txt", [4])
    cfg = {
        "prefix": "city",
        "split_policy": {
            "train_from": "train",
            "test_from": "val",
            "val_n_splits": 2,
        },
    }
    rows = make_group_splits("citypersons", cfg, root, CLASSES, PRIORITY_NAMES, 42)
    test_rows = [r for r in rows if r["split"] == "test"]
    assert len(test_rows) == 1
    assert test_rows[0]["group_id"] == "frankfurt"
    assert test_rows[0]["raw_split"] == "val"
    assert sum(row["n_images"] for row in rows) == 7
    assert sum(row["person"] for row in rows) == 7
