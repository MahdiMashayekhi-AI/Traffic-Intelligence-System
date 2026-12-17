"""Task 8: dataset invariants. All test files live under pytest's tmp_path."""

from pathlib import Path

import pytest

from traffic_intelligence_system.data.validation import (
    check_classes_present,
    check_conservation,
    check_group_isolation,
    check_label_values,
    check_pairing,
    check_symlinks,
    check_unique_stems,
    validate_dataset,
)

SPLITS = ("train", "val", "test")
PREFIXES = {"ua": "ua_detrac", "city": "citypersons"}
N_CLASSES = 5


def label_text(*ids: int) -> str:
    return "".join(f"{cid} 0.5 0.5 0.2 0.2\n" for cid in ids)


def put(path: Path, content: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


@pytest.fixture
def healthy(tmp_path):
    dataset = tmp_path / "processed" / "traffic_v1"
    interim_dirs = [tmp_path / "interim" / s for s in ("ua", "city")]
    split_map = {}
    for i, (split, city) in enumerate(zip(SPLITS, ("aachen", "bochum", "frankfurt")), 1):
        group = f"MVI_{i}"
        ua_stem = f"ua__{group}_frame000001_jpg.rf.a"
        city_stem = f"city__{city}__x"
        split_map[("ua_detrac", group)] = split
        split_map[("citypersons", city)] = split
        for stem, suffix, content, interim in (
            (ua_stem, ".jpg", label_text(0, 1, 2, 3), interim_dirs[0]),
            (city_stem, ".png", label_text(4), interim_dirs[1]),
        ):
            put(dataset / "images" / split / f"{stem}{suffix}")
            put(dataset / "labels" / split / f"{stem}.txt", content)
            put(interim / f"{stem}.txt", content)
    return dataset, split_map, interim_dirs


def run_all(healthy):
    dataset, split_map, interim_dirs = healthy
    return validate_dataset(dataset, split_map, PREFIXES, interim_dirs, N_CLASSES)


def message(problems):
    assert isinstance(problems, list)
    assert all(isinstance(p, str) for p in problems)
    return "\n".join(problems).lower()


def test_validate_dataset_healthy(healthy):
    assert run_all(healthy) == []


def test_check_group_isolation_healthy(healthy):
    dataset, split_map, _ = healthy

    assert (
        check_group_isolation(
            dataset,
            split_map,
            PREFIXES,
        )
        == []
    )


def test_check_group_isolation_shared_group(healthy):
    dataset, split_map, _ = healthy
    put(dataset / "images/val/ua__MVI_1_frame000002.jpg")
    text = message(check_group_isolation(dataset, split_map, PREFIXES))
    assert "mvi_1" in text and "train" in text and "val" in text


def test_check_group_isolation_manifest_mismatch(healthy):
    dataset, split_map, _ = healthy
    split_map[("ua_detrac", "MVI_1")] = "test"
    text = message(check_group_isolation(dataset, split_map, PREFIXES))
    assert "mvi_1" in text and "train" in text and "test" in text


def test_check_group_isolation_missing_manifest_group(healthy):
    dataset, split_map, _ = healthy
    del split_map[("ua_detrac", "MVI_1")]
    assert "mvi_1" in message(check_group_isolation(dataset, split_map, PREFIXES))


def test_check_group_isolation_unknown_prefix(healthy):
    dataset, split_map, _ = healthy
    put(dataset / "images/train/unknown__MVI_1_frame000003.jpg")
    assert "unknown" in message(check_group_isolation(dataset, split_map, PREFIXES))


def test_check_classes_present_missing(healthy):
    dataset, _, _ = healthy
    put(dataset / "labels/val/ua__MVI_2_frame000001_jpg.rf.a.txt", label_text(0, 1, 2))
    text = message(check_classes_present(dataset, N_CLASSES))
    assert "val" in text and "missing" in text and "3" in text


def test_check_conservation_removed_box(healthy):
    dataset, _, interim = healthy
    put(dataset / "labels/train/ua__MVI_1_frame000001_jpg.rf.a.txt", label_text(0, 1, 2))
    text = message(check_conservation(dataset, interim))
    assert "3" in text and "interim" in text and "processed" in text


def test_check_conservation_extra_class(healthy):
    dataset, _, interim = healthy
    put(
        dataset / "labels/train/ua__MVI_1_frame000001_jpg.rf.a.txt",
        label_text(0, 1, 2, 3, 9),
    )
    assert "9" in message(check_conservation(dataset, interim))


def test_check_pairing_image_without_label(healthy):
    dataset, _, _ = healthy
    put(dataset / "images/train/ua__MVI_1_frame000002.jpg")
    text = message(check_pairing(dataset))
    assert "train" in text and "image" in text and "label" in text


def test_check_pairing_label_without_image(healthy):
    dataset, _, _ = healthy
    put(dataset / "labels/val/ua__MVI_2_frame000002.txt", label_text(0))
    text = message(check_pairing(dataset))
    assert "val" in text and "label" in text and "image" in text


def test_check_unique_stems_cross_split(healthy):
    dataset, _, _ = healthy
    stem = "ua__MVI_1_frame000001_jpg.rf.a"
    put(dataset / "images/val" / f"{stem}.png")
    text = message(check_unique_stems(dataset))
    assert stem.lower() in text and "train" in text and "val" in text


def test_check_symlinks_broken(healthy):
    dataset, _, _ = healthy
    link = dataset / "images/val/ua__MVI_2_frame000003.jpg"
    try:
        link.symlink_to(dataset / "not_existing.jpg")
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Cannot create test symlink: {exc}")
    text = message(check_symlinks(dataset))
    assert "broken" in text and link.name.lower() in text


def test_check_label_values_out_of_range(healthy):
    dataset, _, _ = healthy
    put(dataset / "labels/test/ua__MVI_3_frame000001_jpg.rf.a.txt", label_text(9))
    text = message(check_label_values(dataset, N_CLASSES))
    assert "test" in text and "9" in text


def test_check_label_values_invalid_line(healthy):
    dataset, _, _ = healthy
    put(dataset / "labels/val/ua__MVI_2_frame000001_jpg.rf.a.txt", "not a yolo label\n")
    text = message(check_label_values(dataset, N_CLASSES))
    assert "val" in text and "invalid" in text


def test_validate_dataset_collects_two_violations(healthy):
    dataset, _, _ = healthy
    put(dataset / "images/train/ua__MVI_1_frame000002.jpg")
    put(dataset / "labels/val/ua__MVI_2_frame000001_jpg.rf.a.txt", label_text(0, 1, 2))
    problems = run_all(healthy)
    assert len(problems) >= 2
    assert any("train" in p.lower() and "label" in p.lower() for p in problems)
    assert any("val" in p.lower() and "missing" in p.lower() for p in problems)


def test_validate_dataset_missing_split_dirs(healthy):
    dataset, _, _ = healthy
    # Rename both empty-after-removal split directories out of their expected locations.
    (dataset / "images/test").rename(dataset / "images/test_backup")
    (dataset / "labels/test").rename(dataset / "labels/test_backup")
    assert run_all(healthy)
