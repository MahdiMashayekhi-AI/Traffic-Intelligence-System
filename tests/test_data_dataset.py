from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
import yaml

from traffic_intelligence_system.data.dataset import (
    PlanItem,
    materialize_dataset,
    plan_dataset,
    write_data_yaml,
)

CLASSES = ["car", "van", "bus", "others", "person"]
SPLITS = ("train", "val", "test")
UA1 = "MVI_1_frame000001_jpg.rf.a"
UA2 = "MVI_2_frame000001_jpg.rf.b"
UA9 = "MVI_9_frame000001_jpg.rf.c"


def put(path: Path, content: bytes = b"") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


@pytest.fixture
def dataset_fixture(tmp_path):
    raw = tmp_path / "raw"
    interim = tmp_path / "interim"
    cfg = {
        "sources": {
            "ua_detrac": {
                "layout": "split-first",
                "prefix": "ua",
                "splits": ["train", "test"],
            },
            "citypersons": {
                "layout": "type-first",
                "prefix": "city",
                "splits": ["train", "val"],
            },
        }
    }
    split_map = {
        ("ua_detrac", "MVI_1"): "train",
        ("ua_detrac", "MVI_2"): "val",
        ("ua_detrac", "MVI_9"): "test",
        ("citypersons", "aachen"): "train",
        ("citypersons", "frankfurt"): "test",
    }
    expected = {}
    for raw_split, name, split in [
        ("train", UA1, "train"),
        ("train", UA2, "val"),
        ("test", UA9, "test"),
    ]:
        image = put(raw / "ua_detrac" / raw_split / "images" / f"{name}.jpg")
        content = b"0 0.5 0.5 0.2 0.2\n" if name != UA2 else b""
        put(raw / "ua_detrac" / raw_split / "labels" / f"{name}.txt", content)
        stem = f"ua__{name}"
        label = put(interim / "ua_detrac" / raw_split / f"{stem}.txt", content)
        expected[stem] = (split, image, label)
    for raw_split, city, split in [
        ("train", "aachen", "train"),
        ("val", "frankfurt", "test"),
    ]:
        image = put(raw / "citypersons" / "images" / raw_split / city / "x.png")
        content = b"4 0.5 0.5 0.2 0.2\n"
        put(raw / "citypersons" / "labels" / raw_split / city / "x.txt", content)
        stem = f"city__{city}__x"
        label = put(interim / "citypersons" / raw_split / f"{stem}.txt", content)
        expected[stem] = (split, image, label)
    return cfg, raw, interim, split_map, expected


def test_plan_item_frozen(tmp_path):
    item = PlanItem("train", "sample", tmp_path / "x.jpg", tmp_path / "x.txt")
    with pytest.raises(FrozenInstanceError):
        item.split = "test"


def test_plan_dataset_count(dataset_fixture):
    cfg, raw, interim, split_map, expected = dataset_fixture
    items = plan_dataset(cfg, raw, interim, split_map)
    assert len(items) == len(expected) == 5
    assert all(isinstance(item, PlanItem) for item in items)


def test_plan_dataset_stems(dataset_fixture):
    cfg, raw, interim, split_map, expected = dataset_fixture
    assert {item.stem for item in plan_dataset(cfg, raw, interim, split_map)} == set(
        expected
    )


def test_plan_dataset_split_and_paths(dataset_fixture):
    cfg, raw, interim, split_map, expected = dataset_fixture
    for item in plan_dataset(cfg, raw, interim, split_map):
        split, image, label = expected[item.stem]
        assert item.split == split
        assert item.image_path.resolve() == image.resolve()
        assert item.label_path.resolve() == label.resolve()


def test_plan_dataset_missing_group(dataset_fixture):
    cfg, raw, interim, split_map, _ = dataset_fixture
    del split_map[("ua_detrac", "MVI_2")]
    with pytest.raises(ValueError):
        plan_dataset(cfg, raw, interim, split_map)


def test_plan_dataset_missing_interim_label(dataset_fixture):
    cfg, raw, interim, split_map, expected = dataset_fixture
    expected[f"ua__{UA2}"][2].unlink()
    with pytest.raises(ValueError):
        plan_dataset(cfg, raw, interim, split_map)


def test_plan_dataset_duplicate_stem(dataset_fixture):
    cfg, raw, interim, split_map, _ = dataset_fixture
    content = b"0 0.5 0.5 0.2 0.2\n"
    put(raw / "ua_detrac" / "test" / "images" / f"{UA1}.jpg")
    put(raw / "ua_detrac" / "test" / "labels" / f"{UA1}.txt", content)
    put(interim / "ua_detrac" / "test" / f"ua__{UA1}.txt", content)
    with pytest.raises(ValueError):
        plan_dataset(cfg, raw, interim, split_map)


def test_plan_dataset_skips_unlabelled_image(dataset_fixture):
    cfg, raw, interim, split_map, expected = dataset_fixture
    put(raw / "ua_detrac" / "train" / "images" / "MVI_1_frame000002.jpg")
    items = plan_dataset(cfg, raw, interim, split_map)
    assert len(items) == len(expected)


def test_plan_dataset_does_not_write_files(dataset_fixture, tmp_path):
    cfg, raw, interim, split_map, _ = dataset_fixture
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    dirs_before = {p for p in tmp_path.rglob("*") if p.is_dir()}
    plan_dataset(cfg, raw, interim, split_map)
    after = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert before == after
    assert dirs_before == {p for p in tmp_path.rglob("*") if p.is_dir()}


def test_write_data_yaml(tmp_path):
    out = tmp_path / "traffic_v1"
    out.mkdir()
    write_data_yaml(out, CLASSES)
    data = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
    assert data == {
        "path": out.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 5,
        "names": CLASSES,
    }


@pytest.fixture
def symlinks_allowed(tmp_path):
    target = put(tmp_path / "probe_target.txt")
    link = tmp_path / "probe_link.txt"
    try:
        link.symlink_to(target.resolve())
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks not permitted: {exc}")
    link.unlink()


@pytest.fixture
def sample_items(tmp_path):
    items = []
    for split, stem, suffix, content in [
        ("train", "ua__x", ".jpg", b"0 0.5 0.5 0.2 0.2\n"),
        ("train", "city__aachen__x", ".png", b"4 0.5 0.5 0.2 0.2\n"),
        ("test", "ua__y", ".jpg", b""),
    ]:
        image = put(tmp_path / "raw" / f"{stem}{suffix}", b"image")
        label = put(tmp_path / "interim" / f"{stem}.txt", content)
        items.append(PlanItem(split, stem, image, label))
    return items


def test_materialize_dataset_all_dirs(tmp_path, sample_items, symlinks_allowed):
    out = tmp_path / "traffic_v1"
    materialize_dataset(sample_items, out, CLASSES)
    for split in SPLITS:
        assert (out / "images" / split).is_dir()
        assert (out / "labels" / split).is_dir()


def test_materialize_dataset_symlinks_and_labels(
    tmp_path, sample_items, symlinks_allowed
):
    out = tmp_path / "traffic_v1"
    materialize_dataset(sample_items, out, CLASSES)
    for item in sample_items:
        image = out / "images" / item.split / f"{item.stem}{item.image_path.suffix}"
        label = out / "labels" / item.split / f"{item.stem}.txt"
        assert image.is_symlink()
        assert image.readlink().is_absolute()
        assert image.resolve() == item.image_path.resolve()
        assert image.read_bytes() == item.image_path.read_bytes()
        assert label.is_file() and not label.is_symlink()
        assert label.read_bytes() == item.label_path.read_bytes()


def test_materialize_dataset_counts(tmp_path, sample_items, symlinks_allowed):
    out = tmp_path / "traffic_v1"
    counts = materialize_dataset(sample_items, out, CLASSES)
    assert counts == {"train": 2, "val": 0, "test": 1}
    for split, count in counts.items():
        assert len(list((out / "images" / split).iterdir())) == count
        assert len(list((out / "labels" / split).iterdir())) == count


def test_materialize_dataset_writes_yaml(tmp_path, sample_items, symlinks_allowed):
    out = tmp_path / "traffic_v1"
    materialize_dataset(sample_items, out, CLASSES)
    data = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
    assert data["names"] == CLASSES
    assert data["nc"] == 5
    assert data["path"] == out.resolve().as_posix()


def test_materialize_dataset_existing_dir(tmp_path, sample_items):
    out = tmp_path / "traffic_v1"
    out.mkdir()
    sentinel = put(out / "keep.txt", b"do not overwrite")
    with pytest.raises(FileExistsError):
        materialize_dataset(sample_items, out, CLASSES)
    assert sentinel.read_bytes() == b"do not overwrite"
    assert list(out.iterdir()) == [sentinel]
