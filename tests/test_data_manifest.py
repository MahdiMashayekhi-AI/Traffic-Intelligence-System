"""Task 4: manifest CSV tests; all files are synthetic and temporary."""

import csv
from pathlib import Path

import pytest

from traffic_intelligence_system.data.manifest import read_split_map, write_manifest

CLASSES = ["car", "van", "bus", "others", "person"]
FIELDS = ["source", "group_id", "raw_split", "split", "n_images", *CLASSES]


@pytest.fixture
def rows() -> list[dict]:
    return [
        {
            "source": "ua_detrac",
            "group_id": "MVI_1",
            "raw_split": "train",
            "split": "train",
            "n_images": 2,
            "car": 3,
            "van": 1,
            "bus": 0,
            "others": 1,
            "person": 0,
        },
        {
            "source": "ua_detrac",
            "group_id": "MVI_2",
            "raw_split": "train",
            "split": "val",
            "n_images": 1,
            "car": 1,
            "van": 0,
            "bus": 1,
            "others": 0,
            "person": 0,
        },
        {
            "source": "citypersons",
            "group_id": "frankfurt",
            "raw_split": "val",
            "split": "test",
            "n_images": 3,
            "car": 0,
            "van": 0,
            "bus": 0,
            "others": 0,
            "person": 7,
        },
    ]


def _write_csv(path: Path, rows: list[dict]) -> None:
    """Independent writer for testing the reader, including invalid data."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def test_write_manifest_header(tmp_path: Path, rows: list[dict]) -> None:
    path = tmp_path / "groups.csv"
    write_manifest(rows, path, CLASSES)
    with path.open(encoding="utf-8", newline="") as handle:
        assert next(csv.reader(handle)) == FIELDS


def test_write_manifest_preserves_all_values(tmp_path: Path, rows: list[dict]) -> None:
    path = tmp_path / "groups.csv"
    write_manifest(rows, path, CLASSES)
    with path.open(encoding="utf-8", newline="") as handle:
        actual = list(csv.DictReader(handle))
    assert actual == [{k: str(v) for k, v in row.items()} for row in rows]


def test_write_manifest_creates_parent(tmp_path: Path, rows: list[dict]) -> None:
    path = tmp_path / "data" / "manifests" / "groups.csv"
    write_manifest(rows, path, CLASSES)
    assert path.is_file()


@pytest.mark.parametrize("key", ["n_images", "person"])
def test_write_manifest_rejects_missing_key(
    tmp_path: Path, rows: list[dict], key: str
) -> None:
    del rows[1][key]
    with pytest.raises(ValueError):
        write_manifest(rows, tmp_path / "groups.csv", CLASSES)


def test_write_manifest_rejects_extra_key(tmp_path: Path, rows: list[dict]) -> None:
    rows[1]["unexpected"] = 1
    with pytest.raises(ValueError):
        write_manifest(rows, tmp_path / "groups.csv", CLASSES)


def test_read_split_map_roundtrip(tmp_path: Path, rows: list[dict]) -> None:
    path = tmp_path / "groups.csv"
    write_manifest(rows, path, CLASSES)
    assert read_split_map(path) == {
        ("ua_detrac", "MVI_1"): "train",
        ("ua_detrac", "MVI_2"): "val",
        ("citypersons", "frankfurt"): "test",
    }


@pytest.mark.parametrize("split", ["train", "val"])
def test_read_split_map_rejects_duplicate_key(
    tmp_path: Path, rows: list[dict], split: str
) -> None:
    path = tmp_path / "groups.csv"
    _write_csv(path, [*rows, {**rows[0], "split": split}])
    with pytest.raises(ValueError):
        read_split_map(path)


@pytest.mark.parametrize("split", ["dev", "", "TRAIN"])
def test_read_split_map_rejects_invalid_split(
    tmp_path: Path, rows: list[dict], split: str
) -> None:
    path = tmp_path / "groups.csv"
    rows[0]["split"] = split
    _write_csv(path, rows)
    with pytest.raises(ValueError):
        read_split_map(path)


def test_read_split_map_same_group_id_in_different_sources(
    tmp_path: Path, rows: list[dict]
) -> None:
    path = tmp_path / "groups.csv"
    rows[2]["group_id"] = rows[0]["group_id"]
    _write_csv(path, rows)
    result = read_split_map(path)
    assert result[("ua_detrac", "MVI_1")] == "train"
    assert result[("citypersons", "MVI_1")] == "test"
    assert len(result) == 3


@pytest.mark.parametrize(
    "content",
    [
        "",
        "name,score\n",
        "source,group_id\n",
        "source,split\n",
        "group_id,split\n",
    ],
)
def test_read_split_map_rejects_invalid_header(tmp_path, content):
    path = tmp_path / "manifest.csv"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError):
        read_split_map(path)


@pytest.mark.parametrize(
    ("source", "group_id"),
    [
        ("", "MVI_1"),
        ("ua_detrac", ""),
        ("   ", "MVI_1"),
        ("ua_detrac", "   "),
    ],
)
def test_read_split_map_rejects_empty_identifiers(tmp_path, source, group_id):
    path = tmp_path / "manifest.csv"

    content = f"source,group_id,split\n{source},{group_id},train\n"

    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError):
        read_split_map(path)
