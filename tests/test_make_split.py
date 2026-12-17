"""Task 5 CLI tests, using only small synthetic interim datasets."""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "make_split.py"
CLASSES = ["car", "van", "bus", "others", "person"]
MANIFEST = Path("data/manifests/group_splits_v1.csv")


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def project(tmp_path: Path) -> Path:
    config = {
        "classes": CLASSES,
        "paths": {
            "raw": "data/raw",
            "interim": "data/interim",
            "processed": "data/processed",
        },
        "split": {
            "seed": 42,
            "manifest": MANIFEST.as_posix(),
            "rare_class_priority": ["others", "bus", "van", "person", "car"],
        },
        "dataset": {"name": "traffic_v1"},
        "sources": {
            "ua_detrac": {
                "layout": "split-first",
                "splits": ["train", "test"],
                "prefix": "ua",
                "class_map": {0: 0, 3: 3},
                "split_policy": {
                    "train_from": "train",
                    "test_from": "test",
                    "val_n_splits": 2,
                },
            },
            "citypersons": {
                "layout": "type-first",
                "splits": ["train", "val"],
                "prefix": "city",
                "class_map": {4: 4},
                "split_policy": {
                    "train_from": "train",
                    "test_from": "val",
                    "val_n_splits": 2,
                },
            },
        },
    }
    # JSON is a valid subset of YAML.
    _write(tmp_path / "configs/data.yaml", json.dumps(config))
    interim = tmp_path / "data/interim"
    for number in [1, 2, 3, 4, 9]:
        raw_split = "test" if number == 9 else "train"
        folder = interim / "ua_detrac" / raw_split
        _write(
            folder / f"ua__MVI_{number}_frame001.txt",
            "0 0.5 0.5 0.1 0.1\n0 0.4 0.4 0.2 0.2\n",
        )
        _write(folder / f"ua__MVI_{number}_frame002.txt", "3 0.5 0.5 0.1 0.1\n")
    for city in ["aachen", "bremen", "cologne", "darmstadt", "frankfurt"]:
        raw_split = "val" if city == "frankfurt" else "train"
        folder = interim / "citypersons" / raw_split
        for number in (1, 2):
            _write(
                folder / f"city__{city}__{city}_{number:06d}_leftImg8bit.txt",
                "4 0.5 0.5 0.1 0.1\n",
            )
    return tmp_path


def _run(project: Path, *args: str) -> subprocess.CompletedProcess[str]:
    assert SCRIPT.is_file(), f"Create the script first: {SCRIPT}"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=project,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == [
            "source",
            "group_id",
            "raw_split",
            "split",
            "n_images",
            *CLASSES,
        ]
        return list(reader)


def test_make_split_default_config_and_conservation(project: Path) -> None:
    result = _run(project)
    assert result.returncode == 0, result.stdout + result.stderr
    rows = _read(project / MANIFEST)
    assert len(rows) == 10
    assert len({(r["source"], r["group_id"]) for r in rows}) == 10
    assert sum(int(r["n_images"]) for r in rows) == 20
    assert [sum(int(r[c]) for r in rows) for c in CLASSES] == [10, 0, 0, 5, 10]
    for source in ("ua_detrac", "citypersons"):
        assert {r["split"] for r in rows if r["source"] == source} == {
            "train",
            "val",
            "test",
        }
        assert source in result.stdout
    test_rows = [r for r in rows if r["split"] == "test"]
    assert {(r["source"], r["group_id"], r["raw_split"]) for r in test_rows} == {
        ("ua_detrac", "MVI_9", "test"),
        ("citypersons", "frankfurt", "val"),
    }
    assert sum(int(r["n_images"]) for r in test_rows) == 4


def test_make_split_custom_config_and_manifest_path(project: Path) -> None:
    default = project / "configs/data.yaml"
    config = json.loads(default.read_text(encoding="utf-8"))
    default.unlink()
    config["split"]["manifest"] = "custom/output/splits.csv"
    _write(project / "custom.yaml", json.dumps(config))
    result = _run(project, "--config", "custom.yaml")
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(_read(project / "custom/output/splits.csv")) == 10
    assert not (project / MANIFEST).exists()


def test_make_split_reproducible(project: Path) -> None:
    first = _run(project)
    assert first.returncode == 0, first.stdout + first.stderr
    before = (project / MANIFEST).read_bytes()
    second = _run(project)
    assert second.returncode == 0, second.stdout + second.stderr
    assert (project / MANIFEST).read_bytes() == before


def test_make_split_invalid_label_does_not_write_manifest(project: Path) -> None:
    label = (
        project
        / "data/interim/citypersons/val/city__frankfurt__frankfurt_000001_leftImg8bit.txt"
    )
    _write(label, "malformed label\n")
    result = _run(project)
    assert result.returncode != 0
    assert not (project / MANIFEST).exists()
