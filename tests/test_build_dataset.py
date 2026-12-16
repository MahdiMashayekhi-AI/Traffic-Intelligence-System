"""Task 7 CLI tests. All writes and destructive cases use tmp_path only."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "build_dataset.py"
CLASSES = ["car", "van", "bus", "others", "person"]
SPLITS = ("train", "val", "test")
MANIFEST = Path("data/manifests/group_splits_v1.csv")
OUT = Path("data/processed/traffic_v1")
CONFIG = Path("configs/data.yaml")


def put(path: Path, content: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def load_config(project: Path) -> dict:
    return json.loads((project / CONFIG).read_text(encoding="utf-8"))


def save_config(project: Path, cfg: dict, path: Path = CONFIG) -> None:
    put(project / path, json.dumps(cfg).encode("utf-8"))


@pytest.fixture
def project(tmp_path: Path) -> Path:
    cfg = {
        "classes": CLASSES,
        "paths": {
            "raw": "data/raw",
            "interim": "data/interim",
            "processed": "data/processed",
        },
        "dataset": {"name": "traffic_v1"},
        "split": {
            "seed": 42,
            "manifest": MANIFEST.as_posix(),
            "rare_class_priority": ["others", "bus", "van", "person", "car"],
        },
        "sources": {
            "ua_detrac": {
                "layout": "split-first",
                "splits": ["train", "test"],
                "prefix": "ua",
                "class_map": {0: 0},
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
    save_config(tmp_path, cfg)
    manifest = ["source,group_id,raw_split,split,n_images,car,van,bus,others,person"]
    raw = tmp_path / "data/raw"
    interim = tmp_path / "data/interim"
    for number, raw_split, split in [
        (1, "train", "train"),
        (2, "train", "val"),
        (9, "test", "test"),
    ]:
        stem = f"MVI_{number}_frame000001"
        label = b"0 0.5 0.5 0.2 0.2\n"
        put(raw / "ua_detrac" / raw_split / "images" / f"{stem}.jpg", b"UA image")
        put(raw / "ua_detrac" / raw_split / "labels" / f"{stem}.txt", label)
        put(interim / "ua_detrac" / raw_split / f"ua__{stem}.txt", label)
        manifest.append(f"ua_detrac,MVI_{number},{raw_split},{split},1,1,0,0,0,0")
    for city, raw_split, split in [
        ("aachen", "train", "train"),
        ("frankfurt", "val", "test"),
    ]:
        label = b"4 0.5 0.5 0.2 0.2\n"
        put(raw / "citypersons/images" / raw_split / city / "x.png", b"City image")
        put(raw / "citypersons/labels" / raw_split / city / "x.txt", label)
        put(interim / "citypersons" / raw_split / f"city__{city}__x.txt", label)
        manifest.append(f"citypersons,{city},{raw_split},{split},1,0,0,0,0,1")
    put(tmp_path / MANIFEST, ("\n".join(manifest) + "\n").encode("utf-8"))
    return tmp_path


def run_cli(project: Path, *args: str) -> subprocess.CompletedProcess[str]:
    assert SCRIPT.is_file(), f"Create {SCRIPT} first"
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


def require_symlink(project: Path, *, directory: bool = False) -> None:
    target = project / "probe_target"
    if directory:
        target.mkdir()
    else:
        target.write_bytes(b"probe")
    link = project / "probe_link"
    try:
        link.symlink_to(target.resolve(), target_is_directory=directory)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Symlink probe failed: {exc}")
    else:
        link.unlink()


def snapshot(project: Path) -> dict[Path, bytes]:
    roots = [project / "data/raw", project / "data/interim", project / MANIFEST]
    files = [
        p
        for root in roots
        for p in ([root] if root.is_file() else root.rglob("*"))
        if p.is_file()
    ]
    return {p: p.read_bytes() for p in files}


def assert_dataset(project: Path, out: Path) -> None:
    expected = {
        "train": {"ua__MVI_1_frame000001.jpg", "city__aachen__x.png"},
        "val": {"ua__MVI_2_frame000001.jpg"},
        "test": {"ua__MVI_9_frame000001.jpg", "city__frankfurt__x.png"},
    }
    for split in SPLITS:
        images = list((out / "images" / split).iterdir())
        labels = list((out / "labels" / split).iterdir())
        assert {p.name for p in images} == expected[split]
        assert {p.name for p in labels} == {
            Path(n).stem + ".txt" for n in expected[split]
        }
        for p in images:
            assert p.is_symlink() and p.is_file()
            assert p.resolve().is_relative_to((project / "data/raw").resolve())
        for p in labels:
            assert not p.is_symlink()
            src = list((project / "data/interim").rglob(p.name))
            assert len(src) == 1 and p.read_bytes() == src[0].read_bytes()
    data = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
    assert data == {
        "path": out.resolve().as_posix(),
        **{s: f"images/{s}" for s in SPLITS},
        "nc": 5,
        "names": CLASSES,
    }


def test_build_dataset_default(project: Path) -> None:
    require_symlink(project)
    before = snapshot(project)
    result = run_cli(project)
    assert result.returncode == 0, result.stdout + result.stderr
    assert_dataset(project, project / OUT)
    assert snapshot(project) == before
    assert "validate_dataset.py" in result.stdout


def test_build_dataset_custom_config(project: Path) -> None:
    require_symlink(project)
    cfg = load_config(project)
    cfg["dataset"]["name"] = "custom_v2"
    cfg["paths"]["processed"] = "custom/processed"
    save_config(project, cfg, Path("custom.yaml"))
    (project / CONFIG).unlink()
    result = run_cli(project, "--config", "custom.yaml")
    assert result.returncode == 0, result.stdout + result.stderr
    assert_dataset(project, project / "custom/processed/custom_v2")
    assert not (project / OUT).exists()


def test_build_dataset_existing_requires_overwrite(project: Path) -> None:
    sentinel = put(project / OUT / "keep.txt", b"existing dataset")
    before = snapshot(project)
    result = run_cli(project)
    assert result.returncode != 0
    assert "overwrite" in (result.stdout + result.stderr).lower()
    assert sentinel.read_bytes() == b"existing dataset"
    assert snapshot(project) == before


def test_build_dataset_overwrite(project: Path) -> None:
    require_symlink(project)
    sentinel = put(project / OUT / "old.txt", b"old output")
    sibling = put(project / OUT.parent / "other_dataset/keep.txt", b"keep")
    before = snapshot(project)
    result = run_cli(project, "--overwrite")
    assert result.returncode == 0, result.stdout + result.stderr
    assert not sentinel.exists()
    assert sibling.read_bytes() == b"keep"
    assert_dataset(project, project / OUT)
    assert snapshot(project) == before


def test_build_dataset_plan_failure_preserves_existing(project: Path) -> None:
    sentinel = put(project / OUT / "keep.txt", b"existing dataset")
    (project / "data/interim/ua_detrac/train/ua__MVI_2_frame000001.txt").unlink()
    result = run_cli(project, "--overwrite")
    assert result.returncode != 0
    assert sentinel.read_bytes() == b"existing dataset"


@pytest.mark.parametrize("protected", ["raw", "interim"])
def test_build_dataset_rejects_protected_overlap(project: Path, protected: str) -> None:
    cfg = load_config(project)
    cfg["paths"]["processed"] = "data"
    cfg["dataset"]["name"] = protected
    save_config(project, cfg)
    before = snapshot(project)
    result = run_cli(project, "--overwrite")
    assert result.returncode != 0
    assert snapshot(project) == before


def test_build_dataset_rejects_output_symlink(project: Path) -> None:
    require_symlink(project, directory=True)
    outside = project / "outside"
    sentinel = put(outside / "keep.txt", b"do not delete")
    link = project / OUT
    link.parent.mkdir(parents=True)
    link.symlink_to(outside.resolve(), target_is_directory=True)
    result = run_cli(project, "--overwrite")
    assert result.returncode != 0
    assert link.is_symlink()
    assert sentinel.read_bytes() == b"do not delete"


def test_build_dataset_rejects_processed_root_symlink(project: Path) -> None:
    require_symlink(project, directory=True)
    outside = project / "outside"
    sentinel = put(outside / "traffic_v1/keep.txt", b"do not delete")
    (project / OUT.parent).symlink_to(outside.resolve(), target_is_directory=True)
    result = run_cli(project, "--overwrite")
    assert result.returncode != 0
    assert sentinel.read_bytes() == b"do not delete"


def test_build_dataset_rejects_manifest_inside_output(project: Path) -> None:
    cfg = load_config(project)
    manifest = put(project / OUT / "manifest.csv", (project / MANIFEST).read_bytes())
    cfg["split"]["manifest"] = (OUT / "manifest.csv").as_posix()
    save_config(project, cfg)
    before = manifest.read_bytes()
    result = run_cli(project, "--overwrite")
    assert result.returncode != 0
    assert manifest.read_bytes() == before
