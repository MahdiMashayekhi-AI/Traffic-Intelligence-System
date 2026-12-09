"""Task 5 CLI behavior tests. All data is synthetic and lives in tmp_path."""

import json
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_interim.py"
UA = "5 0.5 0.5 0.1 0.1\n0 0.4 0.4 0.2 0.2\n"
CITY = "4 0.5 0.5 0.1 0.1\n"


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in root.rglob("*")
        if p.is_file()
    }


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A small project-like filesystem, never the real datasets."""
    config = {
        "classes": ["car", "van", "bus", "others", "person"],
        "paths": {
            "raw": "data/raw",
            "interim": "data/interim",
            "processed": "data/processed",
        },
        "sources": {
            "ua_detrac": {
                "layout": "split-first",
                "splits": ["train", "test"],
                "prefix": "ua",
                "class_map": {"0": 0, "5": 0},
            },
            "citypersons": {
                "layout": "type-first",
                "splits": ["train", "val"],
                "prefix": "city",
                "class_map": {"4": 4},
            },
        },
    }
    config["split"] = {
        "seed": 42,
        "manifest": "data/manifests/group_splits_v1.csv",
        "rare_class_priority": ["others", "bus", "van", "person", "car"],
    }

    config["dataset"] = {
        "name": "traffic_v1",
    }

    config["sources"]["ua_detrac"]["split_policy"] = {
        "train_from": "train",
        "test_from": "test",
        "val_n_splits": 7,
    }

    config["sources"]["citypersons"]["split_policy"] = {
        "train_from": "train",
        "test_from": "val",
        "val_n_splits": 6,
    }
    # JSON is a valid subset of YAML; no test-only YAML dependency needed.
    _write(tmp_path / "configs/data.yaml", json.dumps(config))
    raw = tmp_path / "data/raw"
    for split in ("train", "test"):
        _write(raw / f"ua_detrac/{split}/labels/a.txt", UA)
        _write(raw / f"ua_detrac/{split}/labels/empty.txt", "")
        (raw / f"ua_detrac/{split}/images").mkdir()
    for split in ("train", "val"):
        _write(raw / f"citypersons/labels/{split}/aachen/a.txt", CITY)
        _write(raw / f"citypersons/labels/{split}/aachen/empty.txt", "")
        (raw / f"citypersons/images/{split}").mkdir(parents=True)
    return tmp_path


def _run(project: Path, *args: str) -> subprocess.CompletedProcess[str]:
    assert SCRIPT.is_file(), f"Create the script first: {SCRIPT}"
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=project,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=30,
        check=False,
    )


def _assert_success(result: subprocess.CompletedProcess[str]) -> None:
    assert result.returncode == 0, result.stdout + "\n" + result.stderr


def _assert_all_outputs(project: Path) -> None:
    out = project / "data/interim"
    expected = {}
    for split in ("train", "test"):
        expected[f"ua_detrac/{split}/ua__a.txt"] = (
            b"0 0.5 0.5 0.1 0.1\n0 0.4 0.4 0.2 0.2\n"
        )
        expected[f"ua_detrac/{split}/ua__empty.txt"] = b""
    for split in ("train", "val"):
        expected[f"citypersons/{split}/city__aachen__a.txt"] = CITY.encode()
        expected[f"citypersons/{split}/city__aachen__empty.txt"] = b""
    assert _snapshot(out) == expected


def test_cli_default_builds_all_splits(project: Path) -> None:
    raw = project / "data/raw"
    before = _snapshot(raw)
    _assert_success(_run(project))
    _assert_all_outputs(project)
    assert _snapshot(raw) == before


def test_cli_explicit_all_builds_all_splits(project: Path) -> None:
    _assert_success(_run(project, "--source", "all"))
    _assert_all_outputs(project)


def test_cli_selects_only_one_source(project: Path) -> None:
    _assert_success(_run(project, "--source", "citypersons"))
    out = project / "data/interim"
    assert not (out / "ua_detrac").exists()
    assert set(_snapshot(out)) == {
        f"citypersons/{split}/city__aachen__{name}.txt"
        for split in ("train", "val")
        for name in ("a", "empty")
    }


def test_cli_accepts_custom_config(project: Path) -> None:
    custom = project / "custom.yaml"
    (project / "configs/data.yaml").rename(custom)
    _assert_success(_run(project, "--config", str(custom)))
    _assert_all_outputs(project)


def test_cli_unknown_source_fails_before_writing(project: Path) -> None:
    result = _run(project, "--source", "unknown_dataset")
    assert result.returncode != 0
    assert "unknown_dataset" in result.stdout + result.stderr
    assert not (project / "data/interim").exists()


def test_cli_preflight_checks_all_splits_before_writing(project: Path) -> None:
    # The conflict is in a later split: earlier ones must not be written.
    out = project / "data/interim"
    _write(out / "citypersons/val/keep.txt", "keep me\n")
    before = _snapshot(out)
    result = _run(project, "--source", "all")
    assert result.returncode == 1
    assert _snapshot(out) == before
    assert not (out / "ua_detrac").exists()
    report = (result.stdout + result.stderr).replace("\\", "/")
    assert "citypersons/val" in report


def test_cli_overwrite_rebuilds_output_without_touching_raw(project: Path) -> None:
    raw = project / "data/raw"
    before = _snapshot(raw)
    out = project / "data/interim"
    _assert_success(_run(project))
    first = _snapshot(out)
    _write(out / "ua_detrac/train/stale.txt", "stale\n")
    _assert_success(_run(project, "--overwrite"))
    assert _snapshot(out) == first
    assert _snapshot(raw) == before


def test_cli_missing_labels_warns_and_skips(project: Path) -> None:
    shutil.rmtree(project / "data/raw/citypersons/labels/val")
    result = _run(project, "--source", "citypersons")
    _assert_success(result)
    assert "val" in result.stderr.lower()
    out = project / "data/interim/citypersons"
    assert (out / "train/city__aachen__a.txt").is_file()
    assert not (out / "val").exists()


def test_cli_reports_conservation_failure(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Inject a failure independently of the real converter.
    from traffic_intelligence_system.data import interim

    def fake_verify(*args: object, **kwargs: object) -> list[str]:
        return ["class 4: expected 2, got 1"]

    monkeypatch.setattr(interim, "verify_conservation", fake_verify)
    monkeypatch.chdir(project)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--source", "citypersons"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "class 4: expected 2, got 1" in captured.out + captured.err


# Extra safety requirements, beyond the original minimum task specification.
@pytest.mark.parametrize("interim_root", ["data/raw", "data/raw/generated", "data"])
def test_cli_rejects_overlapping_raw_and_interim(
    project: Path, interim_root: str
) -> None:
    config_file = project / "configs/data.yaml"
    config = json.loads(config_file.read_text(encoding="utf-8"))
    config["paths"]["interim"] = interim_root
    _write(config_file, json.dumps(config))
    raw = project / "data/raw"
    before = _snapshot(raw)
    result = _run(project, "--overwrite")
    assert result.returncode != 0
    assert _snapshot(raw) == before
    assert not (raw / "generated").exists()


def test_cli_rejects_symlink_output_escape(project: Path) -> None:
    raw = project / "data/raw"
    before = _snapshot(raw)
    out = project / "data/interim/ua_detrac"
    out.mkdir(parents=True)
    try:
        (out / "train").symlink_to(raw / "ua_detrac/train", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Directory symlinks are not available on this system")
    result = _run(project, "--source", "ua_detrac", "--overwrite")
    assert result.returncode != 0
    assert _snapshot(raw) == before
    assert not (out / "test").exists()
