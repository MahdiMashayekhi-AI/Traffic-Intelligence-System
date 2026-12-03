from pathlib import Path

import pytest

from traffic_intelligence_system.data import interim


def _write_label(root: Path, relative_path: str, content: str) -> Path:
    """Create a synthetic file inside the test's temporary directory."""
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")
    return path


def test_ensure_inside_accepts_nested_path(tmp_path: Path) -> None:
    parent = tmp_path / "interim"
    parent.mkdir()
    child = parent / "citypersons" / "train"
    assert interim.ensure_inside(child, parent) is None


def test_ensure_inside_rejects_raw_path(tmp_path: Path) -> None:
    parent = tmp_path / "interim"
    parent.mkdir()
    raw = tmp_path / "raw"
    raw.mkdir()
    with pytest.raises(ValueError):
        interim.ensure_inside(raw, parent)


def test_ensure_inside_rejects_similar_prefix(tmp_path: Path) -> None:
    parent = tmp_path / "interim"
    parent.mkdir()
    with pytest.raises(ValueError):
        interim.ensure_inside(tmp_path / "interim_backup" / "train", parent)


def test_ensure_inside_rejects_dot_dot_escape(tmp_path: Path) -> None:
    parent = tmp_path / "interim"
    parent.mkdir()
    with pytest.raises(ValueError):
        interim.ensure_inside(parent / ".." / "raw", parent)


def test_ensure_inside_rejects_symlink_escape(tmp_path: Path) -> None:
    parent = tmp_path / "interim"
    parent.mkdir()
    raw = tmp_path / "raw"
    raw.mkdir()
    link = parent / "outside"
    try:
        link.symlink_to(raw, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Directory symlinks are not available on this system")
    with pytest.raises(ValueError):
        interim.ensure_inside(link / "train", parent)


def test_convert_split_preserves_nested_files_and_empty_labels(tmp_path: Path) -> None:
    raw = tmp_path / "raw_labels"
    out = tmp_path / "interim"
    first = "4 0.5 0.5 0.1 0.1\n4 0.4 0.4 0.2 0.2\n"
    second = "4 0.6 0.6 0.1 0.1\n"
    _write_label(raw, "aachen/a.txt", first)
    _write_label(raw, "aachen/b.txt", "")
    _write_label(raw, "bonn/a.txt", second)

    result = interim.convert_split(raw, out, "city", {4: 4})

    assert result == {4: 3}
    assert {p.name for p in out.iterdir()} == {
        "city__aachen__a.txt",
        "city__aachen__b.txt",
        "city__bonn__a.txt",
    }
    assert (out / "city__aachen__a.txt").read_bytes() == first.encode("utf-8")
    assert (out / "city__aachen__b.txt").read_bytes() == b""
    assert (out / "city__bonn__a.txt").read_bytes() == second.encode("utf-8")


def test_convert_split_merges_counts_and_changes_class_ids(tmp_path: Path) -> None:
    raw = tmp_path / "raw_labels"
    out = tmp_path / "interim"
    _write_label(raw, "one.txt", "0 0.5 0.5 0.1 0.1\n5 0.4 0.4 0.2 0.2\n")
    _write_label(raw, "two.txt", "5 0.6 0.6 0.1 0.1\n1 0.5 0.5 0.2 0.2\n")

    result = interim.convert_split(raw, out, "ua", {0: 0, 5: 0, 1: 1})

    assert result == {0: 3, 1: 1}
    assert (out / "ua__one.txt").read_text(encoding="utf-8") == (
        "0 0.5 0.5 0.1 0.1\n0 0.4 0.4 0.2 0.2\n"
    )
    assert (out / "ua__two.txt").read_text(encoding="utf-8") == (
        "0 0.6 0.6 0.1 0.1\n1 0.5 0.5 0.2 0.2\n"
    )


def test_convert_split_detects_naming_collision(tmp_path: Path) -> None:
    raw = tmp_path / "raw_labels"
    _write_label(raw, "a/b.txt", "4 0.5 0.5 0.1 0.1\n")
    _write_label(raw, "a__b.txt", "4 0.4 0.4 0.1 0.1\n")

    with pytest.raises(ValueError) as exc:
        interim.convert_split(raw, tmp_path / "interim", "city", {4: 4})

    message = str(exc.value).replace("\\", "/")
    assert "a/b.txt" in message
    assert "a__b.txt" in message


def test_convert_split_does_not_modify_raw_or_copy_images(tmp_path: Path) -> None:
    raw = tmp_path / "raw_labels"
    out = tmp_path / "interim"
    original = "5 0.635986328125 0.5 0.1 0.1\n"
    label = _write_label(raw, "town/frame.txt", original)
    image = raw / "town/frame.png"
    image.write_bytes(b"synthetic non-label file")
    before = {p.relative_to(raw): p.read_bytes() for p in raw.rglob("*") if p.is_file()}

    assert interim.convert_split(raw, out, "ua", {5: 0}) == {0: 1}

    after = {p.relative_to(raw): p.read_bytes() for p in raw.rglob("*") if p.is_file()}
    assert after == before
    assert label.read_bytes() == original.encode("utf-8")
    assert {p.name for p in out.iterdir()} == {"ua__town__frame.txt"}
    assert (out / "ua__town__frame.txt").read_text(encoding="utf-8") == (
        "0 0.635986328125 0.5 0.1 0.1\n"
    )


def test_convert_split_rejects_unknown_class(tmp_path: Path) -> None:
    raw = tmp_path / "raw_labels"
    _write_label(raw, "bad.txt", "7 0.5 0.5 0.1 0.1\n")
    with pytest.raises(ValueError):
        interim.convert_split(raw, tmp_path / "interim", "ua", {0: 0})


def test_verify_conservation_accepts_correct_mapping(tmp_path: Path) -> None:
    raw = tmp_path / "raw_labels"
    out = tmp_path / "interim"
    _write_label(raw, "town/a.txt", "0 0.5 0.5 0.1 0.1\n5 0.4 0.4 0.2 0.2\n")
    _write_label(raw, "town/b.txt", "")
    _write_label(out, "ua__town__a.txt", "0 0.5 0.5 0.1 0.1\n0 0.4 0.4 0.2 0.2\n")
    _write_label(out, "ua__town__b.txt", "")

    assert interim.verify_conservation(raw, out, {0: 0, 5: 0}) == []


def test_verify_conservation_detects_missing_box(tmp_path: Path) -> None:
    raw = tmp_path / "raw_labels"
    out = tmp_path / "interim"
    _write_label(raw, "town/a.txt", "4 0.5 0.5 0.1 0.1\n4 0.4 0.4 0.2 0.2\n")
    _write_label(out, "city__town__a.txt", "4 0.5 0.5 0.1 0.1\n")

    problems = interim.verify_conservation(raw, out, {4: 4})

    assert isinstance(problems, list)
    assert any("class 4: expected 2, got 1" in p for p in problems)


def test_verify_conservation_detects_missing_empty_file(tmp_path: Path) -> None:
    raw = tmp_path / "raw_labels"
    out = tmp_path / "interim"
    _write_label(raw, "town/a.txt", "4 0.5 0.5 0.1 0.1\n")
    _write_label(raw, "town/b.txt", "")
    _write_label(out, "city__town__a.txt", "4 0.5 0.5 0.1 0.1\n")

    problems = interim.verify_conservation(raw, out, {4: 4})

    assert isinstance(problems, list)
    assert problems  # Counts match, but one label file is missing.
    assert all(isinstance(p, str) and p.strip() for p in problems)


def test_verify_conservation_detects_unexpected_class(tmp_path: Path) -> None:
    raw = tmp_path / "raw_labels"
    out = tmp_path / "interim"
    _write_label(raw, "a.txt", "0 0.5 0.5 0.1 0.1\n")
    _write_label(out, "ua__a.txt", "1 0.5 0.5 0.1 0.1\n")

    problems = interim.verify_conservation(raw, out, {0: 0})

    assert any("class 0: expected 1, got 0" in p for p in problems)
    assert any("class 1: expected 0, got 1" in p for p in problems)


def test_verify_conservation_detects_extra_empty_file(tmp_path: Path) -> None:
    raw = tmp_path / "raw_labels"
    out = tmp_path / "interim"
    _write_label(raw, "a.txt", "4 0.5 0.5 0.1 0.1\n")
    _write_label(out, "city__a.txt", "4 0.5 0.5 0.1 0.1\n")
    _write_label(out, "city__extra.txt", "")

    problems = interim.verify_conservation(raw, out, {4: 4})

    assert isinstance(problems, list)
    assert problems


def test_interim_conversion_and_verification_integration(tmp_path: Path) -> None:
    raw = tmp_path / "raw_labels"
    out = tmp_path / "interim"
    _write_label(raw, "town/a.txt", "5 0.5 0.5 0.1 0.1\n")
    _write_label(raw, "town/b.txt", "")
    class_map = {5: 0}

    assert interim.convert_split(raw, out, "ua", class_map) == {0: 1}
    assert interim.verify_conservation(raw, out, class_map) == []

    (out / "ua__town__a.txt").write_text("", encoding="utf-8")
    assert interim.verify_conservation(raw, out, class_map)
