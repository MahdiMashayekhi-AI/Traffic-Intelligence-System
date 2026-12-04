from pathlib import Path

import pytest

from traffic_intelligence_system.data.naming import make_unique_stem, relative_stem


@pytest.mark.parametrize(
    ("prefix", "rel_stem", "expected"),
    [
        ("city", "train/image1", "city__train__image1"),
        ("ua", "test/seq1/frame001", "ua__test__seq1__frame001"),
    ],
)
def test_make_unique_stem(prefix: str, rel_stem: str, expected: str) -> None:
    assert make_unique_stem(prefix, rel_stem) == expected


def test_relative_stem_with_nested_directory(tmp_path: Path) -> None:
    base_dir = tmp_path / "dataset"
    image_path = base_dir / "train" / "city1" / "image1.png"
    image_path.parent.mkdir(parents=True)
    image_path.touch()

    result = relative_stem(image_path, base_dir)

    assert result == "train/city1/image1"


def test_relative_stem_uses_forward_slashes(tmp_path: Path) -> None:
    base_dir = tmp_path / "dataset"
    image_path = base_dir / "train" / "city1" / "image1.png"
    image_path.parent.mkdir(parents=True)
    image_path.touch()

    result = relative_stem(image_path, base_dir)

    assert "\\" not in result
    assert result == "train/city1/image1"
