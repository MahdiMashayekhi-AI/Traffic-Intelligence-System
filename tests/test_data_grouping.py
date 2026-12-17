"""Task 2: group extraction and compatibility with unique file naming.

Uses filename examples from the branch guide, with no dataset required.
"""

import pytest

from traffic_intelligence_system.data.grouping import (
    get_group_id,
    group_id_from_unique_stem,
)
from traffic_intelligence_system.data.naming import make_unique_stem

PREFIX_TO_SOURCE = {"ua": "ua_detrac", "city": "citypersons"}


@pytest.mark.parametrize(
    ("source", "rel_stem", "expected"),
    [
        ("ua_detrac", "MVI_20011_frame000001_jpg.rf.abc", "MVI_20011"),
        ("ua_detrac", "MVI_20011_frame000250_jpg.rf.xyz", "MVI_20011"),
        ("ua_detrac", "MVI_40152_frame000007_jpg.rf.q", "MVI_40152"),
        ("citypersons", "aachen/aachen_000000_000019_leftImg8bit", "aachen"),
        ("citypersons", "frankfurt/frankfurt_000001_000019_leftImg8bit", "frankfurt"),
    ],
)
def test_get_group_id(source: str, rel_stem: str, expected: str) -> None:
    assert get_group_id(source, rel_stem) == expected


def test_frames_from_same_sequence_share_group() -> None:
    assert get_group_id("ua_detrac", "MVI_20011_frame000001_jpg.rf.abc") == get_group_id(
        "ua_detrac", "MVI_20011_frame000250_jpg.rf.xyz"
    )


def test_different_sequences_have_different_groups() -> None:
    assert get_group_id("ua_detrac", "MVI_20011_frame000001_jpg.rf.abc") != get_group_id(
        "ua_detrac", "MVI_40152_frame000007_jpg.rf.q"
    )


@pytest.mark.parametrize(
    ("source", "rel_stem"),
    [
        ("ua_detrac", "foo_bar"),
        ("ua_detrac", "prefix_MVI_20011_frame000001"),
        ("ua_detrac", "MVI_20011_frame"),
        ("citypersons", "aachen_000000_000019_leftImg8bit"),
        ("unknown", "MVI_20011_frame000001"),
    ],
)
def test_get_group_id_rejects_invalid_input(source: str, rel_stem: str) -> None:
    with pytest.raises(ValueError):
        get_group_id(source, rel_stem)


@pytest.mark.parametrize(
    ("unique_stem", "expected"),
    [
        ("ua__MVI_20011_frame000001_jpg.rf.abc", "MVI_20011"),
        ("city__aachen__aachen_000000_000019_leftImg8bit", "aachen"),
    ],
)
def test_group_id_from_unique_stem(unique_stem: str, expected: str) -> None:
    assert group_id_from_unique_stem(unique_stem, PREFIX_TO_SOURCE) == expected


@pytest.mark.parametrize(
    "unique_stem",
    [
        "unknown__MVI_20011_frame000001",
        "MVI_20011_frame000001",
        "ua__foo_bar",
        "city__aachen_000000_000019_leftImg8bit",
    ],
)
def test_group_id_from_unique_stem_rejects_invalid_input(unique_stem: str) -> None:
    with pytest.raises(ValueError):
        group_id_from_unique_stem(unique_stem, PREFIX_TO_SOURCE)


@pytest.mark.parametrize(
    ("prefix", "source", "rel_stem"),
    [
        ("ua", "ua_detrac", "MVI_20011_frame000001_jpg.rf.abc"),
        ("ua", "ua_detrac", "MVI_40152_frame000007_jpg.rf.q"),
        ("city", "citypersons", "aachen/aachen_000000_000019_leftImg8bit"),
    ],
)
def test_group_id_round_trip(prefix: str, source: str, rel_stem: str) -> None:
    unique_stem = make_unique_stem(prefix, rel_stem)
    assert group_id_from_unique_stem(unique_stem, PREFIX_TO_SOURCE) == get_group_id(
        source, rel_stem
    )


@pytest.mark.parametrize(
    "rel_stem",
    ["/image001", "aachen/", "/"],
)
def test_get_group_id_rejects_incomplete_city_path(rel_stem):
    with pytest.raises(ValueError):
        get_group_id("citypersons", rel_stem)
