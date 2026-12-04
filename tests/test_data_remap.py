import pytest

from traffic_intelligence_system.data.remap import (
    apply_map_to_counts,
    remap_label_file,
    remap_label_line,
)


def test_apply_map_to_counts_same_class_id():
    counts = {0: 10}
    class_map = {0: 0}

    new_counts = apply_map_to_counts(counts, class_map)

    assert new_counts == {0: 10}


def test_apply_map_to_counts_merge_classes():
    counts = {0: 10, 5: 100}
    class_map = {0: 0, 5: 0}

    new_counts = apply_map_to_counts(counts, class_map)

    assert new_counts == {0: 110}


def test_apply_map_to_counts_multiple_target_classes():
    counts = {0: 10, 5: 100, 1: 20}
    class_map = {0: 0, 5: 0, 1: 1}

    new_counts = apply_map_to_counts(counts, class_map)

    assert new_counts == {0: 110, 1: 20}


def test_apply_map_to_counts_unknown_class_id():
    counts = {9: 1}
    class_map = {0: 0}

    with pytest.raises(ValueError) as excinfo:
        apply_map_to_counts(counts, class_map)

    assert "Unknown class id 9" in str(excinfo.value)


def test_apply_map_to_counts_empty_counts():
    counts = {}
    class_map = {0: 0}

    new_counts = apply_map_to_counts(counts, class_map)

    assert new_counts == {}


def test_apply_map_to_counts_does_not_modify_original_counts():
    counts = {0: 10, 5: 100}
    class_map = {0: 0, 5: 0}

    new_counts = apply_map_to_counts(counts, class_map)

    assert new_counts == {0: 110}


def test_apply_map_to_counts_zero_count():
    counts = {0: 0, 5: 100}
    class_map = {0: 0, 5: 0}

    new_counts = apply_map_to_counts(counts, class_map)

    assert new_counts == {0: 100}


def test_remap_label_line_same_class_id():
    line = "0 0.5 0.5 0.1 0.1"
    class_map = {0: 0}

    new_line, new_class_id = remap_label_line(line, class_map)

    assert new_line == "0 0.5 0.5 0.1 0.1"
    assert new_class_id == 0


def test_remap_label_line_change_class_id():
    line = "0 0.5 0.5 0.1 0.1"
    class_map = {0: 1}

    new_line, new_class_id = remap_label_line(line, class_map)

    assert new_line == "1 0.5 0.5 0.1 0.1"
    assert new_class_id == 1


def test_remap_label_line_preserves_coordinate_precision():
    line = "0 0.123456789 0.987654321 0.111111111 0.999999999"
    class_map = {0: 1}

    new_line, new_class_id = remap_label_line(line, class_map)

    assert new_line == "1 0.123456789 0.987654321 0.111111111 0.999999999"
    assert new_class_id == 1


def test_remap_label_line_unknown_class_id():
    line = "9 0.5 0.5 0.1 0.1"
    class_map = {0: 0}

    with pytest.raises(ValueError) as excinfo:
        remap_label_line(line, class_map)

    assert "Unknown class id 9" in str(excinfo.value)


def test_remap_label_line_invalid_class_id():
    line = "abc 0.5 0.5 0.1 0.1"
    class_map = {0: 0}

    with pytest.raises(ValueError) as excinfo:
        remap_label_line(line, class_map)

    assert "Invalid class id: abc" in str(excinfo.value)


def test_remap_label_line_missing_coordinates():
    line = "0"
    class_map = {0: 0}

    with pytest.raises(ValueError) as excinfo:
        remap_label_line(line, class_map)

    assert "Invalid label line" in str(excinfo.value)


def test_remap_label_file_remaps_all_lines(tmp_path):
    src_file = tmp_path / "src.txt"
    des_file = tmp_path / "des.txt"

    src_file.write_text("0 0.5 0.5 0.1 0.1\n1 0.6 0.6 0.2 0.2\n")

    class_map = {0: 1, 1: 2}

    counts = remap_label_file(src_file, des_file, class_map)

    assert counts == {1: 1, 2: 1}

    expected_content = "1 0.5 0.5 0.1 0.1\n2 0.6 0.6 0.2 0.2\n"
    assert des_file.read_text() == expected_content


def test_remap_label_file_returns_remapped_counts(tmp_path):
    src_file = tmp_path / "src.txt"
    des_file = tmp_path / "des.txt"

    src_file.write_text("0 0.5 0.5 0.1 0.1\n1 0.6 0.6 0.2 0.2\n")

    class_map = {0: 1, 1: 2}

    counts = remap_label_file(src_file, des_file, class_map)

    assert counts == {1: 1, 2: 1}


def test_remap_label_file_empty_file(tmp_path):
    src_file = tmp_path / "src.txt"
    des_file = tmp_path / "des.txt"

    src_file.write_text("")

    class_map = {0: 1, 1: 2}

    counts = remap_label_file(src_file, des_file, class_map)

    assert counts == {}
    assert des_file.read_text() == ""


def test_remap_label_file_skips_empty_lines(tmp_path):
    src_file = tmp_path / "src.txt"
    des_file = tmp_path / "des.txt"

    src_file.write_text("0 0.5 0.5 0.1 0.1\n\n1 0.6 0.6 0.2 0.2\n")

    class_map = {0: 1, 1: 2}

    counts = remap_label_file(src_file, des_file, class_map)

    assert counts == {1: 1, 2: 1}

    expected_content = "1 0.5 0.5 0.1 0.1\n2 0.6 0.6 0.2 0.2\n"
    assert des_file.read_text() == expected_content


def test_remap_label_file_invalid_line(tmp_path):
    src_file = tmp_path / "src.txt"
    des_file = tmp_path / "des.txt"

    src_file.write_text("0 0.5 0.5 0.1 0.1\ninvalid_line\n")

    class_map = {0: 1}

    with pytest.raises(ValueError) as excinfo:
        remap_label_file(src_file, des_file, class_map)

    assert "Invalid label line" in str(excinfo.value)


def test_remap_label_file_error_contains_filename(tmp_path):
    src_file = tmp_path / "src.txt"
    des_file = tmp_path / "des.txt"

    src_file.write_text("0 0.5 0.5 0.1 0.1\ninvalid_line\n")

    class_map = {0: 1}

    with pytest.raises(ValueError) as excinfo:
        remap_label_file(src_file, des_file, class_map)

    assert "src.txt" in str(excinfo.value)


def test_remap_label_file_error_contains_line_number(tmp_path):
    src_file = tmp_path / "src.txt"
    des_file = tmp_path / "des.txt"

    src_file.write_text("0 0.5 0.5 0.1 0.1\ninvalid_line\n")

    class_map = {0: 1}

    with pytest.raises(ValueError) as excinfo:
        remap_label_file(src_file, des_file, class_map)

    assert "line 2" in str(excinfo.value)


def test_remap_label_file_creates_parent_directory(tmp_path):
    src_file = tmp_path / "src.txt"
    des_file = tmp_path / "subdir" / "des.txt"

    src_file.write_text("0 0.5 0.5 0.1 0.1\n")

    class_map = {0: 1}

    counts = remap_label_file(src_file, des_file, class_map)

    assert counts == {1: 1}
    assert des_file.read_text() == "1 0.5 0.5 0.1 0.1\n"
