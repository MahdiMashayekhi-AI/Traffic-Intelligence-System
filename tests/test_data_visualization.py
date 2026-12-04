"""Task 7: unit tests for visualization, using only synthetic images and labels.

The tests do not access the real dataset or require the CLI/configuration.
Run individual groups with -k draw_boxes, -k render_sample, -k save_sample_grid.
"""

from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest
from PIL import Image


@pytest.fixture
def viz() -> ModuleType:
    # Import at test time so unfinished functions do not break test collection.
    return import_module("traffic_intelligence_system.data.visualization")


def make_box(class_id: int = 0):
    from traffic_intelligence_system.data.yolo_io import Box

    return Box(class_id, 0.5, 0.5, 0.2, 0.4)


def test_draw_boxes_uses_normalized_center_coordinates(viz: ModuleType) -> None:
    image = Image.new("RGB", (100, 50), "white")
    result = viz.draw_boxes(image, [make_box()], ["car"])
    white = (255, 255, 255)
    assert result.size == (100, 50)
    assert result.getpixel((40, 25)) != white
    assert result.getpixel((60, 25)) != white
    assert result.getpixel((50, 25)) == white
    assert result.getpixel((5, 5)) == white


def test_draw_boxes_unknown_class_does_not_crash(viz: ModuleType) -> None:
    image = Image.new("RGB", (100, 50), "white")
    result = viz.draw_boxes(image, [make_box(99)], ["car"])
    assert result.getpixel((40, 25)) != (255, 255, 255)


def test_draw_boxes_empty_list_preserves_pixels(viz: ModuleType) -> None:
    image = Image.new("RGB", (100, 50), "white")
    result = viz.draw_boxes(image, [], ["car"])
    assert result.tobytes() == image.tobytes()


def test_draw_boxes_class_colors_are_consistent(viz: ModuleType) -> None:
    colors = []
    for class_id in (0, 1, 0):
        image = Image.new("RGB", (100, 50), "white")
        result = viz.draw_boxes(image, [make_box(class_id)], ["car", "van"])
        colors.append(result.getpixel((40, 25)))
    assert colors[0] == colors[2]
    assert colors[0] != colors[1]


def test_render_sample_resizes_and_draws_at_new_dimensions(
    viz: ModuleType, tmp_path: Path
) -> None:
    image_path = tmp_path / "sample.png"
    label_path = tmp_path / "sample.txt"
    Image.new("RGB", (200, 100), "white").save(image_path)
    label_path.write_text("0 0.5 0.5 0.2 0.4\n", encoding="utf-8")
    original_image = image_path.read_bytes()
    original_label = label_path.read_bytes()
    result = viz.render_sample(image_path, label_path, ["car"], width=100)
    assert result.size == (100, 50)
    assert result.getpixel((40, 25)) != (255, 255, 255)
    assert result.getpixel((50, 25)) == (255, 255, 255)
    assert image_path.read_bytes() == original_image
    assert label_path.read_bytes() == original_label


def test_render_sample_converts_to_rgb(viz: ModuleType, tmp_path: Path) -> None:
    image_path = tmp_path / "gray.png"
    label_path = tmp_path / "gray.txt"
    Image.new("L", (200, 100), 255).save(image_path)
    label_path.write_text("", encoding="utf-8")
    result = viz.render_sample(image_path, label_path, ["car"], width=100)
    assert result.mode == "RGB"
    assert result.size == (100, 50)


def test_save_sample_grid_creates_jpeg_and_parent_directory(
    viz: ModuleType, tmp_path: Path
) -> None:
    images = [Image.new("RGB", (64, 32), "white") for _ in range(3)]
    out = tmp_path / "nested" / "grid.jpg"
    viz.save_sample_grid(images, out, cols=2)
    assert out.is_file()
    with Image.open(out) as result:
        assert result.format == "JPEG"
        assert result.size == (128, 64)


def test_save_sample_grid_places_images_in_row_major_order(
    viz: ModuleType, tmp_path: Path
) -> None:
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    images = [Image.new("RGB", (64, 32), color) for color in colors]
    out = tmp_path / "grid.jpg"
    viz.save_sample_grid(images, out, cols=2)
    with Image.open(out) as result:
        for point, expected in zip(
            [(32, 16), (96, 16), (32, 48), (96, 48)],
            [*colors, (255, 255, 255)],
            strict=True,
        ):
            # JPEG is lossy; allow a small difference in channel values.
            assert all(
                abs(a - b) <= 12
                for a, b in zip(result.getpixel(point), expected, strict=True)
            )


def test_save_sample_grid_uses_largest_cell_dimensions(
    viz: ModuleType, tmp_path: Path
) -> None:
    images = [Image.new("RGB", size, "white") for size in [(64, 20), (40, 32)]]
    out = tmp_path / "mixed.jpg"
    viz.save_sample_grid(images, out, cols=2)
    with Image.open(out) as result:
        assert result.size == (128, 32)
