import math
from pathlib import Path

from PIL import Image, ImageDraw

from traffic_intelligence_system.data.yolo_io import Box, read_label_file


def draw_boxes(
    image: Image.Image, boxes: list[Box], class_names: list[str]
) -> Image.Image:
    image_copy = image.copy()

    width, height = image_copy.size

    image_draw = ImageDraw.Draw(image_copy)

    color_of_classes = [
        (255, 0, 0),  # Red for class 0
        (0, 255, 0),  # Green for class 1
        (0, 0, 255),  # Blue for class 2
        (255, 255, 0),  # Yellow for class 3
        (255, 0, 255),  # Magenta for class 4
    ]

    for box in boxes:
        class_id = box.class_id
        x1 = round((box.x - box.w / 2) * width)
        x2 = round((box.x + box.w / 2) * width)
        y1 = round((box.y - box.h / 2) * height)
        y2 = round((box.y + box.h / 2) * height)

        color = color_of_classes[class_id % len(color_of_classes)]
        class_name = class_names[class_id] if class_id < len(class_names) else "Unknown"

        image_draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        image_draw.text((x1, y1 - 10), class_name, fill=color)

    return image_copy


def render_sample(
    image_path: Path, label_path: Path, class_names: list[str], width: int = 640
) -> Image.Image:
    with Image.open(image_path) as image:
        if image.mode != "RGB":
            image = image.convert("RGB")
        original_width, original_height = image.size
        accept_ratio = original_height / original_width
        new_height = int(width * accept_ratio)
        image = image.resize((width, new_height), Image.Resampling.LANCZOS)

    boxes, errors = read_label_file(label_path)
    if errors:
        raise ValueError(f"Errors while reading label file: {errors}")

    return draw_boxes(image, boxes, class_names)


def save_sample_grid(images: list[Image.Image], out_path: Path, cols: int = 3) -> None:

    if len(images) == 0:
        raise ValueError("The list of images is empty.")

    if cols <= 0:
        raise ValueError("Number of columns must be a positive integer.")

    cell_w = max(image.width for image in images)
    cell_h = max(image.height for image in images)

    rows = math.ceil(len(images) / cols)

    canvas_w = cell_w * cols
    canvas_h = cell_h * rows

    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")

    for idx, image in enumerate(images):
        row = idx // cols
        col = idx % cols
        x_offset = col * cell_w
        y_offset = row * cell_h
        canvas.paste(image, (x_offset, y_offset))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=85)
