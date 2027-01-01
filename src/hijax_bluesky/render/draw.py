"""From shapes to pixels, with Pillow (extra ``render``).

The positions are cut to integers and the width of a line is measured along an axis, as ``pygame.draw``
does. Pillow draws the edges of circles and polygons in another way than pygame, so a picture is not equal to
that of BlueSky Gym in each pixel.
"""

import numpy as np

from . import need, scene


def draw(size, shapes):
    """Give the picture of ``shapes`` as an RGB ``PIL.Image``. size: (width, height) in pixels."""
    need("PIL")
    from PIL import Image, ImageDraw
    image = Image.new("RGB", size, scene.SKY_BLUE)
    region, part, pen, left, top = None, image, ImageDraw.Draw(image), 0, 0
    for shape in shapes:
        if shape.clip != region:
            if region is not None:
                image.paste(part, (left, top))
            region = shape.clip
            left, top, width, height = (0, 0, *size) if region is None else region
            part = image if region is None else image.crop((left, top, left + width, top + height))
            pen = ImageDraw.Draw(part)
        _shape(pen, shape, left, top)
    if region is not None:
        image.paste(part, (left, top))
    return image


def _shape(pen, shape, left, top):
    color, width = shape.color, shape.width
    v = [int(x) for x in shape.values]
    if shape.kind == "circle":
        x, y, r = v[0] - left, v[1] - top, v[2]
        if r > 0:
            box = (x - r, y - r, x + r - 1, y + r - 1)
            pen.ellipse(box, fill=None if width else color, outline=color, width=max(width, 1))
        return
    if shape.kind == "rect":
        box = (v[0] - left, v[1] - top, v[0] - left + v[2] - 1, v[1] - top + v[3] - 1)
        pen.rectangle(box, fill=None if width else color, outline=color, width=max(width, 1))
        return
    points = [(x - left, y - top) for x, y in zip(v[::2], v[1::2])]
    if shape.kind == "polygon" and not width:
        pen.polygon(points, fill=color, outline=color)
        return
    for start, end in zip(points, points[1:] + (points[:1] if shape.kind == "polygon" else [])):
        _line(pen, start, end, color, width)


def _line(pen, start, end, color, width):
    (x1, y1), (x2, y2) = start, end
    if width == 1:
        pen.line((x1, y1, x2, y2), fill=color)
        return
    low, high = (width - 1) // 2, width // 2
    if abs(x2 - x1) > abs(y2 - y1):
        corners = [(x1, y1 - low), (x2, y2 - low), (x2, y2 + high), (x1, y1 + high)]
    else:
        corners = [(x1 - low, y1), (x2 - low, y2), (x2 + high, y2), (x1 + high, y1)]
    pen.polygon(corners, fill=color, outline=color)


def picture(name, frame, map, side_alt=None):
    """Give the picture of a frame as an array ``[height, width, 3]``, uint8. Arguments: ``scene.shapes``."""
    return np.array(draw(scene.size(name), scene.shapes(name, frame, map, side_alt)), np.uint8)
