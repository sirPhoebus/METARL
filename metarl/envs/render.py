from typing import Tuple, Optional
from PIL import Image, ImageDraw
import io
import base64


def _to_base64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def draw_grid(
    size: int,
    agent: Tuple[int, int],
    goal: Tuple[int, int],
    *,
    key: Optional[Tuple[int, int]] = None,
    door: Optional[Tuple[int, int]] = None,
    walls: Optional[set] = None,
    tile: int = 24,
) -> str:
    W = H = size * tile
    img = Image.new("RGB", (W, H), color=(255, 255, 255))
    dr = ImageDraw.Draw(img)

    # draw grid lines
    for i in range(size + 1):
        dr.line([(i * tile, 0), (i * tile, H)], fill=(200, 200, 200), width=1)
        dr.line([(0, i * tile), (W, i * tile)], fill=(200, 200, 200), width=1)

    # walls/door
    if walls:
        for (x, y) in walls:
            _rect_fill(dr, x, y, tile, (0, 0, 0))
    if door is not None:
        _rect_fill(dr, door[0], door[1], tile, (0, 0, 0))

    # goal
    _rect_fill(dr, goal[0], goal[1], tile, (220, 30, 30))

    # key
    if key is not None:
        _rect_fill(dr, key[0], key[1], tile, (240, 200, 0))

    # agent
    _rect_fill(dr, agent[0], agent[1], tile, (30, 90, 220))

    return _to_base64_png(img)


def _rect_fill(dr: ImageDraw.ImageDraw, x: int, y: int, tile: int, color: Tuple[int, int, int]):
    left = y * tile
    top = x * tile
    dr.rectangle([(left + 1, top + 1), (left + tile - 1, top + tile - 1)], fill=color)

