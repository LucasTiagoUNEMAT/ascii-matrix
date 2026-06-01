from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import svgwrite
from PIL import Image, ImageDraw, ImageFont

_FONT_SIZE = 10
_CHAR_W = 6
_CHAR_H = 11
_COLOR_MAP_RGB = {
    "green": (0, 255, 70),
    "white": (255, 255, 255),
    "red": (255, 50, 50),
    "cyan": (0, 255, 255),
    "yellow": (255, 255, 0),
    "magenta": (255, 0, 255),
}
_COLOR_MAP_SVG = {
    "green": "#00ff46",
    "white": "#ffffff",
    "red": "#ff3232",
    "cyan": "#00ffff",
    "yellow": "#ffff00",
    "magenta": "#ff00ff",
}


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


@lru_cache(maxsize=1)
def _font() -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("cour.ttf", _FONT_SIZE)
    except OSError:
        return ImageFont.load_default()


def _output_path(output_dir: str, suffix: str) -> Path:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"frame_{_timestamp()}.{suffix}"


def export_png(
    char_grid: np.ndarray,
    color_name: str = "green",
    output_dir: str = ".",
) -> str:
    """Renderiza a grade ASCII como imagem PNG usando Pillow."""
    rows, cols = char_grid.shape
    img_w = cols * _CHAR_W
    img_h = rows * _CHAR_H

    img = Image.new("RGB", (img_w, img_h), color=(0, 0, 0))
    draw = ImageDraw.Draw(img)

    fg = _COLOR_MAP_RGB.get(color_name, _COLOR_MAP_RGB["green"])
    font = _font()

    for r in range(rows):
        line = "".join(str(ch) for ch in char_grid[r])
        draw.text((0, r * _CHAR_H), line, fill=fg, font=font)

    path = _output_path(output_dir, "png")
    img.save(str(path))
    return str(path)


def export_svg(
    char_grid: np.ndarray,
    color_name: str = "green",
    output_dir: str = ".",
) -> str:
    """Exporta a grade ASCII como SVG vetorial."""
    rows, cols = char_grid.shape
    svg_w = cols * _CHAR_W
    svg_h = rows * _CHAR_H

    fg = _COLOR_MAP_SVG.get(color_name, _COLOR_MAP_SVG["green"])

    path = _output_path(output_dir, "svg")
    dwg = svgwrite.Drawing(str(path), size=(f"{svg_w}px", f"{svg_h}px"))
    dwg.add(dwg.rect(insert=(0, 0), size=("100%", "100%"), fill="black"))

    for r in range(rows):
        line = "".join(str(ch) for ch in char_grid[r])
        dwg.add(dwg.text(
            line,
            insert=(0, r * _CHAR_H + _CHAR_H),
            fill=fg,
            font_size=f"{_FONT_SIZE}px",
            font_family="monospace",
        ))

    dwg.save()
    return str(path)
