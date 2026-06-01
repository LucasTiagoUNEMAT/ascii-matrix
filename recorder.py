from datetime import datetime
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONT_SIZE = 10
_CHAR_W = 6
_CHAR_H = 11
_COLOR_MAP = {
    "green": (0, 255, 70),
    "white": (255, 255, 255),
    "red": (255, 50, 50),
    "cyan": (0, 255, 255),
    "yellow": (255, 255, 0),
    "magenta": (255, 0, 255),
}


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


@lru_cache(maxsize=1)
def _font() -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("cour.ttf", _FONT_SIZE)
    except OSError:
        return ImageFont.load_default()


class VideoRecorder:
    """Grava frames ASCII renderizados como vídeo MP4."""

    def __init__(self, cols: int, rows: int, fps: float = 15.0, output_dir: str = "."):
        self.cols = cols
        self.rows = rows
        self.fps = fps
        self.output_dir = output_dir

        img_w = cols * _CHAR_W
        img_h = rows * _CHAR_H
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        path = str(Path(output_dir) / f"rec_{_timestamp()}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(path, fourcc, fps, (img_w, img_h))
        if not self.writer.isOpened():
            raise RuntimeError(f"Não foi possível criar o arquivo de vídeo: {path}")
        self.path = path
        self._font = _font()
        self._closed = False

    def write_frame(self, char_grid: np.ndarray, color_name: str = "green"):
        if self._closed:
            raise RuntimeError("Não é possível gravar após fechar o VideoRecorder")

        rows, cols = char_grid.shape
        if rows != self.rows or cols != self.cols:
            raise ValueError(
                f"Frame ASCII tem {cols}x{rows}, mas o gravador foi criado para {self.cols}x{self.rows}"
            )

        img_w = cols * _CHAR_W
        img_h = rows * _CHAR_H

        fg = _COLOR_MAP.get(color_name, _COLOR_MAP["green"])

        img = Image.new("RGB", (img_w, img_h), color=(0, 0, 0))
        draw = ImageDraw.Draw(img)

        for r in range(rows):
            line = "".join(str(ch) for ch in char_grid[r])
            draw.text((0, r * _CHAR_H), line, fill=fg, font=self._font)

        # Pillow RGB → OpenCV BGR
        frame_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        self.writer.write(frame_bgr)

    def stop(self) -> str:
        if not self._closed:
            self.writer.release()
            self._closed = True
        return self.path
