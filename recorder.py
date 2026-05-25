from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

_FONT_SIZE = 10
_CHAR_W = 6
_CHAR_H = 11


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


class VideoRecorder:
    """Grava frames ASCII renderizados como vídeo MP4."""

    def __init__(self, cols: int, rows: int, fps: float = 15.0, output_dir: str = "."):
        self.cols = cols
        self.rows = rows
        self.fps = fps
        self.output_dir = output_dir

        img_w = cols * _CHAR_W
        img_h = rows * _CHAR_H
        path = str(Path(output_dir) / f"rec_{_timestamp()}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(path, fourcc, fps, (img_w, img_h))
        self.path = path

    def write_frame(self, char_grid: np.ndarray, color_name: str = "green"):
        from PIL import Image, ImageDraw, ImageFont

        rows, cols = char_grid.shape
        img_w = cols * _CHAR_W
        img_h = rows * _CHAR_H

        color_map = {
            "green":   (0, 255, 70),
            "white":   (255, 255, 255),
            "red":     (255, 50, 50),
            "cyan":    (0, 255, 255),
            "yellow":  (255, 255, 0),
            "magenta": (255, 0, 255),
        }
        fg = color_map.get(color_name, (0, 255, 70))

        img = Image.new("RGB", (img_w, img_h), color=(0, 0, 0))
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("cour.ttf", _FONT_SIZE)
        except OSError:
            font = ImageFont.load_default()

        for r in range(rows):
            line = "".join(str(ch) for ch in char_grid[r])
            draw.text((0, r * _CHAR_H), line, fill=fg, font=font)

        # Pillow RGB → OpenCV BGR
        frame_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        self.writer.write(frame_bgr)

    def stop(self) -> str:
        self.writer.release()
        return self.path
