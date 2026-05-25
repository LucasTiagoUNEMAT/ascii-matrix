from dataclasses import dataclass
from pathlib import Path
import random
import threading
import time

import cv2
import numpy as np

EFFECT_NAMES = ["none", "rain", "glitch", "scanlines", "matrix_bg", "matrix_person"]
MATRIX_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ@#$%&*+-=<>[]{}()|/\\"


def next_effect(current: str) -> str:
    idx = EFFECT_NAMES.index(current) if current in EFFECT_NAMES else 0
    return EFFECT_NAMES[(idx + 1) % len(EFFECT_NAMES)]


# --- Chuva digital ---

class RainEffect:
    """Sobreposição de colunas de caracteres caindo (efeito Matrix)."""

    RAIN_CHARS = MATRIX_CHARS

    def __init__(self, cols: int, rows: int):
        self.cols = cols
        self.rows = rows
        # Posição atual de cada coluna de chuva
        self.positions = np.random.randint(0, rows, size=cols)
        # Velocidade de cada coluna (frames por passo)
        self.speeds = np.random.randint(1, 4, size=cols)
        self.frame_count = 0

    def resize(self, cols: int, rows: int):
        if cols != self.cols or rows != self.rows:
            self.__init__(cols, rows)

    def apply(self, char_grid: np.ndarray, intensity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.frame_count += 1
        grid = char_grid.copy()
        rows, cols = grid.shape

        for c in range(min(cols, self.cols)):
            if self.frame_count % self.speeds[c] == 0:
                r = int(self.positions[c]) % rows
                grid[r, c] = random.choice(self.RAIN_CHARS)
                self.positions[c] = (self.positions[c] + 1) % rows

        return grid, intensity


# --- Glitch ---

def apply_glitch(
    char_grid: np.ndarray,
    intensity: np.ndarray,
    color_grid: np.ndarray | None = None,
    probability: float = 0.04,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Desloca linhas aleatórias horizontalmente (chars e cores juntos)."""
    grid = char_grid.copy()
    rows, cols = grid.shape
    mask = np.random.random(rows) < probability
    shifts = np.random.randint(-cols // 4, cols // 4, size=rows)

    colors = color_grid.copy() if color_grid is not None else None

    for r in np.where(mask)[0]:
        grid[r] = np.roll(grid[r], shifts[r])
        if colors is not None:
            colors[r] = np.roll(colors[r], shifts[r], axis=0)

    return grid, intensity, colors


# --- Scanlines ---

def apply_scanlines(
    char_grid: np.ndarray,
    intensity: np.ndarray,
    color_grid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Escurece linhas pares para simular scanlines de CRT."""
    intens = intensity.copy()
    intens[::2] = (intens[::2].astype(np.uint16) * 60 // 100).clip(0, 255).astype(np.uint8)

    colors = color_grid.copy() if color_grid is not None else None
    if colors is not None:
        colors[::2] = (colors[::2].astype(np.uint16) * 60 // 100).clip(0, 255).astype(np.uint8)

    return char_grid, intens, colors


# --- Matrix Background (MediaPipe ImageSegmenter) ---


@dataclass(frozen=True)
class MatrixMaskProfile:
    segment_every: int
    mask_threshold: float
    hysteresis: float
    edge_feather: float
    temporal_smoothing: float
    morphology_kernel: int
    open_iterations: int
    close_iterations: int
    alpha_blur_kernel: int


MATRIX_MASK_PROFILES = {
    "fast": MatrixMaskProfile(
        segment_every=1,
        mask_threshold=0.52,
        hysteresis=0.0,
        edge_feather=0.08,
        temporal_smoothing=0.0,
        morphology_kernel=3,
        open_iterations=0,
        close_iterations=0,
        alpha_blur_kernel=1,
    ),
    "balanced": MatrixMaskProfile(
        segment_every=1,
        mask_threshold=0.52,
        hysteresis=0.0,
        edge_feather=0.08,
        temporal_smoothing=0.0,
        morphology_kernel=3,
        open_iterations=0,
        close_iterations=0,
        alpha_blur_kernel=1,
    ),
    "quality": MatrixMaskProfile(
        segment_every=1,
        mask_threshold=0.51,
        hysteresis=0.02,
        edge_feather=0.08,
        temporal_smoothing=0.10,
        morphology_kernel=3,
        open_iterations=0,
        close_iterations=1,
        alpha_blur_kernel=5,
    ),
}

class MatrixBgEffect:
    """
    Fundo com chuva Matrix + pessoa em vídeo real.
    Usa MediaPipe ImageSegmenter (selfie_segmenter.tflite) para separar pessoa/fundo.
    """

    RAIN_CHARS = MATRIX_CHARS
    MODEL_PATH = "selfie_segmenter.tflite"

    def __init__(
        self,
        cols: int,
        rows: int,
        quality: str = "balanced",
        segment_mode: str = "live",
        segment_width: int = 320,
    ):
        import mediapipe as mp
        from mediapipe.tasks.python.vision import ImageSegmenter, ImageSegmenterOptions, RunningMode
        from mediapipe.tasks.python.core.base_options import BaseOptions

        self.cols = cols
        self.rows = rows
        self.quality = quality if quality in MATRIX_MASK_PROFILES else "balanced"
        self.profile = MATRIX_MASK_PROFILES[self.quality]
        self.segment_mode = segment_mode if segment_mode in ("image", "video", "live") else "video"
        self.segment_width = max(0, segment_width)
        self._mp = mp
        self._result_lock = threading.Lock()
        self._pending_confidence: np.ndarray | None = None
        self._smoothed_confidence: np.ndarray | None = None
        self._last_timestamp_ms = 0
        self.segment_requests = 0
        self.segment_results = 0
        self.last_segment_ms = 0.0

        model_path = str(Path(__file__).parent / self.MODEL_PATH)
        running_modes = {
            "image": RunningMode.IMAGE,
            "video": RunningMode.VIDEO,
            "live": RunningMode.LIVE_STREAM,
        }
        option_kwargs = {
            "base_options": BaseOptions(model_asset_path=model_path),
            "running_mode": running_modes[self.segment_mode],
            "output_category_mask": True,
            "output_confidence_masks": True,
        }
        if self.segment_mode == "live":
            option_kwargs["result_callback"] = self._on_segment_result
        options = ImageSegmenterOptions(**option_kwargs)
        self.segmenter = ImageSegmenter.create_from_options(options)

        self._rng = np.random.default_rng()
        self._rain_chars = np.array(tuple(self.RAIN_CHARS), dtype="<U1")
        self._fade_lut = (np.arange(256, dtype=np.uint16) * 82 // 100).astype(np.uint8)
        self._trail_cache: dict[int, np.ndarray] = {}
        self.positions = self._rng.integers(0, rows, size=cols)
        self.speeds = self._rng.integers(1, 3, size=cols)
        self.trail_lengths = self._rng.integers(10, 24, size=cols)
        self.frame_count = 0
        self.bg_chars = np.full((rows, cols), " ", dtype="<U1")
        self.bg_intensity = np.zeros((rows, cols), dtype=np.uint8)
        self.person_mask: np.ndarray = np.zeros((rows, cols), dtype=bool)
        self.person_alpha: np.ndarray | None = None
        self.segment_every = self.profile.segment_every
        self.mask_threshold = self.profile.mask_threshold
        self.edge_feather = self.profile.edge_feather
        self._morph_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.profile.morphology_kernel, self.profile.morphology_kernel),
        )

    def resize(self, cols: int, rows: int):
        if cols != self.cols or rows != self.rows:
            self.close()
            self.__init__(cols, rows, self.quality, self.segment_mode, self.segment_width)

    def close(self):
        self.segmenter.close()

    def reset_mask(self):
        self.person_mask = np.zeros((self.rows, self.cols), dtype=bool)
        self.person_alpha = None
        self._smoothed_confidence = None
        with self._result_lock:
            self._pending_confidence = None

    def _next_timestamp_ms(self) -> int:
        timestamp_ms = time.perf_counter_ns() // 1_000_000
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms
        return timestamp_ms

    @staticmethod
    def _extract_confidence(result) -> np.ndarray | None:
        if result.confidence_masks:
            masks = result.confidence_masks
            mask = masks[0] if len(masks) == 1 else masks[-1]
            confidence = mask.numpy_view().copy().astype(np.float32, copy=False)
            if confidence.size and confidence.max() > 1.0:
                confidence /= 255.0
            return confidence

        if result.category_mask is not None:
            category_mask = result.category_mask.numpy_view().copy()
            labels = np.unique(category_mask)
            if len(labels) > 1:
                return (category_mask == labels[-1]).astype(np.float32)
            return category_mask.astype(np.float32)

        return None

    def _on_segment_result(self, result, _output_image, _timestamp_ms: int):
        confidence = self._extract_confidence(result)
        if confidence is None:
            return

        with self._result_lock:
            self._pending_confidence = confidence
        self.segment_results += 1

    def update_mask(self, frame_rgb: np.ndarray, pixel_size: tuple[int, int] | None = None) -> bool:
        """Submits or runs segmentation for a frame and updates the latest mask."""
        if self.segment_width and frame_rgb.shape[1] > self.segment_width:
            segment_height = max(1, round(frame_rgb.shape[0] * self.segment_width / frame_rgb.shape[1]))
            frame_rgb = cv2.resize(
                frame_rgb,
                (self.segment_width, segment_height),
                interpolation=cv2.INTER_AREA,
            )
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=frame_rgb)
        timestamp_ms = self._next_timestamp_ms()
        self.segment_requests += 1

        if self.segment_mode == "live":
            self.segmenter.segment_async(mp_image, timestamp_ms)
            return False

        started = time.perf_counter()
        if self.segment_mode == "video":
            result = self.segmenter.segment_for_video(mp_image, timestamp_ms)
        else:
            result = self.segmenter.segment(mp_image)
        self.last_segment_ms = (time.perf_counter() - started) * 1000.0

        confidence = self._extract_confidence(result)
        if confidence is None:
            self.reset_mask()
            return False

        self.segment_results += 1
        self._apply_confidence(confidence, pixel_size)
        return True

    def poll_latest_mask(self, pixel_size: tuple[int, int] | None = None) -> bool:
        with self._result_lock:
            confidence = self._pending_confidence
            self._pending_confidence = None

        if confidence is None:
            return False

        self._apply_confidence(confidence, pixel_size)
        return True

    def _smooth_confidence(self, confidence: np.ndarray) -> np.ndarray:
        confidence = np.ascontiguousarray(confidence, dtype=np.float32)
        previous = self._smoothed_confidence
        previous_weight = self.profile.temporal_smoothing
        if previous is not None and previous.shape == confidence.shape and previous_weight > 0.0:
            confidence = cv2.addWeighted(confidence, 1.0 - previous_weight, previous, previous_weight, 0.0)

        self._smoothed_confidence = confidence
        return confidence

    def _clean_binary_mask(self, mask_u8: np.ndarray) -> np.ndarray:
        if self.profile.close_iterations:
            mask_u8 = cv2.morphologyEx(
                mask_u8,
                cv2.MORPH_CLOSE,
                self._morph_kernel,
                iterations=self.profile.close_iterations,
            )
        if self.profile.open_iterations:
            mask_u8 = cv2.morphologyEx(
                mask_u8,
                cv2.MORPH_OPEN,
                self._morph_kernel,
                iterations=self.profile.open_iterations,
            )
        return mask_u8

    def _apply_confidence(self, confidence: np.ndarray, pixel_size: tuple[int, int] | None):
        confidence = self._smooth_confidence(confidence)
        cleaned_mask = self._clean_binary_mask(
            (confidence >= self.mask_threshold).astype(np.uint8) * 255
        )
        mask_small = cv2.resize(cleaned_mask, (self.cols, self.rows), interpolation=cv2.INTER_AREA)
        person_mask = mask_small >= 128
        if self.person_mask.shape == person_mask.shape and self.profile.hysteresis:
            confidence_small = cv2.resize(
                confidence,
                (self.cols, self.rows),
                interpolation=cv2.INTER_AREA,
            )
            keep_threshold = max(0.0, self.mask_threshold - self.profile.hysteresis)
            person_mask |= self.person_mask & (confidence_small >= keep_threshold)
        self.person_mask = person_mask

        if pixel_size is None:
            self.person_alpha = mask_small
            return

        confidence_pixels = cv2.resize(confidence, pixel_size, interpolation=cv2.INTER_LINEAR)
        low = self.mask_threshold - self.edge_feather / 2
        high = self.mask_threshold + self.edge_feather / 2
        alpha = np.clip((confidence_pixels - low) / (high - low), 0.0, 1.0)
        blur_kernel = self.profile.alpha_blur_kernel
        if blur_kernel > 1:
            alpha = cv2.GaussianBlur(alpha, (blur_kernel, blur_kernel), 0)
        self.person_alpha = (alpha * 255).astype(np.uint8)

    def apply_bg_rain(self):
        """Avança a chuva Matrix nas células de fundo."""
        self.frame_count += 1
        self.bg_intensity[:] = self._fade_lut[self.bg_intensity]

        for c in range(self.cols):
            if self.frame_count % self.speeds[c] == 0:
                head = int(self.positions[c]) % self.rows
                trail_len = int(self.trail_lengths[c])
                offsets = np.arange(trail_len)
                rows = (head - offsets) % self.rows
                values = self._trail_cache.get(trail_len)
                if values is None:
                    values = np.maximum(18, 255 - offsets * 220 // trail_len).astype(np.uint8)
                    self._trail_cache[trail_len] = values
                self.bg_intensity[rows, c] = np.maximum(self.bg_intensity[rows, c], values)

                refresh = self._rng.random(trail_len) < 0.22
                refresh[0] = True
                refresh_rows = rows[refresh]
                char_ids = self._rng.integers(0, len(self._rain_chars), size=len(refresh_rows))
                self.bg_chars[refresh_rows, c] = self._rain_chars[char_ids]

                self.positions[c] = (self.positions[c] + 1) % self.rows
                if self.positions[c] % self.rows == 0:
                    self.speeds[c] = self._rng.integers(1, 3)
                    self.trail_lengths[c] = self._rng.integers(10, 24)
