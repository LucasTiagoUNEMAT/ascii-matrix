from functools import lru_cache

import cv2
import numpy as np


@lru_cache(maxsize=None)
def _palette_array(palette: str) -> np.ndarray:
    return np.array(tuple(palette), dtype="<U1")


def frame_to_ascii(
    frame: np.ndarray,
    cols: int,
    rows: int,
    palette: str,
    density: float = 1.0,
    flip: bool = True,
    include_color_grid: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """
    Converte um frame BGR em grade ASCII, mapa de intensidade e grade de cores RGB.

    Retorna:
        char_grid  — array 2D de strings (shape: rows x cols)
        intensity  — array 2D uint8 com intensidade normalizada (0-255)
        color_grid — array 3D uint8 (rows x cols x 3) com cores RGB por célula,
                     ou None quando include_color_grid=False
    """
    # Espelha horizontalmente para efeito de espelho (webcam)
    if flip:
        frame = cv2.flip(frame, 1)

    # PDI 1: Conversão para escala de cinza
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # PDI 2: Redimensionamento para dimensões da grade
    # Ajuste de aspecto: células de caractere são ~1.75x mais altas que largas
    target_cols = max(1, int(cols * density))
    target_rows = max(1, int(rows * density))
    resized = cv2.resize(gray, (target_cols, target_rows), interpolation=cv2.INTER_AREA)

    # Se density != 1.0, redimensiona de volta para cols x rows
    if target_cols != cols or target_rows != rows:
        resized = cv2.resize(resized, (cols, rows), interpolation=cv2.INTER_NEAREST)

    # PDI 3: Mapeamento de intensidade → índice de caractere (vetorização NumPy)
    n = len(palette)
    indices = (resized.astype(np.uint16) * n // 256).clip(0, n - 1).astype(np.uint8)

    # Monta grade de caracteres via lookup vetorizado
    palette_arr = _palette_array(palette)
    char_grid = palette_arr[indices]

    # PDI 4: Grade de cores RGB — só é necessária no modo de cor dinâmica.
    color_grid = None
    if include_color_grid:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        color_grid = cv2.resize(frame_rgb, (cols, rows), interpolation=cv2.INTER_AREA)

    return char_grid, resized, color_grid
