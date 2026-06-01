import cv2
import numpy as np
import pygame

from palettes import get_fixed_color

CHAR_W = 8
CHAR_H = 14
FONT_SIZE = 13
HUD_H = 20

# Cores do HUD
HUD_BG = (20, 20, 20)
HUD_FG = (0, 220, 0)
HUD_REC = (220, 0, 0)
HACKER_GREEN = (0, 255, 70)
_GLYPH_CACHE: dict[tuple[int, str, tuple[int, int, int]], pygame.Surface] = {}
_VIDEO_INPUT_SURFACES: dict[tuple[int, int], pygame.Surface] = {}
_VIDEO_SURFACES: dict[tuple[int, int], pygame.Surface] = {}
_MATRIX_OVERLAYS: dict[tuple[int, int], pygame.Surface] = {}
_MATRIX_TEXT_CACHE: dict[tuple, tuple[int, pygame.Surface]] = {}
_SCALED_CANVAS_CACHE: dict[tuple[tuple[int, int], tuple[int, int]], pygame.Surface] = {}


def canvas_size(cols: int, rows: int) -> tuple[int, int]:
    return cols * CHAR_W, rows * CHAR_H + HUD_H


def init_display(cols: int, rows: int) -> tuple:
    pygame.init()
    size = canvas_size(cols, rows)
    window = pygame.display.set_mode(size, pygame.RESIZABLE)
    pygame.display.set_caption("Espelho Hacker — ASCII Art")
    canvas = pygame.Surface(size).convert()
    font = pygame.font.SysFont("Courier New", FONT_SIZE, bold=False)
    hud_font = pygame.font.SysFont("Courier New", 11, bold=False)
    return window, canvas, font, hud_font


def resize_display(size: tuple[int, int]) -> pygame.Surface:
    width = max(1, int(size[0]))
    height = max(1, int(size[1]))
    return pygame.display.set_mode((width, height), pygame.RESIZABLE)


def present_canvas(window: pygame.Surface, canvas: pygame.Surface):
    window.fill((0, 0, 0))
    window_size = window.get_size()
    canvas_size = canvas.get_size()
    if window_size == canvas_size:
        window.blit(canvas, (0, 0))
        return

    win_w, win_h = window_size
    canvas_w, canvas_h = canvas_size
    scale = min(win_w / canvas_w, win_h / canvas_h)
    target_size = (max(1, int(canvas_w * scale)), max(1, int(canvas_h * scale)))
    cache_key = (canvas_size, target_size)
    scaled = _SCALED_CANVAS_CACHE.get(cache_key)
    if scaled is None:
        if len(_SCALED_CANVAS_CACHE) > 8:
            _SCALED_CANVAS_CACHE.clear()
        scaled = pygame.Surface(target_size).convert()
        _SCALED_CANVAS_CACHE[cache_key] = scaled

    pygame.transform.scale(canvas, target_size, scaled)
    window.blit(scaled, ((win_w - target_size[0]) // 2, (win_h - target_size[1]) // 2))


def render_frame(
    screen: pygame.Surface,
    font: pygame.font.Font,
    char_grid: np.ndarray,
    color_grid: np.ndarray | None,
    cols: int,
    rows: int,
    color_mode: str = "dynamic",
    intensity: np.ndarray | None = None,
):
    screen.fill((0, 0, 0), (0, 0, cols * CHAR_W, rows * CHAR_H))
    fixed_color = _char_color(color_mode, None, 0, 0) if get_fixed_color(color_mode) is not None else None
    if fixed_color is not None and intensity is None:
        rows_to_blit = []
        for r in range(rows):
            line = "".join(char_grid[r].tolist())
            if line.strip():
                rows_to_blit.append((font.render(line, True, fixed_color), (0, r * CHAR_H)))
        if rows_to_blit:
            screen.blits(rows_to_blit, 0)
        return

    glyph_blits = []
    for r, c in np.argwhere(char_grid != " "):
        ch = char_grid[r, c]
        pixel_intensity = 255 if intensity is None else int(intensity[r, c])
        color = _char_color(color_mode, color_grid, int(r), int(c), pixel_intensity)
        glyph_blits.append((_glyph(font, ch, color), (int(c) * CHAR_W, int(r) * CHAR_H)))
    if glyph_blits:
        screen.blits(glyph_blits, 0)


def _quantize_color(color: tuple[int, int, int]) -> tuple[int, int, int]:
    return tuple(min(255, max(0, ((int(channel) + 8) // 16) * 16)) for channel in color)


def _glyph(font: pygame.font.Font, ch: str, color: tuple[int, int, int]) -> pygame.Surface:
    if len(_GLYPH_CACHE) > 8192:
        _GLYPH_CACHE.clear()

    key = (id(font), ch, _quantize_color(color))
    surf = _GLYPH_CACHE.get(key)
    if surf is None:
        surf = font.render(ch, True, key[2]).convert_alpha()
        _GLYPH_CACHE[key] = surf
    return surf


def _char_color(
    color_mode: str,
    color_grid: np.ndarray | None,
    row: int,
    col: int,
    intensity: int = 255,
) -> tuple[int, int, int]:
    strength = max(0, min(255, int(intensity))) / 255.0
    fixed = get_fixed_color(color_mode)

    if fixed is not None:
        scale = 0.18 + 0.82 * strength
        color = tuple(int(channel * scale) for channel in fixed)
        if strength > 0.92:
            color = tuple(min(255, int(channel * 0.55 + 255 * 0.45)) for channel in color)
        return color

    if color_grid is None:
        base = (0, 230, 70)
    else:
        base = (
            int(color_grid[row, col, 0]),
            int(color_grid[row, col, 1]),
            int(color_grid[row, col, 2]),
        )

    if intensity >= 255:
        return base

    scale = 0.32 + 0.95 * strength
    lift = 38 * strength
    return tuple(min(255, int(channel * scale + lift)) for channel in base)


def _matrix_color(
    color_mode: str,
    color_grid: np.ndarray | None,
    row: int,
    col: int,
    intensity: int,
) -> tuple[int, int, int]:
    fixed = get_fixed_color(color_mode)
    if fixed is not None:
        return _char_color(color_mode, color_grid, row, col, intensity)

    strength = max(0, min(255, int(intensity))) / 255.0
    bg_luma = 0
    if color_grid is not None:
        bg_luma = (
            0.2126 * int(color_grid[row, col, 0])
            + 0.7152 * int(color_grid[row, col, 1])
            + 0.0722 * int(color_grid[row, col, 2])
        )

    glow = max(strength, bg_luma / 255.0 * 0.55)
    color = (
        int(HACKER_GREEN[0] * (0.12 + 0.88 * glow)),
        int(HACKER_GREEN[1] * (0.22 + 0.78 * glow)),
        int(HACKER_GREEN[2] * (0.16 + 0.84 * glow)),
    )
    if strength > 0.92:
        color = (180, 255, 205)
    return color


def _expanded_alpha(person_mask: np.ndarray, cols: int, rows: int) -> np.ndarray:
    return np.repeat(
        np.repeat(person_mask.astype(np.uint8) * 255, CHAR_H, axis=0),
        CHAR_W,
        axis=1,
    )[: rows * CHAR_H, : cols * CHAR_W]


def _video_surface(
    frame_rgb: np.ndarray,
    size: tuple[int, int],
    alpha: np.ndarray | None = None,
    smooth_scale: bool = False,
) -> pygame.Surface:
    surface = _VIDEO_SURFACES.get(size)
    if surface is None:
        surface = pygame.Surface(size, pygame.SRCALPHA, 32)
        _VIDEO_SURFACES[size] = surface

    frame_size = (frame_rgb.shape[1], frame_rgb.shape[0])
    source = _VIDEO_INPUT_SURFACES.get(frame_size)
    if source is None:
        source = pygame.Surface(frame_size, pygame.SRCALPHA, 32)
        _VIDEO_INPUT_SURFACES[frame_size] = source

    source_view = pygame.surfarray.pixels3d(source)
    source_view[:, :, :] = frame_rgb.transpose(1, 0, 2)
    del source_view

    source_alpha = None
    dest_alpha = None
    if alpha is not None:
        if alpha.shape[:2] == (frame_size[1], frame_size[0]):
            source_alpha = alpha
        elif alpha.shape[:2] == (size[1], size[0]):
            dest_alpha = alpha
        else:
            dest_alpha = _fit_alpha(alpha, size)

    source_alpha_view = pygame.surfarray.pixels_alpha(source)
    if source_alpha is None:
        source_alpha_view[:, :] = 255
    else:
        source_alpha_view[:, :] = source_alpha.T
    del source_alpha_view

    win_w, win_h = size
    if frame_size == size:
        surface.fill((0, 0, 0, 0))
        surface.blit(source, (0, 0))
    elif smooth_scale:
        pygame.transform.smoothscale(source, size, surface)
    else:
        pygame.transform.scale(source, size, surface)

    if dest_alpha is not None:
        alpha_view = pygame.surfarray.pixels_alpha(surface)
        alpha_view[:, :] = dest_alpha[:win_h, :win_w].T
        del alpha_view
    return surface


def _matrix_overlay(size: tuple[int, int]) -> pygame.Surface:
    surface = _MATRIX_OVERLAYS.get(size)
    if surface is None:
        surface = pygame.Surface(size, pygame.SRCALPHA, 32)
        _MATRIX_OVERLAYS[size] = surface
    surface.fill((0, 0, 0, 0))
    return surface


def _fit_alpha(alpha: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    if alpha.shape[:2] == (height, width):
        return alpha
    return cv2.resize(alpha, size, interpolation=cv2.INTER_LINEAR)


def _matrix_text_color(color_mode: str) -> tuple[int, int, int]:
    return get_fixed_color(color_mode) or HACKER_GREEN


def _matrix_row_blits(
    font: pygame.font.Font,
    matrix_chars: np.ndarray,
    matrix_intensity: np.ndarray | None,
    color_mode: str,
    min_intensity: int,
) -> list[tuple[pygame.Surface, tuple[int, int]]]:
    visible_chars = matrix_chars
    if matrix_intensity is not None:
        visible_chars = np.where(matrix_intensity >= min_intensity, matrix_chars, " ")

    color = _matrix_text_color(color_mode)
    row_blits = []
    for row, chars in enumerate(visible_chars):
        line = "".join(chars.tolist())
        if line.strip():
            row_blits.append((font.render(line, True, color), (0, row * CHAR_H)))
    return row_blits


def _apply_cell_alpha(surface: pygame.Surface, intensity: np.ndarray, size: tuple[int, int]):
    width, height = size
    alpha = np.repeat(
        np.repeat(np.ascontiguousarray(intensity, dtype=np.uint8), CHAR_H, axis=0),
        CHAR_W,
        axis=1,
    )[:height, :width]
    alpha_view = pygame.surfarray.pixels_alpha(surface)
    np.minimum(alpha_view, alpha.T, out=alpha_view)
    del alpha_view


def _matrix_text_surface(
    font: pygame.font.Font,
    size: tuple[int, int],
    matrix_chars: np.ndarray,
    matrix_intensity: np.ndarray | None,
    color_mode: str,
    min_intensity: int,
    revision: int | None,
) -> pygame.Surface:
    cache_key = (
        id(font),
        id(matrix_chars),
        id(matrix_intensity),
        color_mode,
        min_intensity,
        size,
    )
    cached = _MATRIX_TEXT_CACHE.get(cache_key)
    if cached is not None and revision is not None and cached[0] == revision:
        return cached[1]

    surface = cached[1] if cached is not None else pygame.Surface(size, pygame.SRCALPHA, 32)
    surface.fill((0, 0, 0, 0))
    row_blits = _matrix_row_blits(font, matrix_chars, matrix_intensity, color_mode, min_intensity)
    if row_blits:
        surface.blits(row_blits, 0)
    if matrix_intensity is not None:
        _apply_cell_alpha(surface, matrix_intensity, size)

    if revision is not None:
        _MATRIX_TEXT_CACHE[cache_key] = (revision, surface)
    return surface


def render_matrix_bg(
    screen: pygame.Surface,
    font: pygame.font.Font,
    bg_chars: np.ndarray,
    person_mask: np.ndarray,
    frame_rgb: np.ndarray,
    cols: int,
    rows: int,
    person_alpha: np.ndarray | None = None,
    bg_intensity: np.ndarray | None = None,
    bg_color_grid: np.ndarray | None = None,
    color_mode: str = "dynamic",
    matrix_revision: int | None = None,
    smooth_video: bool = False,
):
    """
    Renderiza efeito Matrix no fundo + vídeo real na área da pessoa.
    - Fundo: caracteres ASCII em verde Matrix
    - Pessoa: vídeo original com máscara alfa em pixels
    """
    win_w = cols * CHAR_W
    win_h = rows * CHAR_H
    screen.fill((0, 0, 0), (0, 0, win_w, win_h))

    text_surface = _matrix_text_surface(
        font,
        (win_w, win_h),
        bg_chars,
        bg_intensity,
        color_mode,
        10,
        matrix_revision,
    )
    screen.blit(text_surface, (0, 0))

    if person_alpha is None:
        person_alpha = _expanded_alpha(person_mask, cols, rows)

    screen.blit(_video_surface(frame_rgb, (win_w, win_h), person_alpha, smooth_video), (0, 0))


def render_matrix_person(
    screen: pygame.Surface,
    font: pygame.font.Font,
    matrix_chars: np.ndarray,
    person_mask: np.ndarray,
    frame_rgb: np.ndarray,
    cols: int,
    rows: int,
    person_alpha: np.ndarray | None = None,
    matrix_intensity: np.ndarray | None = None,
    matrix_color_grid: np.ndarray | None = None,
    color_mode: str = "dynamic",
    matrix_revision: int | None = None,
    smooth_video: bool = False,
):
    """
    Renderiza webcam normal no fundo + silhueta da pessoa em Matrix.
    """
    win_w = cols * CHAR_W
    win_h = rows * CHAR_H
    screen.blit(_video_surface(frame_rgb, (win_w, win_h), smooth_scale=smooth_video), (0, 0))

    if person_alpha is None:
        person_alpha = _expanded_alpha(person_mask, cols, rows)
    else:
        person_alpha = _fit_alpha(person_alpha, (win_w, win_h))

    matrix_surf = _matrix_overlay((win_w, win_h))
    text_surface = _matrix_text_surface(
        font,
        (win_w, win_h),
        matrix_chars,
        matrix_intensity,
        color_mode,
        12,
        matrix_revision,
    )
    matrix_surf.blit(text_surface, (0, 0))

    alpha_view = pygame.surfarray.pixels_alpha(matrix_surf)
    np.minimum(alpha_view, person_alpha[:win_h, :win_w].T, out=alpha_view)
    del alpha_view
    screen.blit(matrix_surf, (0, 0))


def render_hud(
    screen: pygame.Surface,
    hud_font: pygame.font.Font,
    cols: int,
    rows: int,
    palette: str,
    effect: str,
    color_mode: str,
    recording: bool,
    fps: float,
    matrix_quality: str | None = None,
):
    y = rows * CHAR_H
    w = cols * CHAR_W
    pygame.draw.rect(screen, HUD_BG, (0, y, w, HUD_H))

    rec_tag = "  [REC]" if recording else ""
    matrix_tag = f"  [m]perfil:{matrix_quality}" if matrix_quality else ""
    text = (
        f" [p]paleta:{palette}  [e]efeito:{effect}  [c]cor:{color_mode}  "
        f"[s]PNG  [v]SVG  [r]gravar  [w]câmera{matrix_tag}  [q]sair"
        f"  {fps:.1f}fps{rec_tag}"
    )
    surf = hud_font.render(text, True, HUD_REC if recording else HUD_FG)
    screen.blit(surf, (0, y + 3))
