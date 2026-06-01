"""
Espelho Hacker — ASCII Art / Efeito Matrix em tempo real
Trilha 5 | PDI 2026/1 | UNEMAT Rondonópolis
"""
import argparse
import sys
import time

import cv2
import pygame

from capture import WebcamCapture
from effects import MATRIX_MASK_PROFILES, MatrixBgEffect, RainEffect, apply_glitch, apply_scanlines, next_effect
from exporter import export_png, export_svg
from palettes import get_palette, next_color_mode, next_palette
from pipeline import frame_to_ascii
from profiler import FrameProfiler
from recorder import VideoRecorder
from renderer import (
    CHAR_H,
    CHAR_W,
    init_display,
    present_canvas,
    render_frame,
    render_hud,
    render_matrix_bg,
    render_matrix_person,
    resize_display,
)

COLS = 120
ROWS = 56
MATRIX_EFFECTS = {"matrix_bg", "matrix_person"}
MATRIX_QUALITY_NAMES = tuple(MATRIX_MASK_PROFILES)


def next_matrix_quality(current: str) -> str:
    idx = MATRIX_QUALITY_NAMES.index(current) if current in MATRIX_QUALITY_NAMES else 1
    return MATRIX_QUALITY_NAMES[(idx + 1) % len(MATRIX_QUALITY_NAMES)]


def parse_args():
    p = argparse.ArgumentParser(description="Espelho Hacker — ASCII Art Matrix")
    p.add_argument("--palette", default="ascii",
                   choices=["ascii", "dense", "unicode", "kanji", "blocks"])
    p.add_argument("--effect", default="none",
                   choices=["none", "rain", "glitch", "scanlines", "matrix_bg", "matrix_person"])
    p.add_argument("--density", type=float, default=1.0,
                   help="Fator de amostragem 0.5–2.0 (padrão 1.0)")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--max-camera-index", type=int, default=8,
                   help="Maior índice de câmera a testar ao trocar com W")
    p.add_argument("--camera-width", type=int, default=640,
                   help="Largura solicitada para a câmera")
    p.add_argument("--camera-height", type=int, default=480,
                   help="Altura solicitada para a câmera")
    p.add_argument("--camera-fps", type=int, default=60,
                   help="FPS solicitado para a câmera")
    p.add_argument("--fps-limit", type=int, default=60,
                   help="Limite de renderização; use 0 para benchmark sem limite")
    p.add_argument("--sync-capture", action="store_true",
                   help="Lê a câmera no loop principal em vez de usar o frame mais recente")
    p.add_argument("--matrix-quality", default="balanced",
                   choices=MATRIX_QUALITY_NAMES,
                   help="Perfil de custo/precisão da máscara Matrix")
    p.add_argument("--segment-mode", default="live",
                   choices=["image", "video", "live"],
                   help="Modo MediaPipe nos efeitos Matrix")
    p.add_argument("--segment-width", type=int, default=-1,
                   help="Largura da segmentação Matrix; -1 usa o perfil, 0 usa o frame inteiro")
    p.add_argument("--segment-every", type=int, default=0,
                   help="Sobrescreve o intervalo de segmentação dos perfis Matrix")
    p.add_argument("--matrix-rain-every", type=int, default=4,
                   help="Avança a chuva Matrix a cada N frames renderizados")
    p.add_argument("--profile", action="store_true",
                   help="Imprime tempos médios/p95 do pipeline em execução")
    return p.parse_args()


def main():
    args = parse_args()

    palette_name = args.palette
    effect_name = args.effect
    matrix_quality = args.matrix_quality
    color_mode = "dynamic"
    density = max(0.5, min(2.0, args.density))
    fps_limit = max(0, args.fps_limit)
    segment_every_override = max(1, args.segment_every) if args.segment_every else None

    rain: RainEffect | None = None
    matrix_bg: MatrixBgEffect | None = None
    matrix_frame_count = 0
    recorder: VideoRecorder | None = None
    recording = False

    def close_matrix_effect():
        nonlocal matrix_bg, matrix_frame_count
        if matrix_bg is not None:
            matrix_bg.close()
            matrix_bg = None
        matrix_frame_count = 0

    def shutdown():
        nonlocal recorder, recording
        if recording and recorder:
            recorder.stop()
            recorder = None
            recording = False
        close_matrix_effect()
        pygame.quit()

    window, screen, font, hud_font = init_display(COLS, ROWS)
    clock = pygame.time.Clock()
    profiler = FrameProfiler(args.profile)

    fps = 0.0
    fps_counter = 0
    fps_time = time.time()

    status_msg = ""
    status_until = 0.0

    cam_index = args.camera

    try:
        cam = WebcamCapture(
            cam_index,
            max_probe_index=args.max_camera_index,
            width=max(1, args.camera_width),
            height=max(1, args.camera_height),
            fps=max(1, args.camera_fps),
            threaded=not args.sync_capture,
        )
    except RuntimeError:
        print(f"Erro: não foi possível abrir a câmera {args.camera}.")
        print(f"Para usar outra câmera: python main.py --camera 1")
        pygame.quit()
        sys.exit(1)

    if args.profile:
        cam_width, cam_height, cam_fps = cam.negotiated_settings()
        capture_mode = "sync" if args.sync_capture else "latest"
        print(
            f"[profile] camera={cam_index} requested={args.camera_width}x{args.camera_height}@{args.camera_fps} "
            f"negotiated={cam_width}x{cam_height}@{cam_fps:.1f} capture={capture_mode}"
        )

    with cam:
        while True:
            now = time.time()

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    shutdown()
                    return

                elif event.type == pygame.VIDEORESIZE:
                    window = resize_display(event.size)

                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_q:
                        shutdown()
                        return

                    elif event.key == pygame.K_p:
                        palette_name = next_palette(palette_name)

                    elif event.key == pygame.K_e:
                        previous_effect = effect_name
                        effect_name = next_effect(effect_name)
                        rain = None
                        if previous_effect in MATRIX_EFFECTS and effect_name not in MATRIX_EFFECTS:
                            close_matrix_effect()
                        elif previous_effect not in MATRIX_EFFECTS and effect_name in MATRIX_EFFECTS:
                            matrix_frame_count = 0

                    elif event.key == pygame.K_c:
                        color_mode = next_color_mode(color_mode)
                        status_msg = f"Cor dos caracteres: {color_mode}"
                        status_until = now + 2

                    elif event.key == pygame.K_m:
                        matrix_quality = next_matrix_quality(matrix_quality)
                        close_matrix_effect()
                        status_msg = f"Perfil Matrix: {matrix_quality}"
                        status_until = now + 2

                    elif event.key == pygame.K_PLUS or event.key == pygame.K_EQUALS:
                        density = min(2.0, round(density + 0.1, 1))

                    elif event.key == pygame.K_MINUS:
                        density = max(0.5, round(density - 0.1, 1))

                    elif event.key == pygame.K_w:
                        next_idx = cam.switch_to_next_camera()
                        if next_idx is not None:
                            cam_index = next_idx
                            if matrix_bg is not None:
                                matrix_bg.reset_mask()
                            status_msg = f"Câmera: {cam_index}"
                        else:
                            status_msg = "Nenhuma outra câmera disponível"
                        status_until = now + 3

                    elif event.key == pygame.K_s:
                        frame = cam.read()
                        if frame is not None:
                            palette = get_palette(palette_name)
                            grid, _, _ = frame_to_ascii(
                                frame,
                                COLS,
                                ROWS,
                                palette,
                                density,
                                include_color_grid=False,
                            )
                            path = export_png(grid, "white")
                            status_msg = f"PNG salvo: {path}"
                            status_until = now + 3

                    elif event.key == pygame.K_v:
                        frame = cam.read()
                        if frame is not None:
                            palette = get_palette(palette_name)
                            grid, _, _ = frame_to_ascii(
                                frame,
                                COLS,
                                ROWS,
                                palette,
                                density,
                                include_color_grid=False,
                            )
                            path = export_svg(grid, "white")
                            status_msg = f"SVG salvo: {path}"
                            status_until = now + 3

                    elif event.key == pygame.K_r:
                        if not recording:
                            try:
                                recorder = VideoRecorder(COLS, ROWS, fps=15.0)
                            except RuntimeError as exc:
                                recorder = None
                                status_msg = str(exc)
                                status_until = now + 4
                            else:
                                recording = True
                                status_msg = "Gravando... pressione R para parar"
                                status_until = now + 3
                        else:
                            path = recorder.stop()
                            recorder = None
                            recording = False
                            status_msg = f"Vídeo salvo: {path}"
                            status_until = now + 4

            # Captura e pipeline PDI
            with profiler.measure("capture"):
                frame = cam.read()
            if frame is None:
                clock.tick(fps_limit)
                continue

            # Efeito matrix_bg: renderização especial (pessoa real + fundo Matrix)
            if effect_name in ("matrix_bg", "matrix_person"):
                if matrix_bg is None:
                    try:
                        matrix_bg = MatrixBgEffect(
                            COLS,
                            ROWS,
                            quality=matrix_quality,
                            segment_mode=args.segment_mode,
                            segment_width=args.segment_width,
                        )
                    except Exception as exc:
                        effect_name = "none"
                        status_msg = f"Matrix indisponível: {exc}"
                        status_until = now + 4
                        continue

                with profiler.measure("matrix_prep"):
                    matrix_frame = cv2.flip(frame, 1)
                    frame_rgb = cv2.cvtColor(matrix_frame, cv2.COLOR_BGR2RGB)
                matrix_frame_count += 1
                if matrix_bg.quality == "ultra":
                    pixel_size = (COLS * CHAR_W, ROWS * CHAR_H)
                else:
                    pixel_size = (frame_rgb.shape[1], frame_rgb.shape[0])
                segment_every = segment_every_override or matrix_bg.segment_every
                with profiler.measure("segment_poll"):
                    matrix_bg.poll_latest_mask(pixel_size)
                if matrix_frame_count == 1 or matrix_frame_count % segment_every == 0:
                    with profiler.measure("segment_submit"):
                        matrix_bg.update_mask(frame_rgb, pixel_size)
                    if matrix_bg.last_segment_ms:
                        profiler.add_sample("segment_model", matrix_bg.last_segment_ms)
                rain_every = max(1, args.matrix_rain_every)
                with profiler.measure("matrix_rain"):
                    if matrix_frame_count == 1 or matrix_frame_count % rain_every == 0:
                        matrix_bg.apply_bg_rain()
                with profiler.measure("render"):
                    smooth_video = matrix_bg.quality == "ultra"
                    if effect_name == "matrix_bg":
                        render_matrix_bg(screen, font, matrix_bg.bg_chars, matrix_bg.person_mask,
                                         frame_rgb, COLS, ROWS, matrix_bg.person_alpha,
                                         matrix_bg.bg_intensity, None, color_mode,
                                         matrix_bg.frame_count, smooth_video)
                    else:
                        render_matrix_person(screen, font, matrix_bg.bg_chars, matrix_bg.person_mask,
                                             frame_rgb, COLS, ROWS, matrix_bg.person_alpha,
                                             matrix_bg.bg_intensity, None, color_mode,
                                             matrix_bg.frame_count, smooth_video)
            else:
                palette = get_palette(palette_name)
                with profiler.measure("ascii_pipeline"):
                    char_grid, intensity, color_grid = frame_to_ascii(
                        frame,
                        COLS,
                        ROWS,
                        palette,
                        density,
                        include_color_grid=color_mode == "dynamic",
                    )

                # Efeitos de pós-processamento
                with profiler.measure("effect"):
                    if effect_name == "rain":
                        if rain is None:
                            rain = RainEffect(COLS, ROWS)
                        else:
                            rain.resize(COLS, ROWS)
                        char_grid, intensity = rain.apply(char_grid, intensity)
                    elif effect_name == "glitch":
                        char_grid, intensity, color_grid = apply_glitch(char_grid, intensity, color_grid)
                    elif effect_name == "scanlines":
                        char_grid, intensity, color_grid = apply_scanlines(char_grid, intensity, color_grid)

                # Gravação
                if recording and recorder is not None:
                    with profiler.measure("record"):
                        recorder.write_frame(char_grid, "white")

                with profiler.measure("render"):
                    render_intensity = intensity if color_mode != "dynamic" and effect_name == "scanlines" else None
                    render_frame(screen, font, char_grid, color_grid, COLS, ROWS, color_mode, render_intensity)
            render_hud(
                screen,
                hud_font,
                COLS,
                ROWS,
                palette_name,
                effect_name,
                color_mode,
                recording,
                fps,
                matrix_quality,
            )

            # Status temporário
            if now < status_until:
                hud_font_surf = hud_font.render(f" {status_msg} ", True, (255, 255, 0))
                screen.blit(hud_font_surf, (COLS * CHAR_W // 2 - hud_font_surf.get_width() // 2,
                                            ROWS * CHAR_H // 2))

            with profiler.measure("display"):
                present_canvas(window, screen)
                pygame.display.flip()

            # FPS
            fps_counter += 1
            if now - fps_time >= 1.0:
                fps = fps_counter / (now - fps_time)
                fps_counter = 0
                fps_time = now
            profiler.maybe_report(fps, effect_name)

            clock.tick(fps_limit)

    shutdown()


if __name__ == "__main__":
    main()
