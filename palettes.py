PALETTES = {
    "ascii":   " .:-=+*#%@",
    "dense":   " .'`^\",:;Il!i><~+_-?][}{1)(|/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$",
    "unicode": " ░▒▓█",
    "kanji":   " 一二三四五六七八九十百千万億",
    "blocks":  " ▁▂▃▄▅▆▇█",
}

PALETTE_NAMES = list(PALETTES.keys())

COLOR_MODES = ["dynamic", "green", "red", "blue"]
FIXED_COLORS = {
    "green": (0, 255, 70),
    "red": (255, 55, 55),
    "blue": (75, 155, 255),
}


def get_palette(name: str) -> str:
    return PALETTES.get(name, PALETTES["ascii"])


def next_palette(current: str) -> str:
    idx = PALETTE_NAMES.index(current) if current in PALETTE_NAMES else 0
    return PALETTE_NAMES[(idx + 1) % len(PALETTE_NAMES)]


def next_color_mode(current: str) -> str:
    idx = COLOR_MODES.index(current) if current in COLOR_MODES else 0
    return COLOR_MODES[(idx + 1) % len(COLOR_MODES)]


def get_fixed_color(mode: str) -> tuple[int, int, int] | None:
    return FIXED_COLORS.get(mode)
