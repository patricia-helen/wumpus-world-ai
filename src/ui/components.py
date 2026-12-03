"""Componentes visuais reutilizáveis: paleta, fontes, botões e glifos do tabuleiro."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import pygame

from .view_state import KnowledgeState

Color = Tuple[int, int, int]


class Palette:
    BG: Color = (13, 17, 23)
    SURFACE: Color = (22, 27, 34)
    SURFACE_ALT: Color = (30, 37, 46)
    BORDER: Color = (48, 54, 61)
    TEXT: Color = (230, 237, 243)
    TEXT_MUTED: Color = (139, 148, 158)
    TEXT_DIM: Color = (84, 92, 102)

    ACCENT: Color = (88, 166, 255)
    SUCCESS: Color = (63, 185, 80)
    WARNING: Color = (210, 153, 34)
    DANGER: Color = (248, 81, 73)
    GOLD: Color = (255, 204, 77)
    DEBUG: Color = (219, 97, 162)

    BREEZE: Color = (121, 192, 255)
    STENCH: Color = (163, 214, 94)
    GLITTER: Color = (255, 204, 77)
    BUMP: Color = (255, 166, 87)
    SCREAM: Color = (255, 123, 114)


@dataclass(frozen=True)
class CellStyle:
    fill: Color
    accent: Color
    label: str


CELL_STYLES: Dict[str, CellStyle] = {
    KnowledgeState.UNKNOWN: CellStyle((30, 35, 44), (84, 92, 102), "Desconhecida"),
    KnowledgeState.VISITED: CellStyle((28, 62, 98), (88, 166, 255), "Visitada"),
    KnowledgeState.SAFE: CellStyle((24, 66, 42), (63, 185, 80), "Segura"),
    KnowledgeState.POSSIBLE_PIT: CellStyle((88, 60, 18), (210, 153, 34), "Possível poço"),
    KnowledgeState.POSSIBLE_WUMPUS: CellStyle((96, 30, 38), (248, 81, 73), "Possível Wumpus"),
}

PERCEPT_STYLES: Sequence[Tuple[str, str, str, Color]] = (
    # chave, rótulo, sigla, cor
    ("breeze", "Brisa", "B", Palette.BREEZE),
    ("stench", "Fedor", "F", Palette.STENCH),
    ("glitter", "Brilho", "O", Palette.GLITTER),
    ("bump", "Colisão", "C", Palette.BUMP),
    ("scream", "Grito", "G", Palette.SCREAM),
)


# ----------------------------------------------------------------------------
# Fontes e texto
# ----------------------------------------------------------------------------

class FontBook:
    """Cache de fontes. ``SysFont`` é caro, então cada tamanho é criado uma vez."""

    SANS = "segoeui,inter,helveticaneue,helvetica,arial,dejavusans"
    MONO = "cascadiamono,consolas,menlo,dejavusansmono,couriernew"

    def __init__(self) -> None:
        self._cache: Dict[Tuple[str, int, bool], pygame.font.Font] = {}

    def get(self, size: int, bold: bool = False, mono: bool = False) -> pygame.font.Font:
        family = self.MONO if mono else self.SANS
        key = (family, size, bold)
        if key not in self._cache:
            self._cache[key] = pygame.font.SysFont(family, size, bold=bold)
        return self._cache[key]


# A chave guarda o próprio objeto Font (não id()): ids são reaproveitados após a coleta
# de lixo, o que faria uma fonte nova receber imagens renderizadas por outra.
_TEXT_CACHE: Dict[Tuple[pygame.font.Font, str, Color], pygame.Surface] = {}
_TEXT_CACHE_LIMIT = 4096


def render_text(text: str, font: pygame.font.Font, color: Color) -> pygame.Surface:
    """Renderiza texto com cache: o tabuleiro redesenha os mesmos rótulos a cada frame."""
    key = (font, text, tuple(color))
    image = _TEXT_CACHE.get(key)
    if image is None:
        if len(_TEXT_CACHE) >= _TEXT_CACHE_LIMIT:
            _TEXT_CACHE.clear()
        image = _TEXT_CACHE[key] = font.render(text, True, color)
    return image


def draw_text(surface: pygame.Surface, text: str, font: pygame.font.Font, color: Color,
              pos: Tuple[int, int], anchor: str = "topleft") -> pygame.Rect:
    image = render_text(text, font, color)
    rect = image.get_rect(**{anchor: pos})
    surface.blit(image, rect)
    return rect


def wrap_text(text: str, font: pygame.font.Font, max_width: int) -> List[str]:
    lines: List[str] = []
    for paragraph in text.splitlines() or [""]:
        current = ""
        for word in paragraph.split():
            candidate = f"{current} {word}".strip()
            if font.size(candidate)[0] <= max_width or not current:
                current = candidate
            else:
                lines.append(current)
                current = word
        lines.append(current)
    return lines


def wrap_limited(text: str, font: pygame.font.Font, max_width: int, max_lines: int) -> List[str]:
    """Quebra o texto em até ``max_lines`` linhas; a última recebe reticências se houver corte."""
    lines = wrap_text(text, font, max_width)
    if len(lines) <= max_lines:
        return lines
    kept = lines[:max_lines]
    kept[-1] = fit_text(kept[-1] + " " + lines[max_lines], font, max_width)
    if not kept[-1].endswith("…"):
        kept[-1] = fit_text(kept[-1] + " …", font, max_width)
    return kept


def fit_text(text: str, font: pygame.font.Font, max_width: int) -> str:
    if font.size(text)[0] <= max_width:
        return text
    while text and font.size(text + "…")[0] > max_width:
        text = text[:-1]
    return text + "…"


# ----------------------------------------------------------------------------
# Primitivas
# ----------------------------------------------------------------------------

def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_color(a: Color, b: Color, t: float) -> Color:
    t = max(0.0, min(1.0, t))
    return (round(lerp(a[0], b[0], t)), round(lerp(a[1], b[1], t)), round(lerp(a[2], b[2], t)))


def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1 - (1 - t) ** 3


def draw_alpha_rect(surface: pygame.Surface, rect: pygame.Rect, color: Color, alpha: int,
                    radius: int = 0, width: int = 0) -> None:
    layer = pygame.Surface(rect.size, pygame.SRCALPHA)
    pygame.draw.rect(layer, (*color, alpha), layer.get_rect(), width, border_radius=radius)
    surface.blit(layer, rect.topleft)


def draw_card(surface: pygame.Surface, rect: pygame.Rect, fonts: FontBook,
              title: Optional[str] = None, title_color: Color = Palette.TEXT_MUTED) -> pygame.Rect:
    """Desenha um painel arredondado e devolve a área interna útil."""
    pygame.draw.rect(surface, Palette.SURFACE, rect, border_radius=12)
    pygame.draw.rect(surface, Palette.BORDER, rect, 1, border_radius=12)
    inner = rect.inflate(-28, -24)
    if title:
        draw_text(surface, title.upper(), fonts.get(12, bold=True), title_color, inner.topleft)
        inner.y += 24
        inner.height -= 24
    return inner


def draw_pill(surface: pygame.Surface, text: str, font: pygame.font.Font, color: Color,
              pos: Tuple[int, int], anchor: str = "topleft", filled: bool = False) -> pygame.Rect:
    w, h = font.size(text)
    rect = pygame.Rect(0, 0, w + 20, h + 8)
    setattr(rect, anchor, pos)
    if filled:
        pygame.draw.rect(surface, color, rect, border_radius=rect.height // 2)
        draw_text(surface, text, font, Palette.BG, rect.center, "center")
    else:
        draw_alpha_rect(surface, rect, color, 40, radius=rect.height // 2)
        pygame.draw.rect(surface, color, rect, 1, border_radius=rect.height // 2)
        draw_text(surface, text, font, color, rect.center, "center")
    return rect


def draw_dashed_rect(surface: pygame.Surface, color: Color, rect: pygame.Rect,
                     dash: int = 10, gap: int = 6, width: int = 2) -> None:
    edges = (
        (rect.topleft, rect.topright), (rect.topright, rect.bottomright),
        (rect.bottomright, rect.bottomleft), (rect.bottomleft, rect.topleft),
    )
    for (x1, y1), (x2, y2) in edges:
        length = math.hypot(x2 - x1, y2 - y1)
        if length == 0:
            continue
        dx, dy = (x2 - x1) / length, (y2 - y1) / length
        d = 0.0
        while d < length:
            e = min(d + dash, length)
            pygame.draw.line(surface, color, (x1 + dx * d, y1 + dy * d), (x1 + dx * e, y1 + dy * e), width)
            d = e + gap


# ----------------------------------------------------------------------------
# Botão
# ----------------------------------------------------------------------------

@dataclass
class Button:
    """Botão que devolve um identificador de ação ao ser clicado."""

    label: str
    action: str
    shortcut: str = ""
    variant: str = "default"  # default | primary | danger | toggle
    enabled: bool = True
    active: bool = False
    rect: pygame.Rect = field(default_factory=lambda: pygame.Rect(0, 0, 0, 0))

    def handle_event(self, event: pygame.event.Event) -> Optional[str]:
        if (self.enabled and event.type == pygame.MOUSEBUTTONDOWN and event.button == 1
                and self.rect.collidepoint(event.pos)):
            return self.action
        return None

    def _colors(self) -> Tuple[Color, Color, Color]:
        if not self.enabled:
            return Palette.SURFACE_ALT, Palette.BORDER, Palette.TEXT_DIM
        if self.variant == "primary":
            return Palette.ACCENT, Palette.ACCENT, Palette.BG
        if self.variant == "danger":
            return (60, 28, 32), Palette.DANGER, Palette.DANGER
        if self.variant == "toggle" and self.active:
            return (70, 34, 58), Palette.DEBUG, Palette.DEBUG
        return Palette.SURFACE_ALT, Palette.BORDER, Palette.TEXT

    def draw(self, surface: pygame.Surface, fonts: FontBook, mouse_pos: Tuple[int, int]) -> None:
        fill, border, text_color = self._colors()
        if self.enabled and self.rect.collidepoint(mouse_pos):
            fill = lerp_color(fill, (255, 255, 255), 0.12)
        pygame.draw.rect(surface, fill, self.rect, border_radius=8)
        pygame.draw.rect(surface, border, self.rect, 1, border_radius=8)
        font = fonts.get(14, bold=True)
        if self.shortcut and self.rect.height >= 34:
            offset = 6 if self.rect.height < 40 else 7
            draw_text(surface, self.label, font, text_color, (self.rect.centerx, self.rect.centery - offset), "center")
            hint_color = lerp_color(text_color, fill, 0.4)
            draw_text(surface, self.shortcut, fonts.get(11), hint_color,
                      (self.rect.centerx, self.rect.centery + offset + 3), "center")
        else:
            draw_text(surface, self.label, font, text_color, self.rect.center, "center")


# ----------------------------------------------------------------------------
# Glifos do tabuleiro (desenhados com primitivas para não depender de assets)
# ----------------------------------------------------------------------------

def draw_agent(surface: pygame.Surface, center: Tuple[float, float], radius: float,
               alive: bool = True, has_gold: bool = False, glow: float = 0.0) -> None:
    cx, cy = center
    r = max(4, int(radius))
    body = Palette.ACCENT if alive else Palette.TEXT_DIM
    if alive and glow > 0:
        halo = pygame.Surface((r * 4, r * 4), pygame.SRCALPHA)
        pygame.draw.circle(halo, (*Palette.ACCENT, int(60 * glow)), (r * 2, r * 2), int(r * 1.6))
        surface.blit(halo, (cx - r * 2, cy - r * 2))
    pygame.draw.circle(surface, (10, 14, 20), (cx, cy + r * 0.12), r)
    pygame.draw.circle(surface, body, (cx, cy), r)
    pygame.draw.circle(surface, Palette.TEXT, (cx, cy), r, max(2, r // 8))
    eye_dx, eye_y, eye_r = r * 0.35, cy - r * 0.15, max(2, r // 6)
    if alive:
        for sx in (-1, 1):
            pygame.draw.circle(surface, Palette.BG, (cx + sx * eye_dx, eye_y), eye_r)
    else:
        s = eye_r * 1.3
        for sx in (-1, 1):
            ex = cx + sx * eye_dx
            pygame.draw.line(surface, Palette.BG, (ex - s, eye_y - s), (ex + s, eye_y + s), 2)
            pygame.draw.line(surface, Palette.BG, (ex - s, eye_y + s), (ex + s, eye_y - s), 2)
    if has_gold:
        draw_gold(surface, (cx + r * 0.85, cy - r * 0.85), r * 0.5)


def draw_gold(surface: pygame.Surface, center: Tuple[float, float], radius: float) -> None:
    cx, cy = center
    r = max(3, radius)
    points = [(cx, cy - r), (cx + r * 0.8, cy), (cx, cy + r), (cx - r * 0.8, cy)]
    pygame.draw.polygon(surface, Palette.GOLD, points)
    pygame.draw.polygon(surface, (255, 240, 190), [(cx, cy - r), (cx + r * 0.8, cy), (cx, cy)])
    pygame.draw.polygon(surface, (150, 110, 20), points, max(1, int(r // 6)))


def draw_pit(surface: pygame.Surface, center: Tuple[float, float], radius: float) -> None:
    cx, cy = center
    r = max(4, radius)
    rect = pygame.Rect(0, 0, r * 2, r * 1.3)
    rect.center = (cx, cy)
    pygame.draw.ellipse(surface, (60, 45, 30), rect)
    for k, color in enumerate(((25, 20, 16), (8, 6, 5))):
        inner = rect.inflate(-rect.width * 0.25 * (k + 1), -rect.height * 0.25 * (k + 1))
        pygame.draw.ellipse(surface, color, inner)


def draw_wumpus(surface: pygame.Surface, center: Tuple[float, float], radius: float) -> None:
    cx, cy = center
    r = max(5, radius)
    horn = r * 0.55
    for sx in (-1, 1):
        pygame.draw.polygon(surface, (200, 190, 170), [
            (cx + sx * r * 0.45, cy - r * 0.6), (cx + sx * r * 0.95, cy - r - horn * 0.3),
            (cx + sx * r * 0.75, cy - r * 0.35)])
    pygame.draw.circle(surface, (122, 36, 44), (cx, cy), r)
    pygame.draw.circle(surface, (70, 18, 24), (cx, cy), r, max(2, int(r // 7)))
    for sx in (-1, 1):
        pygame.draw.circle(surface, (255, 220, 80), (cx + sx * r * 0.38, cy - r * 0.2), max(2, r * 0.18))
        pygame.draw.circle(surface, (20, 10, 10), (cx + sx * r * 0.38, cy - r * 0.2), max(1, r * 0.08))
    mouth_y = cy + r * 0.35
    pygame.draw.line(surface, (30, 8, 10), (cx - r * 0.5, mouth_y), (cx + r * 0.5, mouth_y), max(2, int(r // 8)))
    for k in (-1, 1):
        tx = cx + k * r * 0.25
        pygame.draw.polygon(surface, (240, 240, 230), [(tx - r * 0.1, mouth_y), (tx + r * 0.1, mouth_y), (tx, mouth_y + r * 0.22)])


def draw_check(surface: pygame.Surface, center: Tuple[float, float], size: float, color: Color) -> None:
    cx, cy = center
    s = max(4, size)
    width = max(2, int(s / 4))
    points = [(cx - s * 0.6, cy), (cx - s * 0.15, cy + s * 0.45), (cx + s * 0.65, cy - s * 0.5)]
    pygame.draw.lines(surface, color, False, points, width)
