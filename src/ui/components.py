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

def _layer(size: float) -> pygame.Surface:
    side = max(4, int(size))
    return pygame.Surface((side, side), pygame.SRCALPHA)


def draw_glow(surface: pygame.Surface, center: Tuple[float, float], radius: float, color: Color,
              alpha: int = 90, rings: int = 5) -> None:
    """Halo suave (círculos concêntricos translúcidos)."""
    r = max(2.0, radius)
    layer = _layer(r * 2 + 4)
    c = layer.get_width() // 2
    for k in range(rings, 0, -1):
        rr = r * k / rings
        pygame.draw.circle(layer, (*color, int(alpha * (1 - k / (rings + 1)))), (c, c), max(1, int(rr)))
    surface.blit(layer, (center[0] - c, center[1] - c))


def draw_agent(surface: pygame.Surface, center: Tuple[float, float], radius: float,
               alive: bool = True, has_gold: bool = False, glow: float = 0.0,
               facing: Tuple[int, int] = (0, 1), mood: str = "normal", t: float = 0.0) -> None:
    """Explorador com capacete de mineiro; olhar segue ``facing`` e a expressão segue ``mood``.

    mood: normal | worried (percebe brisa/fedor) | happy (com o ouro/vitória) | dead
    """
    cx, cy = center
    r = max(5, int(radius))
    if not alive:
        mood = "dead"
    body = Palette.ACCENT if alive else Palette.TEXT_DIM
    dark = lerp_color(body, (10, 14, 20), 0.45)
    if alive and glow > 0:
        draw_glow(surface, (cx, cy), r * 1.9, Palette.ACCENT, int(70 * glow))
    # sombra e corpo com volume (gradiente radial simples)
    pygame.draw.ellipse(surface, (6, 9, 14), pygame.Rect(cx - r * 0.9, cy + r * 0.72, r * 1.8, r * 0.5))
    pygame.draw.circle(surface, dark, (cx, cy), r)
    for k, f in enumerate((0.92, 0.78, 0.62)):
        pygame.draw.circle(surface, lerp_color(dark, body, 0.55 + 0.15 * k),
                           (cx - r * 0.12 * k, cy - r * 0.1 * k), int(r * f))
    pygame.draw.circle(surface, Palette.TEXT, (cx, cy), r, max(2, r // 9))

    # capacete com lanterna (aponta para onde o agente olha)
    helmet = pygame.Rect(cx - r * 0.95, cy - r * 1.12, r * 1.9, r * 1.2)
    pygame.draw.arc(surface, (214, 160, 44) if alive else (110, 110, 110), helmet, 0.05, 3.09, max(3, r // 3))
    pygame.draw.line(surface, (150, 108, 24) if alive else (90, 90, 90),
                     (cx - r * 0.98, cy - r * 0.5), (cx + r * 0.98, cy - r * 0.5), max(2, r // 6))
    lamp = (cx + facing[1] * r * 0.32, cy - r * 0.92)
    if alive:
        draw_glow(surface, lamp, r * 0.75, (255, 230, 140), 120, rings=4)
        pygame.draw.circle(surface, (255, 244, 200), lamp, max(2, r // 6))
    else:
        pygame.draw.circle(surface, (80, 80, 80), lamp, max(2, r // 6))

    # olhos: pupilas seguem a direção; piscadas periódicas
    ex, ey = r * 0.36, cy - r * 0.08
    eye_r = max(2, int(r * 0.24))
    blink = alive and (t % 3.7) < 0.12
    for sx in (-1, 1):
        ecx = cx + sx * ex
        if mood == "dead":
            s = eye_r * 0.8
            pygame.draw.line(surface, Palette.BG, (ecx - s, ey - s), (ecx + s, ey + s), max(2, r // 8))
            pygame.draw.line(surface, Palette.BG, (ecx - s, ey + s), (ecx + s, ey - s), max(2, r // 8))
            continue
        if blink:
            pygame.draw.line(surface, Palette.BG, (ecx - eye_r, ey), (ecx + eye_r, ey), max(2, r // 9))
            continue
        pygame.draw.circle(surface, (245, 248, 252), (ecx, ey), eye_r)
        pupil = (ecx + facing[1] * eye_r * 0.4, ey + facing[0] * eye_r * 0.4)
        pygame.draw.circle(surface, Palette.BG, pupil, max(1, int(eye_r * 0.55)))
        pygame.draw.circle(surface, (255, 255, 255), (pupil[0] - eye_r * 0.2, pupil[1] - eye_r * 0.25),
                           max(1, int(eye_r * 0.18)))
        if mood == "worried":  # sobrancelhas inclinadas
            pygame.draw.line(surface, Palette.BG, (ecx - eye_r, ey - eye_r * 1.5 + sx * eye_r * 0.4),
                             (ecx + eye_r, ey - eye_r * 1.5 - sx * eye_r * 0.4), max(2, r // 10))

    # boca
    my, w = cy + r * 0.42, r * 0.34
    lw = max(2, r // 10)
    if mood == "happy":
        pygame.draw.arc(surface, Palette.BG, pygame.Rect(cx - w, my - w * 0.9, w * 2, w * 1.4), 3.4, 6.0, lw)
    elif mood == "worried":
        pygame.draw.ellipse(surface, Palette.BG, pygame.Rect(cx - w * 0.35, my - w * 0.2, w * 0.7, w * 0.55))
    elif mood == "dead":
        pygame.draw.line(surface, Palette.BG, (cx - w * 0.8, my + w * 0.2), (cx + w * 0.8, my), lw)
    else:
        pygame.draw.line(surface, Palette.BG, (cx - w * 0.6, my), (cx + w * 0.6, my), lw)
    if has_gold:
        draw_gold(surface, (cx + r * 0.95, cy + r * 0.55), r * 0.45, t=t)


def draw_gold(surface: pygame.Surface, center: Tuple[float, float], radius: float,
              t: Optional[float] = None) -> None:
    """Pepita lapidada com halo; com ``t`` as faíscas cintilam."""
    cx, cy = center
    r = max(3, radius)
    if t is not None:
        draw_glow(surface, (cx, cy), r * 2.0, Palette.GOLD, 70 + int(30 * math.sin(t * 4)))
    points = [(cx, cy - r), (cx + r * 0.8, cy - r * 0.2), (cx + r * 0.55, cy + r * 0.75),
              (cx - r * 0.55, cy + r * 0.75), (cx - r * 0.8, cy - r * 0.2)]
    pygame.draw.polygon(surface, Palette.GOLD, points)
    pygame.draw.polygon(surface, (255, 240, 190), [(cx, cy - r), (cx + r * 0.8, cy - r * 0.2), (cx, cy)])
    pygame.draw.polygon(surface, (214, 150, 30), [(cx, cy), (cx + r * 0.55, cy + r * 0.75), (cx - r * 0.55, cy + r * 0.75)])
    pygame.draw.polygon(surface, (150, 110, 20), points, max(1, int(r // 6)))
    if t is not None:
        for k in range(3):
            phase = (t * 1.6 + k * 0.33) % 1.0
            size = r * 0.45 * math.sin(phase * math.pi)
            if size < 1:
                continue
            ang = k * 2.1 + 0.6
            sx, sy = cx + math.cos(ang) * r * 1.15, cy + math.sin(ang) * r * 1.0
            pygame.draw.line(surface, (255, 250, 220), (sx - size, sy), (sx + size, sy), 1)
            pygame.draw.line(surface, (255, 250, 220), (sx, sy - size), (sx, sy + size), 1)


def draw_pit(surface: pygame.Surface, center: Tuple[float, float], radius: float) -> None:
    """Poço com borda de pedras, profundidade em camadas e sombra interna."""
    cx, cy = center
    r = max(4, radius)
    rect = pygame.Rect(0, 0, r * 2.1, r * 1.35)
    rect.center = (cx, cy)
    pygame.draw.ellipse(surface, (18, 14, 11), rect.inflate(r * 0.25, r * 0.2))
    layers = ((92, 70, 48), (64, 48, 34), (40, 30, 22), (22, 16, 12), (9, 7, 6), (2, 2, 2))
    for k, color in enumerate(layers):
        f = 1 - k * 0.15
        inner = pygame.Rect(0, 0, rect.width * f, rect.height * f)
        inner.center = (cx, cy + rect.height * 0.05 * k)  # o fundo desce: sensação de profundidade
        pygame.draw.ellipse(surface, color, inner)
    # sombra interna na borda superior
    shade = pygame.Rect(0, 0, rect.width * 0.86, rect.height * 0.5)
    shade.midtop = (cx, rect.y + rect.height * 0.06)
    pygame.draw.arc(surface, (6, 5, 4), shade, 0.2, 2.94, max(2, int(r // 5)))
    # pedras na borda
    for k in range(9):
        ang = k / 9 * math.tau + 0.3
        px, py = cx + math.cos(ang) * rect.width * 0.5, cy + math.sin(ang) * rect.height * 0.5
        s = r * (0.16 + 0.05 * (k % 3))
        pygame.draw.circle(surface, (112, 98, 84) if k % 2 else (88, 76, 64), (px, py), max(1, int(s)))
        pygame.draw.circle(surface, (140, 126, 110), (px - s * 0.3, py - s * 0.3), max(1, int(s * 0.4)))


def _wumpus_outline(cx: float, cy: float, r: float, breath: float) -> List[Tuple[float, float]]:
    points = []
    spikes = 22
    for k in range(spikes * 2):
        ang = k / (spikes * 2) * math.tau
        rr = r * (1.0 + 0.05 * breath) * (1.0 if k % 2 == 0 else 0.84)
        squash = 0.92 if math.sin(ang) < 0 else 1.0  # base achatada
        points.append((cx + math.cos(ang) * rr, cy + math.sin(ang) * rr * squash))
    return points


def draw_wumpus(surface: pygame.Surface, center: Tuple[float, float], radius: float, t: float = 0.0) -> None:
    """Monstro peludo com chifres, olhos brilhantes e presas; respira com ``t``."""
    cx, cy = center
    r = max(5, radius)
    breath = math.sin(t * 2.6)
    pygame.draw.ellipse(surface, (8, 4, 4), pygame.Rect(cx - r, cy + r * 0.7, r * 2, r * 0.45))
    for sx in (-1, 1):  # chifres curvos
        pygame.draw.polygon(surface, (214, 204, 180), [
            (cx + sx * r * 0.35, cy - r * 0.62), (cx + sx * r * 0.62, cy - r * 1.32),
            (cx + sx * r * 1.0, cy - r * 1.42), (cx + sx * r * 0.78, cy - r * 1.1),
            (cx + sx * r * 0.7, cy - r * 0.5)])
        pygame.draw.line(surface, (150, 140, 120), (cx + sx * r * 0.62, cy - r * 1.3),
                         (cx + sx * r * 0.52, cy - r * 0.8), max(1, int(r // 10)))
    outline = _wumpus_outline(cx, cy, r, breath)
    pygame.draw.polygon(surface, (70, 20, 26), outline)
    pygame.draw.polygon(surface, (122, 36, 44), _wumpus_outline(cx - r * 0.06, cy - r * 0.08, r * 0.82, breath))
    pygame.draw.circle(surface, (150, 52, 58), (cx - r * 0.22, cy - r * 0.3), int(r * 0.35))
    for sx in (-1, 1):  # olhos com brilho e pupila em fenda
        ex, ey = cx + sx * r * 0.36, cy - r * 0.2
        er = max(2, r * 0.22)
        draw_glow(surface, (ex, ey), er * 2.2, (255, 200, 60), 80, rings=3)
        pygame.draw.circle(surface, (255, 214, 70), (ex, ey), er)
        pygame.draw.ellipse(surface, (25, 8, 8), pygame.Rect(ex - er * 0.22, ey - er * 0.85, er * 0.44, er * 1.7))
        pygame.draw.line(surface, (40, 8, 10), (ex - sx * er * 1.3, ey - er * 1.3), (ex + sx * er * 0.6, ey - er * 0.9),
                         max(2, int(r // 8)))
    mouth = pygame.Rect(cx - r * 0.5, cy + r * 0.18, r * 1.0, r * 0.42 + r * 0.06 * breath)
    pygame.draw.ellipse(surface, (30, 6, 10), mouth)
    for k in (-1, 1):
        tx = cx + k * r * 0.24
        pygame.draw.polygon(surface, (245, 242, 230), [(tx - r * 0.1, mouth.y + 2), (tx + r * 0.1, mouth.y + 2),
                                                       (tx, mouth.y + r * 0.3)])
    for k in (-1, 1):  # garras
        bx = cx + k * r * 0.55
        for j in range(3):
            pygame.draw.line(surface, (230, 225, 210), (bx + (j - 1) * r * 0.1, cy + r * 0.78),
                             (bx + (j - 1) * r * 0.12, cy + r * 0.95), max(1, int(r // 12)))


def draw_wumpus_suspect(surface: pygame.Surface, center: Tuple[float, float], radius: float,
                        color: Color, t: float = 0.0) -> None:
    """Silhueta translúcida de ameaça (suspeita), sem os detalhes do monstro confirmado."""
    r = max(5, radius)
    layer = _layer(r * 3.4)
    c = layer.get_width() / 2
    breath = math.sin(t * 2.0)
    pygame.draw.polygon(layer, (12, 6, 8, 150), _wumpus_outline(c, c + r * 0.1, r, breath))
    for sx in (-1, 1):
        pygame.draw.polygon(layer, (12, 6, 8, 150), [
            (c + sx * r * 0.35, c - r * 0.52), (c + sx * r * 0.85, c - r * 1.3), (c + sx * r * 0.7, c - r * 0.4)])
    pygame.draw.polygon(layer, (*color, 120), _wumpus_outline(c, c + r * 0.1, r, breath), 2)
    pulse = int(110 + 80 * (math.sin(t * 3.0) + 1) / 2)
    for sx in (-1, 1):  # só dois pontos de luz: algo pode estar ali
        pygame.draw.circle(layer, (*color, pulse), (c + sx * r * 0.34, c - r * 0.12), max(2, int(r * 0.12)))
    surface.blit(layer, (center[0] - c, center[1] - c))


def draw_pit_suspect(surface: pygame.Surface, center: Tuple[float, float], radius: float, color: Color) -> None:
    """Contorno tracejado de um possível poço."""
    cx, cy = center
    r = max(4, radius)
    rect = pygame.Rect(0, 0, r * 2.0, r * 1.25)
    rect.center = (cx, cy)
    layer = _layer(r * 2.6)
    off = (layer.get_width() - rect.width) / 2, (layer.get_height() - rect.height) / 2
    local = pygame.Rect(off[0], off[1], rect.width, rect.height)
    pygame.draw.ellipse(layer, (0, 0, 0, 90), local)
    for k in range(12):
        a0 = k / 12 * math.tau
        pygame.draw.arc(layer, (*color, 200), local, a0, a0 + math.tau / 24, 2)
    surface.blit(layer, (cx - layer.get_width() / 2, cy - layer.get_height() / 2))


def draw_arrow(surface: pygame.Surface, tip: Tuple[float, float], direction: Tuple[int, int], length: float,
               color: Color = (236, 226, 200)) -> None:
    """Flecha com haste, ponta e penas, apontando para ``direction`` (linha, coluna)."""
    dy, dx = direction
    tx, ty = tip
    bx, by = tx - dx * length, ty - dy * length
    w = max(2, int(length / 14))
    pygame.draw.line(surface, color, (bx, by), (tx, ty), w)
    px, py = -dy, dx  # perpendicular
    head = length * 0.28
    pygame.draw.polygon(surface, (200, 210, 220), [
        (tx + dx * head * 0.3, ty + dy * head * 0.3),
        (tx - dx * head + px * head * 0.45, ty - dy * head + py * head * 0.45),
        (tx - dx * head - px * head * 0.45, ty - dy * head - py * head * 0.45)])
    for k in (0, 1):
        fx, fy = bx + dx * length * (0.08 + 0.1 * k), by + dy * length * (0.08 + 0.1 * k)
        for s in (-1, 1):
            pygame.draw.line(surface, Palette.DANGER, (fx, fy), (fx - dx * head * 0.5 + s * px * head * 0.45,
                                                                 fy - dy * head * 0.5 + s * py * head * 0.45), w)


def draw_check(surface: pygame.Surface, center: Tuple[float, float], size: float, color: Color) -> None:
    cx, cy = center
    s = max(4, size)
    width = max(2, int(s / 4))
    points = [(cx - s * 0.6, cy), (cx - s * 0.15, cy + s * 0.45), (cx + s * 0.65, cy - s * 0.5)]
    pygame.draw.lines(surface, color, False, points, width)
