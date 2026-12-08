"""Efeitos visuais de curta duração (movimento, ouro, flecha, grito, abate, vitória).

Regra de isolamento: os efeitos são derivados só da transição entre dois snapshots
usando a ação executada, a posição do agente, as percepções e o mapa mental
(``Snapshot.knowledge``). As chaves ocultas do mundo (poços, Wumpus, ouro) nunca são
lidas aqui: a flecha voa sempre até a parede e o abate só é marcado numa célula se o
próprio agente tinha aquele Wumpus como confirmado e deixou de considerá-lo.

Os efeitos vivem no relógio da interface (``ViewOptions.time``) e têm duração própria:
não interferem no passo lógico da simulação e continuam visíveis em velocidade alta.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

import pygame

from .components import (
    FontBook, Palette, draw_alpha_rect, draw_arrow, draw_glow, draw_text, ease_out_cubic, lerp_color,
)
from .view_state import KnowledgeState, Position, Snapshot

# A partir deste risco o agente tem o perigo como confirmado (igual ao renderer).
CONFIRMED_RISK = 0.999

SHOT_DIRECTIONS: Dict[str, Tuple[int, int]] = {
    "ATIRAR_PARA_CIMA": (-1, 0), "ATIRAR_PARA_BAIXO": (1, 0),
    "ATIRAR_PARA_ESQUERDA": (0, -1), "ATIRAR_PARA_DIREITA": (0, 1),
    "SHOOT_UP": (-1, 0), "SHOOT_DOWN": (1, 0), "SHOOT_LEFT": (0, -1), "SHOOT_RIGHT": (0, 1),
}
MOVE_DIRECTIONS: Dict[str, Tuple[int, int]] = {
    "SUBIR": (-1, 0), "DESCER": (1, 0), "IR_A_ESQUERDA": (0, -1), "IR_A_DIREITA": (0, 1),
    "MOVE_UP": (-1, 0), "MOVE_DOWN": (1, 0), "MOVE_LEFT": (0, -1), "MOVE_RIGHT": (0, 1),
}
GRAB_ACTIONS = ("PEGAR_OURO", "GRAB")

DURATIONS = {
    "enter": 0.45, "bump": 0.45, "gold": 1.4, "arrow": 0.6, "scream": 1.8,
    "defeat": 1.6, "victory": 3.2, "death": 1.1,
}
MAX_EFFECTS = 32


@dataclass(frozen=True)
class Effect:
    kind: str
    start: float
    pos: Position
    direction: Tuple[int, int] = (0, 0)
    duration: float = 0.5

    def progress(self, now: float) -> float:
        return max(0.0, min(1.0, (now - self.start) / self.duration))

    def alive(self, now: float) -> bool:
        return now - self.start < self.duration


@dataclass
class PendingScream:
    """Células que o agente tinha como Wumpus confirmado na linha do tiro que gerou o grito."""
    cells: FrozenSet[Position] = field(default_factory=frozenset)


def make_effect(kind: str, now: float, pos: Position, direction: Tuple[int, int] = (0, 0)) -> Effect:
    return Effect(kind, now, tuple(pos), direction, DURATIONS[kind])  # type: ignore[arg-type]


def confirmed_wumpus(snap: Snapshot, pos: Position) -> bool:
    cell = snap.knowledge[pos[0]][pos[1]]
    return cell.state == KnowledgeState.POSSIBLE_WUMPUS and (cell.risk_score or 0) >= CONFIRMED_RISK


def line_cells(start: Position, direction: Tuple[int, int], size: int) -> List[Position]:
    cells, (r, c) = [], start
    while True:
        r, c = r + direction[0], c + direction[1]
        if not (0 <= r < size and 0 <= c < size):
            return cells
        cells.append((r, c))


def derive_effects(prev: Snapshot, snap: Snapshot, now: float,
                   pending: Optional[PendingScream] = None) -> Tuple[List[Effect], Optional[PendingScream]]:
    """Efeitos da transição ``prev`` → ``snap``. Não lê ``pits``, ``wumpus`` nem ``gold_pos``."""
    effects: List[Effect] = []
    action = snap.last_action or ""
    pos = snap.agent_pos

    # Abate confirmado pelo próprio conhecimento: o snapshot do tiro ainda traz o mapa mental
    # anterior ao grito; o seguinte mostra se o agente deixou de ver Wumpus naquela célula.
    if pending is not None:
        for cell in sorted(pending.cells):
            if snap.knowledge[cell[0]][cell[1]].state != KnowledgeState.POSSIBLE_WUMPUS:
                effects.append(make_effect("defeat", now, cell))
        pending = None

    if snap.agent_pos != prev.agent_pos:
        effects.append(make_effect("enter", now, pos, MOVE_DIRECTIONS.get(action, (0, 0))))
    elif action in MOVE_DIRECTIONS and snap.percepts.get("bump"):
        effects.append(make_effect("bump", now, pos, MOVE_DIRECTIONS[action]))

    if action in GRAB_ACTIONS and snap.world.get("has_gold") and not prev.world.get("has_gold"):
        effects.append(make_effect("gold", now, pos))

    if action in SHOT_DIRECTIONS:
        direction = SHOT_DIRECTIONS[action]
        effects.append(make_effect("arrow", now, pos, direction))
        if snap.percepts.get("scream"):
            effects.append(make_effect("scream", now, pos, direction))
            alvos = frozenset(c for c in line_cells(pos, direction, snap.size) if confirmed_wumpus(snap, c))
            pending = PendingScream(alvos) if alvos else None

    if snap.status == "won" and prev.status != "won":
        effects.append(make_effect("victory", now, pos))
    elif snap.status == "dead" and prev.status != "dead":
        effects.append(make_effect("death", now, pos))
    return effects, pending


# Efeitos ligados à posição atual: só o mais recente de cada tipo permanece (evita rastro de anéis
# quando os passos são muito rápidos).
EXCLUSIVE_KINDS = ("enter", "bump")


def prune(effects: Sequence[Effect], now: float) -> List[Effect]:
    vivos = [e for e in effects if e.alive(now)]
    ultimos = {e.kind: e for e in vivos if e.kind in EXCLUSIVE_KINDS}
    vivos = [e for e in vivos if e.kind not in EXCLUSIVE_KINDS or ultimos[e.kind] is e]
    return vivos[-MAX_EFFECTS:]


# ----------------------------------------------------------------------------
# Desenho
# ----------------------------------------------------------------------------

def _rand(seed: float, k: int) -> float:
    """Pseudoaleatório determinístico em [0, 1): o mesmo efeito desenha sempre igual."""
    x = math.sin(seed * 12.9898 + k * 78.233) * 43758.5453
    return x - math.floor(x)


def _layer(size: Tuple[int, int]) -> pygame.Surface:
    return pygame.Surface(size, pygame.SRCALPHA)


def draw_effects(surface: pygame.Surface, board: pygame.Rect, cell: int, effects: Sequence[Effect], now: float,
                 fonts: FontBook, cell_rect: Callable[[Position], pygame.Rect]) -> None:
    # Recortado à moldura do tabuleiro: efeitos não invadem cabeçalho, legenda nem painel.
    clip = surface.get_clip()
    surface.set_clip(board.inflate(12, 12).clip(clip))
    try:
        for effect in effects:
            t = effect.progress(now)
            if t >= 1.0 or now < effect.start:
                continue
            painter = _PAINTERS.get(effect.kind)
            if painter:
                painter(surface, board, cell, effect, t, fonts, cell_rect)
    finally:
        surface.set_clip(clip)


def _enter(surface, board, cell, e, t, fonts, cell_rect):
    rect = cell_rect(e.pos)
    layer = _layer(rect.inflate(cell // 2, cell // 2).size)
    c = (layer.get_width() // 2, layer.get_height() // 2)
    radius = int(cell * (0.28 + 0.32 * ease_out_cubic(t)))
    pygame.draw.circle(layer, (*Palette.ACCENT, int(150 * (1 - t))), c, radius, max(2, cell // 22))
    for k in range(6):  # poeira levantada ao pisar
        ang = k / 6 * math.tau + 0.4
        d = cell * (0.22 + 0.25 * t)
        pygame.draw.circle(layer, (180, 170, 150, int(120 * (1 - t))),
                           (c[0] + math.cos(ang) * d, c[1] + cell * 0.28 + math.sin(ang) * d * 0.35),
                           max(1, int(cell * 0.03 * (1 - t) + 1)))
    surface.blit(layer, (rect.centerx - c[0], rect.centery - c[1]))


def _bump(surface, board, cell, e, t, fonts, cell_rect):
    rect = cell_rect(e.pos)
    dy, dx = e.direction
    alpha = int(220 * (1 - t))
    x = rect.centerx + dx * rect.width * 0.46
    y = rect.centery + dy * rect.height * 0.46
    span = rect.width * 0.36
    layer = _layer(surface.get_size())
    if dx:
        pygame.draw.line(layer, (*Palette.BUMP, alpha), (x, y - span), (x, y + span), max(3, cell // 14))
    else:
        pygame.draw.line(layer, (*Palette.BUMP, alpha), (x - span, y), (x + span, y), max(3, cell // 14))
    surface.blit(layer, (0, 0))


def _gold(surface, board, cell, e, t, fonts, cell_rect):
    rect = cell_rect(e.pos)
    cx, cy = rect.center
    if t < 0.35:
        draw_glow(surface, (cx, cy), cell * (0.4 + 0.9 * t), Palette.GOLD, int(160 * (1 - t / 0.35)))
    layer = _layer(board.inflate(cell * 2, cell * 2).size)
    ox, oy = board.x - cell, board.y - cell
    for k in range(16):
        ang = _rand(e.start, k) * math.tau
        speed = cell * (0.6 + 0.7 * _rand(e.start, k + 50))
        px = cx + math.cos(ang) * speed * t - ox
        py = cy + math.sin(ang) * speed * t + cell * 0.9 * t * t - oy  # gravidade
        size = max(1, int(cell * 0.05 * (1 - t) + 1))
        pygame.draw.circle(layer, (*Palette.GOLD, int(255 * (1 - t))), (px, py), size)
    surface.blit(layer, (ox, oy))
    label = "+ OURO"
    font = fonts.get(max(13, min(20, cell // 4)), bold=True)
    img = font.render(label, True, Palette.GOLD)
    img.set_alpha(int(255 * (1 - max(0.0, t - 0.5) * 2)))
    surface.blit(img, img.get_rect(center=(cx, rect.y - cell * 0.15 - cell * 0.5 * ease_out_cubic(t))))


def _arrow(surface, board, cell, e, t, fonts, cell_rect):
    rect = cell_rect(e.pos)
    dy, dx = e.direction
    sx, sy = rect.center
    # Distância até a parede: o ponto onde a flecha parou (Wumpus) nunca é mostrado.
    if dx > 0:
        dist = board.right - sx
    elif dx < 0:
        dist = sx - board.left
    elif dy > 0:
        dist = board.bottom - sy
    else:
        dist = sy - board.top
    travel = ease_out_cubic(t) * max(0, dist - cell * 0.1)
    tip = (sx + dx * (cell * 0.35 + travel), sy + dy * (cell * 0.35 + travel))
    alpha = 1.0 if t < 0.75 else (1 - t) / 0.25
    layer = _layer(surface.get_size())
    trail_start = (sx + dx * cell * 0.3, sy + dy * cell * 0.3)
    pygame.draw.line(layer, (236, 226, 200, int(90 * alpha)), trail_start, tip, max(2, cell // 18))
    draw_arrow(layer, tip, e.direction, cell * 0.55)
    layer.set_alpha(int(255 * alpha))
    surface.blit(layer, (0, 0))


def _scream(surface, board, cell, e, t, fonts, cell_rect):
    rect = cell_rect(e.pos)
    cx, cy = rect.center
    layer = _layer(surface.get_size())
    for k in range(3):  # ondas sonoras a partir do agente
        tk = t * 1.4 - k * 0.18
        if 0 < tk < 1:
            pygame.draw.circle(layer, (*Palette.SCREAM, int(170 * (1 - tk))), (cx, cy),
                               int(cell * (0.4 + 1.6 * tk)), max(2, cell // 20))
    surface.blit(layer, (0, 0))
    font = fonts.get(max(14, min(22, cell // 3)), bold=True)
    text = "GRITO! Wumpus abatido"
    img = font.render(text, True, Palette.SCREAM)
    pill = img.get_rect().inflate(24, 12)
    lift = cell * 0.15 * ease_out_cubic(min(1.0, t * 3))
    if rect.y - board.y >= pill.height + 12:   # acima do agente quando há espaço
        pill.midbottom = (cx, rect.y - 6 - lift)
    else:                                      # senão abaixo, sem cobrir o agente
        pill.midtop = (cx, rect.bottom + 6 + lift)
    pill.clamp_ip(board.inflate(-8, -8))
    fade = 1.0 if t < 0.7 else (1 - t) / 0.3
    box = _layer(pill.size)
    pygame.draw.rect(box, (*Palette.BG, int(225 * fade)), box.get_rect(), border_radius=pill.height // 2)
    pygame.draw.rect(box, (*Palette.SCREAM, int(255 * fade)), box.get_rect(), 2, border_radius=pill.height // 2)
    img.set_alpha(int(255 * fade))
    box.blit(img, img.get_rect(center=box.get_rect().center))
    surface.blit(box, pill.topleft)


def _defeat(surface, board, cell, e, t, fonts, cell_rect):
    rect = cell_rect(e.pos)
    cx, cy = rect.center
    a = int(255 * (1 - t))
    s = cell * (0.22 + 0.1 * ease_out_cubic(t))
    layer = _layer(surface.get_size())
    w = max(3, cell // 12)
    pygame.draw.line(layer, (*Palette.SUCCESS, a), (cx - s, cy - s), (cx + s, cy + s), w)
    pygame.draw.line(layer, (*Palette.SUCCESS, a), (cx - s, cy + s), (cx + s, cy - s), w)
    for k in range(5):  # estrelinhas
        ang = k / 5 * math.tau + t * 2
        d = cell * (0.3 + 0.2 * t)
        pygame.draw.circle(layer, (255, 240, 180, a), (cx + math.cos(ang) * d, cy + math.sin(ang) * d),
                           max(1, cell // 28))
    surface.blit(layer, (0, 0))
    if cell >= 40:
        draw_text(surface, "abatido", fonts.get(max(11, cell // 7), bold=True),
                  lerp_color(Palette.BG, Palette.SUCCESS, 1 - t), (cx, rect.bottom - cell * 0.18), "center")


def _victory(surface, board, cell, e, t, fonts, cell_rect):
    rect = cell_rect(e.pos)
    layer = _layer(board.size)
    colors = (Palette.GOLD, Palette.SUCCESS, Palette.ACCENT, (255, 240, 190), Palette.SCREAM)
    fade = 1.0 if t < 0.8 else (1 - t) / 0.2
    for k in range(46):  # confete caindo sobre o tabuleiro
        x0 = _rand(e.start, k) * board.width
        speed = 0.45 + 0.55 * _rand(e.start, k + 100)
        y = (-0.1 + (t * 1.25 * speed + _rand(e.start, k + 200) * 0.35)) * board.height
        x = x0 + math.sin(t * 9 + k) * cell * 0.12
        w, h = max(3, cell // 12), max(2, cell // 20)
        piece = _layer((w, h))
        piece.fill((*colors[k % len(colors)], int(230 * fade)))
        piece = pygame.transform.rotate(piece, (t * 360 * speed + k * 37) % 360)
        layer.blit(piece, (x, y))
    surface.blit(layer, board.topleft)
    for k in range(2):  # anéis dourados ao redor do agente
        tk = (t * 2.2 - k * 0.35) % 1.0
        draw_glow(surface, rect.center, cell * (0.4 + 0.7 * tk), Palette.GOLD, int(90 * (1 - tk) * fade), rings=3)


def _death(surface, board, cell, e, t, fonts, cell_rect):
    draw_alpha_rect(surface, board, Palette.DANGER, int(70 * (1 - t)), radius=10)
    rect = cell_rect(e.pos)
    pygame.draw.circle(surface, lerp_color(Palette.BG, Palette.DANGER, 1 - t), rect.center,
                       int(cell * (0.3 + 0.4 * t)), max(2, cell // 16))


_PAINTERS = {
    "enter": _enter, "bump": _bump, "gold": _gold, "arrow": _arrow, "scream": _scream,
    "defeat": _defeat, "victory": _victory, "death": _death,
}
