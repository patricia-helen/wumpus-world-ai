"""Renderização e loop da aplicação gráfica.

``Renderer`` desenha um ``Snapshot`` (tabuleiro + painel lateral) e
``WumpusApp`` controla a execução (eventos, temporização, histórico).

Regra de visualização: o tabuleiro é pintado a partir do mapa mental do agente
(``Snapshot.knowledge``) e das percepções já observadas. As posições reais de
poços, Wumpus e ouro (``Snapshot.world``) só são lidas em
``Renderer._draw_debug_layer``, que roda apenas com o modo de depuração ativo.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import pygame

from .components import (
    CELL_STYLES, PERCEPT_STYLES, Button, FontBook, Palette, draw_agent, draw_alpha_rect,
    draw_card, draw_check, draw_dashed_rect, draw_gold, draw_pill, draw_pit, draw_pit_suspect, draw_text,
    draw_wumpus, draw_wumpus_suspect, ease_out_cubic, fit_text, lerp, lerp_color, wrap_limited, wrap_text,
)
from .effects import MOVE_DIRECTIONS, SHOT_DIRECTIONS, Effect, PendingScream, derive_effects, draw_effects, prune
from .decision import ACTION_DESCRIPTIONS, INFERENCE_COLOR, classify_decision, draw_decision_icon
from .legend import COMPACT_ITEMS, LINK_LABEL, LegendOverlay, compact_icon_width, draw_legend_icon
from .match_config import (
    INTERVAL_STEP, MAX_INTERVAL, MIN_INTERVAL, STRATEGY_NAMES, ConfigOverlay, MatchConfig, clamp_interval,
    format_interval, match_tags,
)
from .view_state import KnowledgeState, Position, SimulationSource, Snapshot

WINDOW_TITLE = "Mundo de Wumpus — Agente Inteligente"
DEFAULT_WINDOW = (1280, 780)
MIN_WINDOW = (960, 640)

# Mantido por compatibilidade: descrições das ações em português e em inglês.
ACTION_LABELS = ACTION_DESCRIPTIONS

CAUSE_LABELS = {"pit": "caiu em um poço", "wumpus": "devorado pelo Wumpus"}

# Nomes padronizados dos estados da partida (cabeçalho, cartão e aviso final usam os mesmos).
STATUS_LABELS = {
    "ready": ("Pronta", Palette.TEXT_MUTED),
    "running": ("Executando", Palette.ACCENT),
    "paused": ("Pausada", Palette.WARNING),
    "ended": ("Encerrada", Palette.TEXT_MUTED),
    "won": ("Vitória", Palette.SUCCESS),
    "dead": ("Derrota", Palette.DANGER),
    "timeout": ("Limite de passos", Palette.WARNING),
    "gave_up": ("Desistência", Palette.WARNING),
}

END_BANNERS = {
    "won": ("VITÓRIA", "Ouro coletado e agente fora da caverna", Palette.SUCCESS),
    "dead": ("DERROTA", "Agente morreu", Palette.DANGER),
    "timeout": ("LIMITE DE PASSOS", "Partida encerrada sem desfecho", Palette.WARNING),
    "gave_up": ("DESISTÊNCIA", "Agente saiu sem o ouro: nenhum caminho provado seguro", Palette.WARNING),
}
# O aviso completo fica visível por alguns segundos e depois vira uma faixa compacta.
BANNER_FULL_SECONDS = 4.0
BANNER_FADE_SECONDS = 0.3

# A partir deste risco a célula é exibida como perigo confirmado (P! / W!).
CONFIRMED_RISK = 0.999

# A partir deste tamanho de célula o mapa mental usa desenhos (monstro, poço, ouro).
GLYPH_MIN_CELL = 34
# Escurecimento máximo longe da lanterna do agente (sutil para manter o mapa legível).
LIGHT_MAX_ALPHA = 60

# Percepções que pertencem a uma célula (bump e scream são eventos da ação).
CELL_PERCEPTS = ("breeze", "stench", "glitter")

# ----------------------------------------------------------------------------
# Layout
# ----------------------------------------------------------------------------

MARGIN, GAP, GUTTER = 20, 16, 22
HEADER_H, HEADER_H_COMPACT = 64, 46
LEGEND_ROW_H = 24
PANEL_MIN_W, PANEL_MAX_W = 340, 440
# Abaixo desta altura útil o painel entra no modo compacto (cartões mais baixos,
# percepções dentro do cartão da partida) para manter o histórico visível.
COMPACT_PANEL_HEIGHT = 660

CARD_PAD = 24      # padding vertical total de draw_card (12 + 12)
CARD_TITLE = 24
HISTORY_MIN_LINES = 3


@dataclass
class Layout:
    header: pygame.Rect
    board: pygame.Rect
    cell: int
    legend: pygame.Rect
    panel: pygame.Rect
    compact: bool = False


def compute_layout(width: int, height: int, size: int, legend_rows: int = 1) -> Layout:
    full_header_top = MARGIN // 2 + HEADER_H + 8
    compact = height - full_header_top - MARGIN < COMPACT_PANEL_HEIGHT
    header = pygame.Rect(MARGIN, MARGIN // 2, width - 2 * MARGIN, HEADER_H_COMPACT if compact else HEADER_H)
    top = header.bottom + 8

    panel_w = max(PANEL_MIN_W, min(PANEL_MAX_W, int(width * 0.32)))
    panel = pygame.Rect(width - MARGIN - panel_w, top, panel_w, height - top - MARGIN)

    left_w = panel.left - GAP - MARGIN
    legend_h = legend_rows * LEGEND_ROW_H
    area = pygame.Rect(MARGIN + GUTTER, top + GUTTER, left_w - GUTTER,
                       height - top - GUTTER - legend_h - 12 - MARGIN)
    cell = max(8, min(area.width, area.height) // size)
    board = pygame.Rect(0, 0, cell * size, cell * size)
    board.center = area.center
    legend = pygame.Rect(MARGIN, board.bottom + 12, left_w, legend_h)
    return Layout(header, board, cell, legend, panel, compact)


def content_area(layout: Layout) -> pygame.Rect:
    """Região à esquerda do painel (tabuleiro + legenda), onde a configuração é sobreposta."""
    return pygame.Rect(MARGIN, layout.panel.y, layout.panel.left - GAP - MARGIN, layout.panel.height)


@dataclass
class PanelLayout:
    status: pygame.Rect
    percepts: Optional[pygame.Rect]   # None no modo compacto (fica dentro de status)
    decision: pygame.Rect
    history: pygame.Rect
    controls: pygame.Rect
    compact: bool
    row_h: int
    chip_h: int
    button_h: int
    line_h: int
    history_line_h: int
    reasoning_lines: int


def compute_panel_layout(panel: pygame.Rect, compact: bool, wanted_reasoning_lines: int) -> PanelLayout:
    """Distribui a altura do painel; o histórico sempre recebe ao menos ``HISTORY_MIN_LINES`` linhas."""
    gap = 8 if compact else 10
    row_h = 24 if compact else 28
    chip_h = 26 if compact else 28
    button_h = 38 if compact else 44
    line_h = 18 if compact else 19
    history_line_h = 18 if compact else 19

    status_h = CARD_PAD + CARD_TITLE + 4 * row_h + (chip_h + 8 if compact else 0)
    status = pygame.Rect(panel.x, panel.y, panel.width, status_h)
    y = status.bottom + gap
    percepts = None
    if not compact:
        percepts = pygame.Rect(panel.x, y, panel.width, CARD_PAD + CARD_TITLE + chip_h)
        y = percepts.bottom + gap

    controls_h = CARD_PAD + 2 * button_h + 8
    controls = pygame.Rect(panel.x, panel.bottom - controls_h, panel.width, controls_h)

    # ação (24) + tipo de decisão (26) + título da justificativa (18; omitido no modo compacto)
    decision_base = CARD_PAD + 24 + 26 + (0 if compact else 18)
    history_min = CARD_PAD + CARD_TITLE + HISTORY_MIN_LINES * history_line_h
    free = controls.top - gap - y - gap - history_min - decision_base
    lines = max(1, min(wanted_reasoning_lines, free // line_h))
    decision = pygame.Rect(panel.x, y, panel.width, decision_base + lines * line_h)
    history_top = decision.bottom + gap
    history = pygame.Rect(panel.x, history_top, panel.width, max(0, controls.top - gap - history_top))
    return PanelLayout(status, percepts, decision, history, controls, compact,
                       row_h, chip_h, button_h, line_h, history_line_h, lines)


# ----------------------------------------------------------------------------
# Estado de visualização
# ----------------------------------------------------------------------------

@dataclass
class ViewOptions:
    debug: bool = False
    running: bool = False
    time: float = 0.0                 # relógio usado nas animações
    agent_progress: float = 1.0       # 0..1, interpolação do movimento do agente
    agent_from: Optional[Position] = None
    start_pos: Position = (0, 0)
    trail: Sequence[Position] = ()
    observed: Dict[Position, Dict[str, bool]] = field(default_factory=dict)
    history: Sequence[str] = ()
    history_scroll: int = 0           # 0 = mais recente no topo
    source_label: str = ""
    is_mock: bool = False
    step_interval: float = 0.8
    match_tags: Sequence[Tuple[str, Tuple[int, int, int]]] = ()  # resumo da partida no cabeçalho
    strategy_name: Optional[str] = None   # "Original" / "Cautelosa"; None no modo demonstração
    seed: Optional[int] = None            # semente reproduzível da partida, quando existir
    wumpus_count: Optional[int] = None    # quantidade configurada (não revela posições)
    end_time: Optional[float] = None      # instante (view.time) em que a partida terminou
    effects: Sequence[Effect] = ()        # efeitos visuais ativos (não afetam a simulação)
    facing: Tuple[int, int] = (0, 1)      # direção do olhar/lanterna do agente (da última ação)


def format_seconds(value: float) -> str:
    return format_interval(value)


def format_score(value: int) -> str:
    return f"{value:,}".replace(",", ".")


class Renderer:
    def __init__(self, fonts: Optional[FontBook] = None) -> None:
        self.fonts = fonts or FontBook()
        self.layout: Optional[Layout] = None
        self.panel_layout: Optional[PanelLayout] = None
        self.history_capacity = 0
        self._layers: Dict[str, pygame.Surface] = {}
        self._cells: Optional[pygame.Surface] = None
        self._cells_key: Optional[tuple] = None
        self.legend_link_rect = pygame.Rect(0, 0, 0, 0)  # "Legenda completa" (clicável)

    # ------------------------------------------------------------------
    def draw(self, surface: pygame.Surface, snapshot: Snapshot, view: ViewOptions,
             buttons: Sequence[Button] = (), mouse_pos: Tuple[int, int] = (-1, -1)) -> Layout:
        surface.fill(Palette.BG)
        width, height = surface.get_size()
        layout = compute_layout(width, height, snapshot.size)
        rows = len(self._legend_rows(layout.legend.width))
        if rows > 1:
            layout = compute_layout(width, height, snapshot.size, legend_rows=rows)
        self.layout = layout
        self._draw_header(surface, layout, snapshot, view)
        self.draw_board(surface, layout, snapshot, view)
        self._draw_legend(surface, layout.legend, mouse_pos)
        self._draw_panel(surface, layout, snapshot, view, buttons, mouse_pos)
        return layout

    def _board_layer(self, name: str, size: Tuple[int, int], alpha: Optional[int] = None) -> pygame.Surface:
        """Superfície alfa do tamanho do tabuleiro, reutilizada entre frames.

        Cada uso tem a sua camada: alterar ``set_alpha`` de uma superfície
        compartilhada muda o modo de mistura e faria o fundo transparente
        aparecer preto no frame seguinte.
        """
        layer = self._layers.get(name)
        if layer is None or layer.get_size() != size:
            layer = self._layers[name] = pygame.Surface(size, pygame.SRCALPHA)
            if alpha is not None:
                layer.set_alpha(alpha)
        layer.fill((0, 0, 0, 0))
        return layer

    # ------------------------------------------------------------------
    # Cabeçalho
    # ------------------------------------------------------------------
    def _draw_header(self, surface: pygame.Surface, layout: Layout, snap: Snapshot, view: ViewOptions) -> None:
        f, rect = self.fonts, layout.header
        if layout.compact:
            title = draw_text(surface, "Mundo de Wumpus", f.get(22, bold=True), Palette.TEXT,
                              (rect.x, rect.centery), "midleft")
        else:
            title = draw_text(surface, "Mundo de Wumpus", f.get(26, bold=True), Palette.TEXT, (rect.x, rect.y + 6))
            draw_text(surface, "Agente baseado em conhecimento · visualização do mapa mental",
                      f.get(14), Palette.TEXT_MUTED, (rect.x, rect.y + 40))

        right = rect.right
        label, color = status_text(snap, view.running)
        pill = draw_pill(surface, label, f.get(14, bold=True), color, (right, rect.centery), "midright", filled=True)
        right = pill.left - 10
        if view.debug:
            pill = draw_pill(surface, "DEBUG · mapa real visível", f.get(13, bold=True), Palette.DEBUG,
                             (right, rect.centery), "midright")
            right = pill.left - 10
        if view.source_label:
            pill = draw_pill(surface, view.source_label, f.get(13, bold=True),
                             Palette.WARNING if view.is_mock else Palette.SUCCESS, (right, rect.centery), "midright")
            right = pill.left - 10
        self._draw_match_tags(surface, view.match_tags, title.right + 16, right, title.centery)

    def _draw_match_tags(self, surface: pygame.Surface, tags: Sequence[Tuple[str, Tuple[int, int, int]]],
                         left: int, right: int, cy: int) -> None:
        """Etiquetas que não cabem entre o título e as pílulas são omitidas (sem sobreposição)."""
        font = self.fonts.get(12, bold=True)
        x = left
        for text, color in tags:
            if x + font.size(text)[0] + 20 > right:
                break
            x = draw_pill(surface, text, font, color, (x, cy), "midleft").right + 6

    # ------------------------------------------------------------------
    # Tabuleiro
    # ------------------------------------------------------------------
    def cell_rect(self, layout: Layout, pos: Tuple[float, float]) -> pygame.Rect:
        row, col = pos
        return pygame.Rect(round(layout.board.x + col * layout.cell), round(layout.board.y + row * layout.cell),
                           layout.cell, layout.cell)

    def draw_board(self, surface: pygame.Surface, layout: Layout, snap: Snapshot, view: ViewOptions) -> None:
        board, cell = layout.board, layout.cell
        pygame.draw.rect(surface, Palette.SURFACE, board.inflate(12, 12), border_radius=14)

        label_font = self.fonts.get(max(11, min(14, cell // 6)))
        for i in range(snap.size):
            draw_text(surface, str(i), label_font, Palette.TEXT_DIM,
                      (board.x + i * cell + cell // 2, board.y - 16), "center")
            draw_text(surface, str(i), label_font, Palette.TEXT_DIM,
                      (board.x - 18, board.y + i * cell + cell // 2), "center")

        surface.blit(self._cells_surface(layout, snap, view), board.topleft)
        self._draw_knowledge_glyphs(surface, layout, snap, view)
        self._draw_trail(surface, layout, view.trail)
        self._draw_lighting(surface, layout, snap, view)
        if view.debug:
            self._draw_debug_layer(surface, layout, snap)
        self._draw_agent(surface, layout, snap, view)
        if view.effects:
            draw_effects(surface, board, cell, view.effects, view.time, self.fonts,
                         lambda pos: self.cell_rect(layout, pos))
        if snap.status != "running":
            self._draw_end_banner(surface, board, snap, view)

    def _cells_surface(self, layout: Layout, snap: Snapshot, view: ViewOptions) -> pygame.Surface:
        """Células desenhadas uma vez por snapshot; só agente, trilha e animações mudam a cada frame."""
        observed = tuple(sorted((pos, tuple(sorted(v.items()))) for pos, v in view.observed.items()))
        # O próprio snapshot (imutável) entra na chave para manter a referência viva.
        key = (snap, layout.board.size, layout.cell, view.start_pos, observed)
        if self._cells is None or self._cells_key != key:
            if self._cells is None or self._cells.get_size() != layout.board.size:
                self._cells = pygame.Surface(layout.board.size)
            self._cells.fill(Palette.SURFACE)
            local = replace(layout, board=pygame.Rect((0, 0), layout.board.size))
            for r in range(snap.size):
                for c in range(snap.size):
                    self._draw_cell(self._cells, local, (r, c), snap, view)
            self._cells_key = key
        return self._cells

    def _draw_cell(self, surface: pygame.Surface, layout: Layout, pos: Position,
                   snap: Snapshot, view: ViewOptions) -> None:
        knowledge = snap.knowledge[pos[0]][pos[1]]
        style = CELL_STYLES[knowledge.state]
        cell = layout.cell
        inset = 6 if cell >= 40 else 4
        rect = self.cell_rect(layout, pos).inflate(-inset, -inset)

        risk, confirmed = risk_display(knowledge)
        uncertain = knowledge.state in (KnowledgeState.POSSIBLE_PIT, KnowledgeState.POSSIBLE_WUMPUS)
        fill = style.fill
        if risk is not None and uncertain:
            fill = lerp_color(CELL_STYLES[KnowledgeState.UNKNOWN].fill, style.fill, 0.35 + 0.65 * risk)
        radius = max(3, cell // 10)
        pygame.draw.rect(surface, fill, rect, border_radius=radius)
        self._draw_cell_texture(surface, rect, knowledge.state, fill, pos, radius)
        pygame.draw.rect(surface, lerp_color(fill, style.accent, 0.45), rect, 1, border_radius=radius)

        center = rect.center
        big_font = self.fonts.get(max(11, cell // 4), bold=True)
        glyphs = cell >= GLYPH_MIN_CELL
        hazard = {KnowledgeState.POSSIBLE_PIT: "P", KnowledgeState.POSSIBLE_WUMPUS: "W"}.get(knowledge.state)
        if knowledge.state == KnowledgeState.UNKNOWN:
            draw_text(surface, "?", big_font, lerp_color(fill, style.accent, 0.8), center, "center")
        elif knowledge.state == KnowledgeState.SAFE:
            draw_check(surface, center, max(5, cell // 5), style.accent)
        elif hazard and not glyphs:
            draw_text(surface, hazard + ("!" if confirmed else "?"), big_font, style.accent, center, "center")
        elif hazard:
            # Rótulo compacto no canto; o desenho (poço ou monstro) ocupa o centro da célula.
            label_font = self.fonts.get(max(11, min(16, cell // 6)), bold=True)
            draw_text(surface, hazard + ("!" if confirmed else "?"), label_font, style.accent,
                      (rect.right - 6, rect.y + 3), "topright")
            if hazard == "P":
                pit_center = (center[0], center[1] + cell * 0.02)
                if confirmed:
                    draw_pit(surface, pit_center, cell * 0.26)
                else:
                    draw_pit_suspect(surface, pit_center, cell * 0.22, style.accent)
        if confirmed:
            pygame.draw.rect(surface, style.accent, rect, 2, border_radius=radius)

        small = self.fonts.get(max(10, min(14, cell // 7)), bold=True)
        if cell >= 64:
            draw_text(surface, f"{pos[0]},{pos[1]}", self.fonts.get(max(10, min(12, cell // 9))),
                      lerp_color(fill, Palette.TEXT, 0.4), (rect.x + 6, rect.y + 4))
        if pos == view.start_pos:
            if cell >= 48:
                draw_text(surface, "INÍCIO", small, lerp_color(fill, Palette.TEXT, 0.55),
                          (rect.right - 6, rect.y + 4), "topright")
            else:
                s = max(5, cell // 4)
                pygame.draw.polygon(surface, Palette.TEXT_MUTED,
                                    [(rect.x + 2, rect.y + 2), (rect.x + 2 + s, rect.y + 2), (rect.x + 2, rect.y + 2 + s)])

        if risk is not None:
            bar_h = 4 if cell >= 40 else 3
            bar = pygame.Rect(rect.x + 4, rect.bottom - bar_h - 3, rect.width - 8, bar_h)
            pygame.draw.rect(surface, lerp_color(fill, Palette.BG, 0.5), bar, border_radius=2)
            filled = bar.copy()
            filled.width = max(2, round(bar.width * risk))
            risk_color = lerp_color(Palette.SUCCESS, Palette.DANGER, risk)
            pygame.draw.rect(surface, risk_color, filled, border_radius=2)
            if cell >= 64 and not confirmed:  # confirmado: "!" e barra cheia já dizem 100%
                draw_text(surface, f"{risk:.0%}", small, risk_color, (rect.right - 6, bar.y - 2), "bottomright")

        observed = view.observed.get(pos)
        if observed:
            sensed = [(short, color) for key, _, short, color in PERCEPT_STYLES
                      if key in CELL_PERCEPTS and observed.get(key)]
            if cell >= 80:
                x, y = rect.x + 6, rect.bottom - (22 if risk is not None else 8)
                for short, color in sensed:
                    x = draw_pill(surface, short, small, color, (x, y), "bottomleft").right + 4
            else:
                # Em células pequenas os selos viram pontos no canto, sem cobrir o símbolo central.
                dot = max(2, min(5, cell // 12))
                x = rect.right - dot - 3
                for _, color in reversed(sensed):
                    pygame.draw.circle(surface, color, (x, rect.y + dot + 3), dot)
                    x -= dot * 2 + 2

    def _draw_cell_texture(self, surface: pygame.Surface, rect: pygame.Rect, state: str, fill: Tuple[int, int, int],
                           pos: Position, radius: int) -> None:
        """Piso de pedra nas células conhecidas e névoa nas desconhecidas (detalhe sutil, estático)."""
        if rect.width < 24:
            return
        if state == KnowledgeState.UNKNOWN:
            fog = lerp_color(fill, (60, 66, 78), 0.35)
            for k in range(7):
                fx = rect.x + rect.width * ((k * 0.37 + pos[1] * 0.13) % 1.0)
                fy = rect.y + rect.height * ((k * 0.61 + pos[0] * 0.29) % 1.0)
                pygame.draw.circle(surface, fog, (fx, fy), max(1, rect.width // 26))
            return
        # brilho no topo e sombra na base dão volume ao ladrilho
        top = lerp_color(fill, (255, 255, 255), 0.07)
        bottom = lerp_color(fill, (0, 0, 0), 0.22)
        pygame.draw.line(surface, top, (rect.x + radius, rect.y + 2), (rect.right - radius, rect.y + 2), 2)
        pygame.draw.line(surface, bottom, (rect.x + radius, rect.bottom - 3), (rect.right - radius, rect.bottom - 3), 2)
        if state == KnowledgeState.VISITED:
            joint = lerp_color(fill, (0, 0, 0), 0.12)
            mid_y = rect.y + rect.height // 2
            pygame.draw.line(surface, joint, (rect.x + 4, mid_y), (rect.right - 4, mid_y), 1)
            off = rect.width // 3 if (pos[0] + pos[1]) % 2 else rect.width * 2 // 3
            pygame.draw.line(surface, joint, (rect.x + off, rect.y + 4), (rect.x + off, mid_y), 1)
            pygame.draw.line(surface, joint, (rect.right - off, mid_y), (rect.right - off, rect.bottom - 5), 1)

    def _draw_knowledge_glyphs(self, surface: pygame.Surface, layout: Layout, snap: Snapshot,
                               view: ViewOptions) -> None:
        """Monstros e ouro do mapa mental, animados. Usa só o conhecimento e o que o agente percebeu."""
        cell = layout.cell
        if cell < GLYPH_MIN_CELL:
            return
        for r in range(snap.size):
            for c in range(snap.size):
                knowledge = snap.knowledge[r][c]
                if knowledge.state != KnowledgeState.POSSIBLE_WUMPUS:
                    continue
                risk, confirmed = risk_display(knowledge)
                rect = self.cell_rect(layout, (r, c))
                # Um pouco abaixo do centro: os chifres não cobrem o rótulo do canto.
                center = (rect.centerx - cell * 0.03, rect.centery + cell * 0.1)
                phase = view.time + (r * 7 + c * 3) * 0.37  # cada monstro respira num ritmo próprio
                if confirmed:
                    draw_wumpus(surface, center, cell * 0.22, t=phase)
                else:
                    draw_wumpus_suspect(surface, center, cell * 0.22, CELL_STYLES[knowledge.state].accent, t=phase)
        # O ouro só aparece onde o agente sentiu brilho e enquanto ainda não o pegou.
        if not snap.world.get("has_gold"):
            for pos, sensed in view.observed.items():
                if sensed.get("glitter"):
                    rect = self.cell_rect(layout, pos)
                    draw_gold(surface, (rect.right - cell * 0.24, rect.y + cell * 0.3), cell * 0.13, t=view.time)

    def _light_mask(self, radius: int) -> pygame.Surface:
        key = f"light-{radius}"
        mask = self._layers.get(key)
        if mask is None:
            mask = pygame.Surface((radius * 2, radius * 2), pygame.SRCALPHA)
            steps = 24
            for k in range(steps, 0, -1):
                frac = k / steps
                alpha = int(LIGHT_MAX_ALPHA * frac ** 1.6)
                pygame.draw.circle(mask, (0, 0, 0, alpha), (radius, radius), int(radius * frac))
            self._layers[key] = mask
        return mask

    def _draw_lighting(self, surface: pygame.Surface, layout: Layout, snap: Snapshot, view: ViewOptions) -> None:
        """Penumbra que acompanha a lanterna do agente (não depende do mapa real)."""
        if layout.cell < GLYPH_MIN_CELL or not snap.world.get("agent_alive", True):
            return
        board = layout.board
        darkness = self._board_layer("light", board.size)
        darkness.fill((0, 0, 0, LIGHT_MAX_ALPHA))
        radius = int(layout.cell * 2.6)
        mask = self._light_mask(radius)
        cx, cy = self._agent_center(layout, snap, view)
        darkness.blit(mask, (cx - board.x - radius, cy - board.y - radius), special_flags=pygame.BLEND_RGBA_MIN)
        surface.blit(darkness, board.topleft)

    def _agent_center(self, layout: Layout, snap: Snapshot, view: ViewOptions) -> Tuple[float, float]:
        target = snap.agent_pos
        origin = view.agent_from if view.agent_from is not None else target
        t = ease_out_cubic(view.agent_progress)
        row, col = lerp(origin[0], target[0], t), lerp(origin[1], target[1], t)
        cx, cy = self.cell_rect(layout, (row, col)).center
        hop = math.sin(math.pi * min(1.0, view.agent_progress)) * layout.cell * 0.1 if view.agent_progress < 1 else 0
        return cx, cy - hop

    def _draw_trail(self, surface: pygame.Surface, layout: Layout, trail: Sequence[Position]) -> None:
        if len(trail) < 2:
            return
        layer = self._board_layer("trail", layout.board.size)
        ox, oy = layout.board.topleft
        points = [(c.centerx - ox, c.centery - oy) for c in (self.cell_rect(layout, p) for p in trail)]
        pygame.draw.lines(layer, (*Palette.ACCENT, 70), False, points, max(2, layout.cell // 18))
        for p in points:
            pygame.draw.circle(layer, (*Palette.ACCENT, 90), p, max(2, layout.cell // 22))
        surface.blit(layer, layout.board.topleft)

    def _draw_debug_layer(self, surface: pygame.Surface, layout: Layout, snap: Snapshot) -> None:
        """Único ponto que lê poços, Wumpus e ouro reais. Nunca chamado fora do modo debug."""
        world = snap.world
        layer = self._board_layer("debug", layout.board.size, alpha=215)
        ox, oy = layout.board.topleft
        radius = max(4, layout.cell * 0.22)

        def anchor(pos: Position) -> Tuple[float, float]:
            c = self.cell_rect(layout, pos)
            return c.centerx - ox, c.centery - oy + radius * 0.6

        for pos in world.get("pits", []):
            draw_pit(layer, anchor(pos), radius)
        for pos in world.get("wumpus", []):
            draw_wumpus(layer, anchor(pos), radius)
        gold = world.get("gold_pos")
        if gold is not None:
            draw_gold(layer, anchor(gold), radius * 0.8)
        surface.blit(layer, layout.board.topleft)
        draw_dashed_rect(surface, Palette.DEBUG, layout.board.inflate(12, 12))

    def _draw_agent(self, surface: pygame.Surface, layout: Layout, snap: Snapshot, view: ViewOptions) -> None:
        center = self._agent_center(layout, snap, view)
        cell_rect = self.cell_rect(layout, snap.agent_pos)
        alive = bool(snap.world.get("agent_alive", True))
        has_gold = bool(snap.world.get("has_gold"))

        pulse = (math.sin(view.time * math.pi) + 1) / 2
        if alive:
            draw_alpha_rect(surface, cell_rect.inflate(-2, -2), Palette.ACCENT, int(40 + 50 * pulse),
                            radius=max(3, layout.cell // 10), width=3 if layout.cell >= 40 else 2)
        if snap.percepts.get("glitter") and layout.cell < GLYPH_MIN_CELL:
            draw_gold(surface, (cell_rect.right - layout.cell * 0.22, cell_rect.y + layout.cell * 0.28),
                      layout.cell * 0.1 * (0.9 + 0.2 * pulse))
        if snap.status == "won" or has_gold:
            mood = "happy"
        elif snap.percepts.get("breeze") or snap.percepts.get("stench"):
            mood = "worried"
        else:
            mood = "normal"
        draw_agent(surface, center, max(5, layout.cell * 0.22), alive=alive, has_gold=has_gold, glow=pulse,
                   facing=view.facing, mood=mood, t=view.time)

    def _draw_end_banner(self, surface: pygame.Surface, board: pygame.Rect, snap: Snapshot,
                         view: Optional[ViewOptions] = None) -> None:
        view = view or ViewOptions()
        title, detail, color = END_BANNERS.get(snap.status, END_BANNERS["dead"])
        if snap.status == "dead":
            detail = f"Agente {CAUSE_LABELS.get(snap.cause or '', 'morreu')}"
        elif snap.status == "timeout":
            detail = f"Limite de {snap.step} passos atingido sem desfecho"
        summary = f"{snap.step} passos · {format_score(snap.score)} pontos"
        extra = []
        if view.strategy_name:
            extra.append(f"Estratégia {view.strategy_name.lower()}")
        if view.seed is not None:
            extra.append(f"semente {view.seed}")
        elapsed = None if view.end_time is None else view.time - view.end_time
        f = self.fonts

        # Ancorado na base do tabuleiro; depois de alguns segundos vira faixa compacta.
        if elapsed is not None and elapsed >= BANNER_FULL_SECONDS:
            text = f"{title} · {summary}"
            font = f.get(13, bold=True)
            rect = pygame.Rect(0, 0, min(board.width - 24, font.size(text)[0] + 36), 30)
            rect.midbottom = (board.centerx, board.bottom - 8)
            draw_alpha_rect(surface, rect, Palette.BG, 215, radius=15)
            pygame.draw.rect(surface, color, rect, 1, border_radius=15)
            draw_text(surface, fit_text(text, font, rect.width - 20), font, color, rect.center, "center")
            return

        alpha = 1.0 if elapsed is None else ease_out_cubic(elapsed / BANNER_FADE_SECONDS)
        lines = [(detail, Palette.TEXT, f.get(14))]
        if snap.status == "won":
            lines = [(summary, Palette.TEXT, f.get(15, bold=True)), (detail, Palette.TEXT_MUTED, f.get(13))]
        else:
            lines.append((summary, Palette.TEXT_MUTED, f.get(13)))
        if extra:
            lines.append((" · ".join(extra), Palette.TEXT_MUTED, f.get(12)))
        height = 50 + 20 * len(lines)
        rect = pygame.Rect(0, 0, min(board.width - 24, 440), height)
        rect.midbottom = (board.centerx, board.bottom - 12)
        layer = pygame.Surface(rect.size, pygame.SRCALPHA)
        local = layer.get_rect()
        pygame.draw.rect(layer, (*Palette.BG, 230), local, border_radius=14)
        pygame.draw.rect(layer, color, local, 2, border_radius=14)
        title_rect = draw_text(layer, title, f.get(26, bold=True), color, (local.centerx, 26), "center")
        if snap.status == "won":
            draw_decision_icon(layer, "check", (title_rect.left - 20, title_rect.centery), 22, color)
        y = 52
        for text, text_color, font in lines:
            draw_text(layer, fit_text(text, font, local.width - 24), font, text_color, (local.centerx, y + 8), "center")
            y += 20
        layer.set_alpha(round(255 * alpha))
        surface.blit(layer, rect.topleft)

    # ------------------------------------------------------------------
    # Legenda (quebra em linhas quando a largura não comporta todos os itens)
    # ------------------------------------------------------------------
    def _legend_items(self) -> List[Tuple[str, str, Tuple[int, int, int], Tuple[int, int, int], int]]:
        """(ícone, rótulo, cor, destaque, largura): miniaturas iguais às do tabuleiro + atalho da legenda."""
        font = self.fonts.get(13)
        items = []
        for icon, label in COMPACT_ITEMS:
            items.append((icon, label, Palette.SURFACE, Palette.TEXT_MUTED,
                          compact_icon_width(icon, self.fonts) + 6 + font.size(label)[0]))
        link_font = self.fonts.get(13, bold=True)
        items.append(("link", LINK_LABEL, Palette.ACCENT, Palette.ACCENT, link_font.size(LINK_LABEL)[0] + 4))
        return items

    def _legend_rows(self, width: int) -> List[List[tuple]]:
        rows: List[List[tuple]] = [[]]
        x = 0
        for item in self._legend_items():
            w = item[4]
            if rows[-1] and x + w > width:
                rows.append([])
                x = 0
            rows[-1].append((x, item))
            x += w + 14
        return rows

    def _draw_legend(self, surface: pygame.Surface, rect: pygame.Rect, mouse_pos: Tuple[int, int] = (-1, -1)) -> None:
        font = self.fonts.get(13)
        self.legend_link_rect = pygame.Rect(0, 0, 0, 0)
        for r, row in enumerate(self._legend_rows(rect.width)):
            cy = rect.y + r * LEGEND_ROW_H + LEGEND_ROW_H // 2
            for x, (icon, label, _, _, _) in row:
                x += rect.x
                if icon == "link":
                    link_font = self.fonts.get(13, bold=True)
                    text = draw_text(surface, label, link_font, Palette.ACCENT, (x, cy), "midleft")
                    hover = text.inflate(8, 8).collidepoint(mouse_pos)
                    pygame.draw.line(surface, lerp_color(Palette.ACCENT, Palette.BG, 0.0 if hover else 0.45),
                                     (text.x, text.bottom), (text.right, text.bottom), 1)
                    self.legend_link_rect = text.inflate(8, 8)
                    continue
                width = compact_icon_width(icon, self.fonts)
                icon_rect = pygame.Rect(x, cy - 9, width, 18) if icon.startswith("percept:") else \
                    pygame.Rect(x, cy - 10, 20, 20)
                draw_legend_icon(surface, icon, icon_rect, self.fonts)
                draw_text(surface, label, font, Palette.TEXT_MUTED, (icon_rect.right + 6, cy), "midleft")

    # ------------------------------------------------------------------
    # Painel lateral
    # ------------------------------------------------------------------
    def _draw_panel(self, surface: pygame.Surface, layout: Layout, snap: Snapshot, view: ViewOptions,
                    buttons: Sequence[Button], mouse_pos: Tuple[int, int]) -> None:
        compact = layout.compact
        body_font = self.fonts.get(13 if compact else 14)
        text_w = layout.panel.width - 28
        _, inference, motive = self._decision_lines(snap, body_font, text_w)
        wanted = min(len(inference), 2) + len(motive)
        pl = compute_panel_layout(layout.panel, compact, min(wanted, 4 if compact else 5))
        self.panel_layout = pl

        self._draw_status_card(surface, pl, snap, view)
        if pl.percepts is not None:
            inner = draw_card(surface, pl.percepts, self.fonts, "Percepções atuais")
            self._draw_percept_chips(surface, pygame.Rect(inner.x, inner.y, inner.width, pl.chip_h), snap)
        self._draw_decision_card(surface, pl, snap, view, body_font)
        self._draw_history_card(surface, pl, view)
        self._draw_controls(surface, pl, buttons, mouse_pos)

    def _draw_status_card(self, surface: pygame.Surface, pl: PanelLayout, snap: Snapshot, view: ViewOptions) -> None:
        f = self.fonts
        inner = draw_card(surface, pl.status, f, "Partida")
        world = snap.world
        label, color = status_text(snap, view.running)
        has_gold = bool(world.get("has_gold"))
        key_font = f.get(12)
        value_font = f.get(14 if pl.compact else 15, bold=True)

        # 1ª linha: estado ocupa a largura toda (nomes longos não são cortados) + ambiente à direita.
        cy = inner.y + pl.row_h // 2 - 4
        ambiente = f"{snap.size} × {snap.size}"
        if view.wumpus_count is not None:
            ambiente += f" · {view.wumpus_count} Wumpus"
        amb_rect = draw_text(surface, ambiente, f.get(12, bold=True), Palette.TEXT_MUTED, (inner.right, cy), "midright")
        key_rect = draw_text(surface, "Estado", key_font, Palette.TEXT_MUTED, (inner.x, cy), "midleft")
        draw_text(surface, fit_text(label, value_font, amb_rect.left - key_rect.right - 22), value_font, color,
                  (key_rect.right + 10, cy), "midleft")

        rows = [
            ("Posição", f"({snap.agent_pos[0]}, {snap.agent_pos[1]})", Palette.TEXT),
            ("Passos", str(snap.step), Palette.TEXT),
            ("Pontuação", format_score(snap.score), Palette.SUCCESS if snap.score >= 0 else Palette.DANGER),
            ("Flechas", str(world.get("arrows", 0)), Palette.TEXT),
            ("Ouro", "Coletado" if has_gold else "Não", Palette.GOLD if has_gold else Palette.TEXT_MUTED),
            ("Velocidade", f"{format_seconds(view.step_interval)}/passo", Palette.TEXT),
        ]
        col_w = inner.width // 2
        key_w = [max(key_font.size(k)[0] for k, _, _ in rows[c::2]) + 10 for c in (0, 1)]
        for i, (key, value, value_color) in enumerate(rows):
            col = i % 2
            cx = inner.x + col * col_w
            cy = inner.y + (i // 2 + 1) * pl.row_h + pl.row_h // 2 - 4
            draw_text(surface, key, key_font, Palette.TEXT_MUTED, (cx, cy), "midleft")
            draw_text(surface, fit_text(value, value_font, col_w - key_w[col] - 6), value_font,
                      value_color, (cx + key_w[col], cy), "midleft")
        if pl.compact:
            y = inner.y + 4 * pl.row_h + 4
            pygame.draw.line(surface, Palette.BORDER, (inner.x, y - 2), (inner.right, y - 2))
            self._draw_percept_chips(surface, pygame.Rect(inner.x, y + 4, inner.width, pl.chip_h), snap)

    def _draw_percept_chips(self, surface: pygame.Surface, rect: pygame.Rect, snap: Snapshot) -> None:
        f = self.fonts
        chip_w = (rect.width - 4 * 6) // 5
        for i, (key, name, _, chip_color) in enumerate(PERCEPT_STYLES):
            chip = pygame.Rect(rect.x + i * (chip_w + 6), rect.y, chip_w, rect.height)
            on = bool(snap.percepts.get(key))
            if on:
                draw_alpha_rect(surface, chip, chip_color, 55, radius=8)
                pygame.draw.rect(surface, chip_color, chip, 1, border_radius=8)
            else:
                pygame.draw.rect(surface, Palette.SURFACE_ALT, chip, border_radius=8)
            font = f.get(12, bold=on)
            draw_text(surface, fit_text(name, font, chip_w - 6), font,
                      chip_color if on else Palette.TEXT_DIM, chip.center, "center")

    def _decision_lines(self, snap: Snapshot, font: pygame.font.Font, width: int):
        decision = classify_decision(snap.last_action, snap.reasoning or "", bool(snap.world.get("has_gold")))
        inference = wrap_text(decision.inference, font, width - 12) if decision.inference else []
        motive = wrap_text(decision.motive, font, width)
        return decision, inference, motive

    def _draw_decision_card(self, surface: pygame.Surface, pl: PanelLayout, snap: Snapshot,
                            view: ViewOptions, body_font: pygame.font.Font) -> None:
        f = self.fonts
        inner = draw_card(surface, pl.decision, f)
        decision, inference, motive = self._decision_lines(snap, body_font, inner.width)

        # Ação executada (nome real do agente) + descrição em linguagem natural.
        action = snap.last_action or "—"
        a_rect = draw_text(surface, fit_text(action, f.get(16, bold=True, mono=True), inner.width),
                           f.get(16, bold=True, mono=True), Palette.ACCENT, (inner.x, inner.y))
        if snap.last_action:
            draw_text(surface, fit_text(ACTION_DESCRIPTIONS.get(action, ""), f.get(13), inner.right - a_rect.right - 10),
                      f.get(13), Palette.TEXT_MUTED, (a_rect.right + 10, a_rect.centery), "midleft")

        # Tipo da decisão: ícone e cor discretos.
        chip_font = f.get(12, bold=True)
        chip = pygame.Rect(inner.x, inner.y + 26, chip_font.size(decision.title)[0] + 36, 22)
        draw_alpha_rect(surface, chip, decision.color, 38, radius=11)
        pygame.draw.rect(surface, decision.color, chip, 1, border_radius=11)
        draw_decision_icon(surface, decision.icon, (chip.x + 13, chip.centery), 11, decision.color)
        draw_text(surface, decision.title, chip_font, decision.color, (chip.x + 25, chip.centery), "midleft")
        if inference:
            inf = pygame.Rect(chip.right + 8, chip.y, chip_font.size("Inferência")[0] + 34, 22)
            if inf.right <= inner.right:
                draw_alpha_rect(surface, inf, INFERENCE_COLOR, 38, radius=11)
                pygame.draw.rect(surface, INFERENCE_COLOR, inf, 1, border_radius=11)
                draw_decision_icon(surface, "bulb", (inf.x + 13, inf.centery), 11, INFERENCE_COLOR)
                draw_text(surface, "Inferência", chip_font, INFERENCE_COLOR, (inf.x + 25, inf.centery), "midleft")

        ry = inner.y + 52
        if not pl.compact:
            title = "Justificativa (roteiro simulado)" if view.is_mock else "Justificativa da IA"
            draw_text(surface, title.upper(), f.get(11, bold=True), Palette.TEXT_DIM, (inner.x, ry))
            ry += 18
        budget = pl.reasoning_lines
        # A dedução lógica vem primeiro, destacada; o motivo da ação recebe ao menos uma linha
        # (duas quando o espaço é curto, para a justificativa não sumir).
        inf_max = 1 if budget <= 3 else 2
        inf_lines = inference[: max(0, min(len(inference), budget - 1, inf_max))]
        if inference and len(inf_lines) < len(inference) and inf_lines:
            inf_lines[-1] = fit_text(inf_lines[-1] + " …", body_font, inner.width - 12)
        if inf_lines:
            bar = pygame.Rect(inner.x, ry + 2, 3, len(inf_lines) * pl.line_h - 4)
            pygame.draw.rect(surface, INFERENCE_COLOR, bar, border_radius=2)
            for line in inf_lines:
                draw_text(surface, line, body_font, lerp_color(INFERENCE_COLOR, Palette.TEXT, 0.35), (inner.x + 12, ry))
                ry += pl.line_h
        for line in wrap_limited(decision.motive, body_font, inner.width, max(1, budget - len(inf_lines))):
            draw_text(surface, line, body_font, Palette.TEXT, (inner.x, ry))
            ry += pl.line_h

    def _draw_history_card(self, surface: pygame.Surface, pl: PanelLayout, view: ViewOptions) -> None:
        f = self.fonts
        inner = draw_card(surface, pl.history, f, "Histórico de ações")
        line_h = pl.history_line_h
        capacity = max(0, inner.height // line_h)
        self.history_capacity = capacity
        entries = list(view.history)[::-1]
        total = len(entries)
        start = max(0, min(view.history_scroll, total - capacity))
        visible = entries[start:start + capacity]

        if total > capacity:
            counter = f"{start + 1}–{start + len(visible)} de {total} · role para ver"
            draw_text(surface, counter, f.get(11), Palette.TEXT_DIM, (inner.right, inner.y - 12), "midright")
            track = pygame.Rect(inner.right - 3, inner.y, 3, capacity * line_h)
            pygame.draw.rect(surface, Palette.SURFACE_ALT, track, border_radius=2)
            thumb_h = max(12, track.height * capacity // total)
            thumb_y = track.y + (track.height - thumb_h) * start // max(1, total - capacity)
            pygame.draw.rect(surface, Palette.TEXT_DIM, (track.x, thumb_y, 3, thumb_h), border_radius=2)
        if not entries:
            draw_text(surface, "Nenhuma ação executada.", f.get(13), Palette.TEXT_DIM, inner.topleft)

        mono = f.get(13 if not pl.compact else 12, mono=True)
        for i, entry in enumerate(visible):
            color = Palette.TEXT if start + i == 0 else Palette.TEXT_MUTED
            draw_text(surface, fit_text(entry, mono, inner.width - 10), mono, color, (inner.x, inner.y + i * line_h))

    def _draw_controls(self, surface: pygame.Surface, pl: PanelLayout, buttons: Sequence[Button],
                       mouse_pos: Tuple[int, int]) -> None:
        inner = draw_card(surface, pl.controls, self.fonts)
        gap = 8
        for row, items in enumerate((list(buttons[:3]), list(buttons[3:]))):
            if not items:
                continue
            w = (inner.width - gap * (len(items) - 1)) // len(items)
            for i, button in enumerate(items):
                button.rect = pygame.Rect(inner.x + i * (w + gap), inner.y + row * (pl.button_h + gap), w, pl.button_h)
                button.draw(surface, self.fonts, mouse_pos)


def risk_display(knowledge) -> Tuple[Optional[float], bool]:
    """Risco a exibir na célula e se o perigo está confirmado.

    Fora dos estados "possível perigo", o risco é nulo (segura/visitada) ou o
    valor-base "sem evidência" (desconhecida): exibi-lo só polui a leitura.
    """
    uncertain = knowledge.state in (KnowledgeState.POSSIBLE_PIT, KnowledgeState.POSSIBLE_WUMPUS)
    if not uncertain or knowledge.risk_score is None:
        return None, False
    return knowledge.risk_score, knowledge.risk_score >= CONFIRMED_RISK


END_STATUSES = ("won", "dead", "timeout", "gave_up")


def status_text(snap: Snapshot, running: bool) -> Tuple[str, Tuple[int, int, int]]:
    # Snapshot.status vale "running" durante a partida: o estado exibido depende do app.
    if snap.status in END_STATUSES:
        return STATUS_LABELS[snap.status]
    if snap.done:
        return STATUS_LABELS["ended"]
    if running:
        return STATUS_LABELS["running"]
    return STATUS_LABELS["ready" if snap.step == 0 else "paused"]


def history_entry(snap: Snapshot) -> str:
    sensed = "".join(short for key, _, short, _ in PERCEPT_STYLES if snap.percepts.get(key))
    r, c = snap.agent_pos
    return f"{snap.step:03d}  {snap.last_action or '—':<20} ({r},{c})  {sensed}".rstrip()


# ----------------------------------------------------------------------------
# Aplicação
# ----------------------------------------------------------------------------

class WumpusApp:
    """Loop principal: eventos, temporização e acúmulo do histórico da partida."""

    MOVE_DURATION = 0.25
    # Limites de velocidade vêm de match_config (fonte única, também usada pelo painel).
    MIN_INTERVAL, MAX_INTERVAL = MIN_INTERVAL, MAX_INTERVAL
    MAX_FRAME_DT = 0.1  # evita saltos de animação após a janela ficar bloqueada (ex.: arrasto)

    KEYMAP = {
        pygame.K_SPACE: "toggle_run",
        pygame.K_c: "configure",
        pygame.K_l: "toggle_legend",
        pygame.K_n: "step",
        pygame.K_RIGHT: "step",
        pygame.K_r: "reset",
        pygame.K_d: "toggle_debug",
        pygame.K_ESCAPE: "quit",
        pygame.K_q: "quit",
        pygame.K_PLUS: "faster",
        pygame.K_EQUALS: "faster",
        pygame.K_KP_PLUS: "faster",
        pygame.K_MINUS: "slower",
        pygame.K_KP_MINUS: "slower",
        pygame.K_PAGEDOWN: "history_older",
        pygame.K_PAGEUP: "history_newer",
        pygame.K_HOME: "history_latest",
    }
    # Fallback pelo caractere digitado: em layouts como ABNT2 o "+" não gera K_PLUS.
    CHARMAP = {"+": "faster", "-": "slower"}

    def __init__(self, source: SimulationSource, window_size: Tuple[int, int] = DEFAULT_WINDOW,
                 step_interval: float = 0.8, config: Optional[MatchConfig] = None,
                 source_factory: Optional[Callable[[MatchConfig], SimulationSource]] = None) -> None:
        """``source_factory`` cria a fonte de uma nova partida configurada pela interface.

        Sem ela (ex.: modo demonstração) o botão Configurar fica desabilitado.
        """
        self.source = source
        self.window_size = window_size
        # Intervalos fora da faixa (ex.: --interval 0.05) são ajustados ao limite mais próximo.
        self.step_interval = step_interval = clamp_interval(step_interval)
        self.config = config
        self.source_factory = source_factory
        self.config_overlay: Optional[ConfigOverlay] = None
        self.legend_overlay: Optional[LegendOverlay] = None
        self.renderer = Renderer()
        self.buttons = [
            Button("Iniciar", "toggle_run", "Espaço", variant="primary"),
            Button("Passo", "step", "N / →"),
            Button("Reiniciar", "reset", "R"),
            Button("Depuração", "toggle_debug", "D", variant="toggle"),
            Button("Configurar", "configure", "C"),
            Button("Sair", "quit", "Esc", variant="danger"),
        ]
        self.view = ViewOptions(step_interval=step_interval, source_label=source.label, is_mock=source.is_mock)
        self.alive = True
        self._accumulator = 0.0
        # Sequência completa de snapshots da partida atual (base para as métricas em Matplotlib).
        self.timeline: List[Snapshot] = []
        self.snapshot: Snapshot = self._start(source.reset())

    # ------------------------------------------------------------------
    def _start(self, snap: Snapshot) -> Snapshot:
        self.timeline = [snap]
        self.view.start_pos = snap.agent_pos
        self.view.trail = [snap.agent_pos]
        self.view.observed = {}
        self.view.history = []
        self.view.history_scroll = 0
        self.view.agent_from = None
        self.view.agent_progress = 1.0
        self.view.running = False
        self._accumulator = 0.0
        seed = getattr(self.source, "current_seed", None)
        self.view.match_tags = match_tags(self.config, seed)
        self.view.seed = seed
        self.view.strategy_name = STRATEGY_NAMES.get(self.config.strategy) if self.config else None
        self.view.wumpus_count = self.config.wumpus if self.config else None
        self.view.end_time = None
        self.view.effects = []
        self.view.facing = (0, 1)
        self._pending_scream: Optional[PendingScream] = None
        self._record_observation(snap)
        return snap

    # ------------------------------------------------------------------
    # Configuração da partida
    # ------------------------------------------------------------------
    @property
    def can_configure(self) -> bool:
        return self.source_factory is not None and self.config is not None

    def open_config(self) -> None:
        if not self.can_configure:
            return
        assert self.config is not None
        self.view.running = False
        self._accumulator = 0.0
        # O painel abre com a semente da partida em exibição: "Iniciar" a reproduz.
        seed = getattr(self.source, "current_seed", None)
        current = MatchConfig(self.config.size, self.config.wumpus, self.config.strategy,
                              self.step_interval, self.config.seed if seed is None else seed)
        self.config_overlay = ConfigOverlay(current, self.renderer.fonts)

    def toggle_legend(self) -> None:
        """Abre/fecha a legenda completa; a partida fica pausada enquanto ela está aberta."""
        if self.legend_overlay is not None:
            self.legend_overlay = None
        elif self.config_overlay is None:
            self.view.running = False
            self._accumulator = 0.0
            self.legend_overlay = LegendOverlay(self.renderer.fonts)

    def close_config(self) -> None:
        self.config_overlay = None

    def apply_config(self, config: MatchConfig) -> bool:
        """Cria ambiente e agente novos com ``config``; em caso de erro mantém a partida atual."""
        assert self.source_factory is not None
        try:
            config.validate()
            source = self.source_factory(config)
            first = source.reset()
        except ValueError as exc:
            if self.config_overlay is not None:
                self.config_overlay.error = str(exc)
            return False
        self.source, self.config = source, config
        self.step_interval = self.view.step_interval = config.interval
        self.view.source_label, self.view.is_mock = source.label, source.is_mock
        self.snapshot = self._start(first)
        self.close_config()
        return True

    def _handle_config_event(self, event: pygame.event.Event) -> None:
        assert self.config_overlay is not None
        result = self.config_overlay.handle_event(event)
        if result == "cancel":
            self.close_config()
        elif result == "apply":
            try:
                config = self.config_overlay.draft()
            except ValueError as exc:
                self.config_overlay.error = str(exc)
                return
            self.apply_config(config)

    def _record_observation(self, snap: Snapshot) -> None:
        # Guarda apenas o que o agente percebeu na própria célula; não é inferência.
        if snap.world.get("agent_alive", True) and not snap.done:
            self.view.observed[snap.agent_pos] = {k: bool(snap.percepts.get(k)) for k in CELL_PERCEPTS}

    @property
    def finished(self) -> bool:
        return self.source.finished or self.snapshot.done

    def advance(self) -> bool:
        if self.finished:
            self.view.running = False
            return False
        previous = self.snapshot
        snap = self.source.step()
        self.snapshot = snap
        self.timeline.append(snap)
        self._record_observation(snap)
        if snap.agent_pos != previous.agent_pos:
            self.view.agent_from = previous.agent_pos
            self.view.agent_progress = 0.0
            self.view.trail = [*self.view.trail, snap.agent_pos]
        action = snap.last_action or ""
        self.view.facing = MOVE_DIRECTIONS.get(action) or SHOT_DIRECTIONS.get(action) or self.view.facing
        novos, self._pending_scream = derive_effects(previous, snap, self.view.time, self._pending_scream)
        self.view.effects = prune([*self.view.effects, *novos], self.view.time)
        self.view.history = [*self.view.history, history_entry(snap)]
        self.view.history_scroll = 0
        if self.finished:
            self.view.running = False
            if self.view.end_time is None:
                self.view.end_time = self.view.time
        return True

    def scroll_history(self, delta: int) -> None:
        capacity = max(1, self.renderer.history_capacity)
        limit = max(0, len(self.view.history) - capacity)
        self.view.history_scroll = max(0, min(limit, self.view.history_scroll + delta))

    def handle_action(self, action: str) -> None:
        if action == "toggle_run":
            self.view.running = not self.view.running and not self.finished
            self._accumulator = self.step_interval if self.view.running else 0.0
        elif action == "step":
            self.view.running = False
            self.advance()
        elif action == "reset":
            self.snapshot = self._start(self.source.reset())
        elif action == "toggle_debug":
            self.view.debug = not self.view.debug
        elif action == "configure":
            self.legend_overlay = None
            self.open_config()
        elif action == "toggle_legend":
            self.toggle_legend()
        elif action == "faster":
            self.step_interval = clamp_interval(self.step_interval - INTERVAL_STEP)
        elif action == "slower":
            self.step_interval = clamp_interval(self.step_interval + INTERVAL_STEP)
        elif action == "history_older":
            self.scroll_history(max(1, self.renderer.history_capacity - 1))
        elif action == "history_newer":
            self.scroll_history(-max(1, self.renderer.history_capacity - 1))
        elif action == "history_latest":
            self.view.history_scroll = 0
        elif action == "quit":
            self.alive = False
        self.view.step_interval = self.step_interval

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.QUIT:
            self.alive = False
        elif self.config_overlay is not None:
            # Modal: enquanto a configuração está aberta, os controles da partida ficam inativos.
            if event.type in (pygame.KEYDOWN, pygame.MOUSEBUTTONDOWN):
                self._handle_config_event(event)
        elif self.legend_overlay is not None:
            if event.type in (pygame.KEYDOWN, pygame.MOUSEBUTTONDOWN) and self.legend_overlay.handle_event(event):
                self.legend_overlay = None
        elif event.type == pygame.KEYDOWN:
            action = self.KEYMAP.get(event.key) or self.CHARMAP.get(getattr(event, "unicode", ""))
            if action:
                self.handle_action(action)
        elif event.type == pygame.MOUSEWHEEL:
            pl = self.renderer.panel_layout
            if pl is not None and pl.history.collidepoint(pygame.mouse.get_pos()):
                self.scroll_history(-event.y)
        elif (event.type == pygame.MOUSEBUTTONDOWN and getattr(event, "button", 0) == 1
              and self.renderer.legend_link_rect.collidepoint(event.pos)):
            self.toggle_legend()
        elif event.type == pygame.MOUSEBUTTONDOWN:
            for button in self.buttons:
                action = button.handle_event(event)
                if action:
                    self.handle_action(action)
                    break

    def update(self, dt: float) -> None:
        dt = min(dt, self.MAX_FRAME_DT)
        self.view.time += dt
        if self.view.agent_progress < 1.0:
            self.view.agent_progress = min(1.0, self.view.agent_progress + dt / self.move_duration)
        if self.view.effects:
            self.view.effects = prune(self.view.effects, self.view.time)
        if self.view.running and self.config_overlay is None and self.legend_overlay is None:
            self._accumulator += dt
            if self._accumulator >= self.step_interval:
                self._accumulator = 0.0
                self.advance()
        self._sync_buttons()

    @property
    def move_duration(self) -> float:
        """Deslizamento entre células: encurta em velocidade alta para terminar antes do próximo passo."""
        return min(self.MOVE_DURATION, max(0.12, self.step_interval * 0.8))

    def _sync_buttons(self) -> None:
        run, step, reset, debug, configure, quit_button = self.buttons
        modal = self.config_overlay is not None or self.legend_overlay is not None
        run.label = "Pausar" if self.view.running else "Iniciar"
        run.enabled = step.enabled = not self.finished and not modal
        reset.enabled = debug.enabled = quit_button.enabled = not modal
        configure.enabled = self.can_configure and not modal
        debug.active = self.view.debug

    def render(self, surface: pygame.Surface) -> None:
        mouse = pygame.mouse.get_pos()
        layout = self.renderer.draw(surface, self.snapshot, self.view, self.buttons, mouse)
        if self.config_overlay is not None:
            self.config_overlay.draw(surface, content_area(layout), mouse)
        elif self.legend_overlay is not None:
            self.legend_overlay.draw(surface, content_area(layout), mouse, self.view.time)

    # ------------------------------------------------------------------
    def run(self, max_frames: Optional[int] = None) -> None:
        pygame.init()
        try:
            screen = pygame.display.set_mode(self.window_size, pygame.RESIZABLE)
            pygame.display.set_caption(WINDOW_TITLE)
            clock = pygame.time.Clock()
            frames = 0
            while self.alive:
                dt = clock.tick(60) / 1000.0
                for event in pygame.event.get():
                    if event.type == pygame.VIDEORESIZE and (event.w < MIN_WINDOW[0] or event.h < MIN_WINDOW[1]):
                        size = (max(event.w, MIN_WINDOW[0]), max(event.h, MIN_WINDOW[1]))
                        screen = pygame.display.set_mode(size, pygame.RESIZABLE)
                    self.handle_event(event)
                if not self.alive:
                    break
                self.update(dt)
                # Lido a cada frame: o layout acompanha o tamanho atual da janela.
                screen = pygame.display.get_surface() or screen
                self.render(screen)
                pygame.display.flip()
                frames += 1
                if max_frames is not None and frames >= max_frames:
                    break
        finally:
            pygame.quit()
