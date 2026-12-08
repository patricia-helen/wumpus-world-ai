"""Legenda do tabuleiro: linha compacta sob o tabuleiro e painel completo (tecla L).

Os textos seguem o comportamento implementado:
- estados e percentuais vêm do mapa mental do agente (``Snapshot.knowledge``);
- brisa/fedor/brilho/colisão/grito seguem ``World.get_percepts`` (vizinhas = cima, baixo,
  esquerda e direita; o fedor vem só de Wumpus vivo; a colisão ocorre ao tentar sair do
  tabuleiro; o grito, quando a flecha mata um Wumpus).
A legenda não lê o mapa real.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import pygame

from .components import (
    CELL_STYLES, PERCEPT_STYLES, FontBook, Palette, draw_agent, draw_alpha_rect, draw_check, draw_gold, draw_pit,
    draw_pit_suspect, draw_text, draw_wumpus, draw_wumpus_suspect, lerp_color, wrap_text,
)
from .view_state import KnowledgeState

PERCEPT_COLORS = {key: color for key, _, _, color in PERCEPT_STYLES}
PERCEPT_SHORT = {key: short for key, _, short, _ in PERCEPT_STYLES}

# ícone, rótulo curto (linha compacta)
COMPACT_ITEMS: Tuple[Tuple[str, str], ...] = (
    ("unknown", "Desconhecida"),
    ("visited", "Visitada"),
    ("safe", "Segura"),
    ("wumpus_suspect", "Possível Wumpus"),
    ("wumpus", "Wumpus"),
    ("pit_suspect", "Possível poço"),
    ("pit", "Poço"),
    ("percept:breeze", "Brisa"),
    ("percept:stench", "Fedor"),
    ("percept:glitter", "Brilho"),
)
LINK_LABEL = "Legenda completa · L"

# seção -> [(ícone, título, descrição)]
SECTIONS: Tuple[Tuple[str, Tuple[Tuple[str, str, str], ...]], ...] = (
    ("Conhecimento do agente", (
        ("unknown", "? Desconhecida", "Sem informação ainda."),
        ("visited", "Visitada", "O agente já passou por aqui."),
        ("safe", "Segura (marca de visto)", "Provada segura; ainda não visitada."),
        ("wumpus_suspect", "W? Possível Wumpus", "Fedor ao lado; % = risco estimado."),
        ("wumpus", "W! Wumpus confirmado", "Posição deduzida por inferência."),
        ("pit_suspect", "P? Possível poço", "Brisa ao lado; % = risco estimado."),
        ("pit", "P! Poço confirmado", "Posição deduzida por inferência."),
    )),
    ("Elementos visuais", (
        ("agent", "Explorador", "O agente; o rosto reage ao que sente."),
        ("highlight", "Destaque luminoso", "Borda pulsante: posição atual."),
        ("trail", "Linha de percurso", "Caminho já percorrido."),
        ("monster", "Monstro desenhado", "Wumpus confirmado (W!)."),
        ("silhouette", "Silhueta escura", "Suspeita de Wumpus (W?)."),
        ("gold", "Pepita dourada", "Ouro onde o agente sentiu brilho."),
        ("badges", "Selos B · F · O", "O que o agente sentiu na célula."),
    )),
    ("Percepções", (
        ("percept:breeze", "Brisa", "Poço em célula vizinha."),
        ("percept:stench", "Fedor", "Wumpus vivo em célula vizinha."),
        ("percept:glitter", "Brilho", "Ouro na célula atual."),
        ("percept:bump", "Colisão", "Bateu na parede; não se moveu."),
        ("percept:scream", "Grito", "A flecha matou um Wumpus."),
    )),
)
FOOTNOTE = "Vizinhas: cima, baixo, esquerda e direita. O tabuleiro mostra só o que o agente sabe; " \
           "o mapa real aparece apenas na Depuração (D)."
CLOSE_HINT = "L ou Esc fecha"

_STATE_FOR_ICON = {
    "unknown": KnowledgeState.UNKNOWN, "visited": KnowledgeState.VISITED, "safe": KnowledgeState.SAFE,
    "wumpus_suspect": KnowledgeState.POSSIBLE_WUMPUS, "wumpus": KnowledgeState.POSSIBLE_WUMPUS,
    "monster": KnowledgeState.POSSIBLE_WUMPUS, "silhouette": KnowledgeState.POSSIBLE_WUMPUS,
    "pit_suspect": KnowledgeState.POSSIBLE_PIT, "pit": KnowledgeState.POSSIBLE_PIT,
    "highlight": KnowledgeState.VISITED, "trail": KnowledgeState.VISITED, "agent": KnowledgeState.VISITED,
    "gold": KnowledgeState.VISITED, "badges": KnowledgeState.VISITED,
}


def compact_icon_width(icon: str, fonts: FontBook) -> int:
    if icon.startswith("percept:"):
        return fonts.get(12, bold=True).size(PERCEPT_SHORT[icon.split(":")[1]])[0] + 20
    return 20


def _cell(surface: pygame.Surface, rect: pygame.Rect, state: str) -> Tuple[int, int, int]:
    style = CELL_STYLES[state]
    radius = max(3, rect.width // 6)
    pygame.draw.rect(surface, style.fill, rect, border_radius=radius)
    pygame.draw.rect(surface, lerp_color(style.fill, style.accent, 0.55), rect, 1, border_radius=radius)
    return style.accent


def draw_legend_icon(surface: pygame.Surface, icon: str, rect: pygame.Rect, fonts: FontBook, t: float = 0.0) -> None:
    """Miniatura com a mesma aparência usada no tabuleiro."""
    if icon.startswith("percept:"):
        key = icon.split(":")[1]
        color = PERCEPT_COLORS[key]
        font = fonts.get(12, bold=True)
        pill = pygame.Rect(0, 0, max(rect.height, font.size(PERCEPT_SHORT[key])[0] + 12), min(rect.height, 20))
        pill.center = rect.center
        draw_alpha_rect(surface, pill, color, 45, radius=pill.height // 2)
        pygame.draw.rect(surface, color, pill, 1, border_radius=pill.height // 2)
        draw_text(surface, PERCEPT_SHORT[key], font, color, pill.center, "center")
        return
    accent = _cell(surface, rect, _STATE_FOR_ICON.get(icon, KnowledgeState.UNKNOWN))
    cx, cy = rect.center
    s = rect.width
    if icon == "unknown":
        draw_text(surface, "?", fonts.get(max(11, s // 2), bold=True), accent, rect.center, "center")
    elif icon == "safe":
        draw_check(surface, rect.center, max(4, s // 4), accent)
    elif icon in ("wumpus", "monster"):
        draw_wumpus(surface, (cx, cy + s * 0.08), s * 0.3, t=t)
    elif icon in ("wumpus_suspect", "silhouette"):
        draw_wumpus_suspect(surface, (cx, cy + s * 0.08), s * 0.3, accent, t=t)
    elif icon == "pit":
        draw_pit(surface, rect.center, s * 0.32)
    elif icon == "pit_suspect":
        draw_pit_suspect(surface, rect.center, s * 0.3, accent)
    elif icon == "agent":
        draw_agent(surface, (cx, cy + s * 0.04), s * 0.3, t=t)
    elif icon == "highlight":
        pygame.draw.rect(surface, Palette.ACCENT, rect.inflate(-2, -2), 2, border_radius=max(3, s // 6))
        pygame.draw.circle(surface, (255, 244, 200), (cx, cy), max(2, s // 8))
    elif icon == "trail":
        pygame.draw.line(surface, lerp_color(Palette.SURFACE, Palette.ACCENT, 0.6),
                         (rect.x + 4, cy), (rect.right - 4, cy), max(2, s // 10))
        for x in (rect.x + 5, cx, rect.right - 5):
            pygame.draw.circle(surface, lerp_color(Palette.SURFACE, Palette.ACCENT, 0.7), (x, cy), max(2, s // 9))
    elif icon == "gold":
        draw_gold(surface, rect.center, s * 0.26, t=t)
    elif icon == "badges":
        dot = max(2, s // 9)
        for k, key in enumerate(("breeze", "stench", "glitter")):
            pygame.draw.circle(surface, PERCEPT_COLORS[key], (rect.x + s * (0.25 + 0.25 * k), cy), dot)


# ----------------------------------------------------------------------------
# Painel completo
# ----------------------------------------------------------------------------

class LegendOverlay:
    """Painel modal sobre a área do tabuleiro. ``handle_event`` devolve ``"close"`` ou ``None``."""

    CARD_MAX_W = 780

    def __init__(self, fonts: Optional[FontBook] = None) -> None:
        self.fonts = fonts or FontBook()
        self.card = pygame.Rect(0, 0, 0, 0)
        self.close_rect = pygame.Rect(0, 0, 0, 0)
        self.text_rects: List[pygame.Rect] = []   # áreas ocupadas por texto (para os testes de sobreposição)
        self.overflow = False
        self.wide = False   # três colunas (True) ou duas, conforme a largura disponível

    def handle_event(self, event: pygame.event.Event) -> Optional[str]:
        if event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_l):
            return "close"
        if event.type == pygame.MOUSEBUTTONDOWN and getattr(event, "button", 0) == 1:
            if self.close_rect.collidepoint(event.pos) or not self.card.collidepoint(event.pos):
                return "close"
        return None

    def _layout(self, area: pygame.Rect):
        f = self.fonts
        card = pygame.Rect(0, 0, min(self.CARD_MAX_W, area.width - 24), area.height - 24)
        inner_w = card.width - 40
        wide = inner_w >= 680  # três colunas quando há largura; senão duas (percepções embaixo)
        gap = 18
        col_w = (inner_w - 2 * gap) // 3 if wide else (inner_w - gap) // 2
        icon = 26
        text_w = col_w - icon - 10
        desc_font, title_font = f.get(12), f.get(13, bold=True)

        def row_height(desc: str) -> int:
            return max(icon + 4, 18 + 15 * len(wrap_text(desc, desc_font, text_w)))

        def section_height(section) -> int:
            return 22 + sum(row_height(d) + 4 for _, _, d in section[1])

        header_h = 52 if wide else 38
        foot_h = 15 * len(wrap_text(FOOTNOTE, f.get(11), inner_w)) + 8
        if wide:
            body_h = max(section_height(s) for s in SECTIONS)
        else:
            percept_rows = (len(SECTIONS[2][1]) + 1) // 2
            percept_h = 22 + percept_rows * (max(row_height(d) for _, _, d in SECTIONS[2][1]) + 4)
            body_h = max(section_height(SECTIONS[0]), section_height(SECTIONS[1])) + 10 + percept_h
        card.height = min(area.height - 24, header_h + body_h + foot_h + 40)
        card.center = area.center
        return card, wide, col_w, gap, icon, text_w, desc_font, title_font, row_height, header_h, foot_h

    def draw(self, surface: pygame.Surface, area: pygame.Rect, mouse_pos: Tuple[int, int] = (-1, -1),
             t: float = 0.0) -> None:
        f = self.fonts
        self.text_rects = []
        draw_alpha_rect(surface, area, Palette.BG, 215, radius=14)
        (card, wide, col_w, gap, icon, text_w, desc_font, title_font, row_height,
         header_h, foot_h) = self._layout(area)
        self.card, self.wide = card, wide
        pygame.draw.rect(surface, Palette.SURFACE, card, border_radius=14)
        pygame.draw.rect(surface, Palette.BORDER, card, 1, border_radius=14)
        pygame.draw.line(surface, Palette.ACCENT, (card.x + 14, card.y), (card.right - 14, card.y), 3)
        inner = card.inflate(-40, -40)

        self.text_rects.append(draw_text(surface, "Legenda", f.get(20, bold=True), Palette.TEXT, inner.topleft))
        if wide:  # no layout estreito o subtítulo dá lugar às descrições
            self.text_rects.append(draw_text(surface, "Mapa mental do agente, elementos do tabuleiro e percepções.",
                                             f.get(12), Palette.TEXT_MUTED, (inner.x, inner.y + 28)))
        close_font = f.get(12, bold=True)
        self.close_rect = pygame.Rect(0, 0, close_font.size(CLOSE_HINT)[0] + 24, 26)
        self.close_rect.topright = inner.topright
        hover = self.close_rect.collidepoint(mouse_pos)
        pygame.draw.rect(surface, lerp_color(Palette.SURFACE_ALT, (255, 255, 255), 0.1 if hover else 0.0),
                         self.close_rect, border_radius=8)
        pygame.draw.rect(surface, Palette.BORDER, self.close_rect, 1, border_radius=8)
        draw_text(surface, CLOSE_HINT, close_font, Palette.TEXT, self.close_rect.center, "center")

        top = inner.y + header_h

        def draw_section(section, x: int, y: int, columns: int = 1) -> int:
            title, items = section
            self.text_rects.append(draw_text(surface, title.upper(), f.get(11, bold=True), Palette.TEXT_MUTED, (x, y)))
            y += 22
            heights = [row_height(d) for _, _, d in items]
            row_h = max(heights) if columns > 1 else None
            for i, (ic, name, desc) in enumerate(items):
                cx = x + (i % columns) * (col_w + gap)
                h = row_h or heights[i]
                cy = y if columns == 1 else y + (i // columns) * (h + 4)
                icon_rect = pygame.Rect(cx, cy + 2, icon, icon)
                draw_legend_icon(surface, ic, icon_rect, f, t)
                tx = icon_rect.right + 10
                self.text_rects.append(draw_text(surface, name, title_font, Palette.TEXT, (tx, cy)))
                for k, line in enumerate(wrap_text(desc, desc_font, text_w)):
                    self.text_rects.append(draw_text(surface, line, desc_font, Palette.TEXT_MUTED,
                                                     (tx, cy + 17 + 15 * k)))
                if columns == 1:
                    y += h + 4
            if columns > 1:
                y += ((len(items) + columns - 1) // columns) * ((row_h or 0) + 4)
            return y

        if wide:
            bottom = max(draw_section(s, inner.x + k * (col_w + gap), top) for k, s in enumerate(SECTIONS))
        else:
            bottom = max(draw_section(SECTIONS[0], inner.x, top), draw_section(SECTIONS[1], inner.x + col_w + gap, top))
            bottom = draw_section(SECTIONS[2], inner.x, bottom + 10, columns=2)
        y = max(bottom + 4, card.bottom - 20 - foot_h)
        for line in wrap_text(FOOTNOTE, f.get(11), inner.width):
            self.text_rects.append(draw_text(surface, line, f.get(11), Palette.TEXT_DIM, (inner.x, y)))
            y += 15
        # Medido no desenho real: algum texto ficou fora do cartão?
        self.overflow = any(not card.contains(r) for r in self.text_rects)


def legend_texts() -> Sequence[str]:
    """Todos os textos da legenda (usado nos testes de conteúdo)."""
    textos = [label for _, label in COMPACT_ITEMS] + [LINK_LABEL, FOOTNOTE]
    for title, items in SECTIONS:
        textos.append(title)
        for _, name, desc in items:
            textos += [name, desc]
    return textos
