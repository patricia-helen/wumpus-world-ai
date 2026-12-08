"""Configuração da partida pela interface: modelo validado e painel sobreposto ao tabuleiro.

O painel só edita um rascunho. A configuração vale a partir da próxima partida,
quando ``WumpusApp`` cria uma fonte de simulação nova (ambiente e agente novos).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import pygame

from .components import (
    Color, FontBook, Palette, draw_alpha_rect, draw_text, draw_wumpus, fit_text, lerp_color, wrap_limited,
)

SIZE_OPTIONS = (4, 6, 8)
WUMPUS_OPTIONS = (1, 2)
# chave, nome, descrição, selo
STRATEGIES: Tuple[Tuple[str, str, str, str], ...] = (
    ("original", "Original", "Lógica + A*, desempate por Q-Learning na fronteira de risco", "PADRÃO"),
    ("cautelosa", "Cautelosa", "Nunca entra em célula não provada: sonda com a flecha ou evacua", "EXPERIMENTAL"),
)
STRATEGY_NAMES = {key: name for key, name, _, _ in STRATEGIES}
MIN_SIZE = 4
MIN_INTERVAL, MAX_INTERVAL, INTERVAL_STEP = 0.2, 2.0, 0.2
SEED_MAX_DIGITS = 9


@dataclass(frozen=True)
class MatchConfig:
    size: int = 4
    wumpus: int = 1
    strategy: str = "original"
    interval: float = 0.6
    seed: Optional[int] = None

    def validate(self) -> "MatchConfig":
        """Recusa combinações que gerariam um mundo inválido; devolve a própria configuração."""
        if not isinstance(self.size, int) or self.size < MIN_SIZE:
            raise ValueError(f"O tabuleiro deve ter ao menos {MIN_SIZE}×{MIN_SIZE}.")
        if not isinstance(self.wumpus, int) or self.wumpus < 0:
            raise ValueError("A quantidade de Wumpus não pode ser negativa.")
        if self.strategy not in STRATEGY_NAMES:
            raise ValueError(f"Estratégia desconhecida: {self.strategy}.")
        if not MIN_INTERVAL - 1e-9 <= self.interval <= MAX_INTERVAL + 1e-9:
            raise ValueError(f"A velocidade deve ficar entre {MIN_INTERVAL} s e {MAX_INTERVAL} s por passo.")
        if self.seed is not None and not 0 <= self.seed < 10 ** SEED_MAX_DIGITS:
            raise ValueError(f"A semente deve ter no máximo {SEED_MAX_DIGITS} dígitos.")
        return self


def clamp_interval(value: float) -> float:
    return round(max(MIN_INTERVAL, min(MAX_INTERVAL, value)), 2)


def format_interval(value: float) -> str:
    return f"{value:.1f}".replace(".", ",") + " s"


def speed_name(interval: float) -> str:
    if interval <= 0.3:
        return "muito rápida"
    if interval <= 0.6:
        return "rápida"
    if interval <= 1.0:
        return "normal"
    return "lenta"


def match_tags(config: Optional[MatchConfig], seed: Optional[int]) -> List[Tuple[str, Color]]:
    """Etiquetas do cabeçalho que resumem a partida atual."""
    if config is None:
        return []
    return [
        (f"{config.size} × {config.size}", Palette.ACCENT),
        (f"{config.wumpus} Wumpus", Palette.DANGER),
        (f"semente {seed}" if seed is not None else "semente aleatória", Palette.TEXT_MUTED),
    ]


# ----------------------------------------------------------------------------
# Painel de configuração
# ----------------------------------------------------------------------------

CARD_MAX_W = 620
PAD = 20


class ConfigOverlay:
    """Painel modal desenhado sobre a área do tabuleiro.

    ``handle_event`` devolve ``"apply"`` (iniciar nova partida), ``"cancel"`` ou ``None``.
    """

    def __init__(self, config: MatchConfig, fonts: Optional[FontBook] = None,
                 rng: Optional[random.Random] = None) -> None:
        self.fonts = fonts or FontBook()
        self.rng = rng or random.Random()
        self.size, self.wumpus, self.strategy = config.size, config.wumpus, config.strategy
        self.interval = clamp_interval(config.interval)
        self.seed_text = "" if config.seed is None else str(config.seed)
        self.error = ""
        self.size_options = tuple(sorted({*SIZE_OPTIONS, config.size}))
        self.wumpus_options = tuple(sorted({*WUMPUS_OPTIONS, config.wumpus}))
        self.card = pygame.Rect(0, 0, 0, 0)
        self._hits: List[Tuple[pygame.Rect, str, object]] = []

    # ------------------------------------------------------------------
    def draft(self) -> MatchConfig:
        seed = int(self.seed_text) if self.seed_text else None
        return MatchConfig(self.size, self.wumpus, self.strategy, self.interval, seed).validate()

    def select(self, kind: str, value: object = None) -> Optional[str]:
        """Aplica um clique/atalho ao rascunho; devolve a ação para o app quando houver."""
        self.error = ""
        if kind == "size":
            self.size = int(value)  # type: ignore[arg-type]
        elif kind == "wumpus":
            self.wumpus = int(value)  # type: ignore[arg-type]
        elif kind == "strategy":
            self.strategy = str(value)
        elif kind == "speed":
            self.interval = clamp_interval(self.interval + INTERVAL_STEP * int(value))  # type: ignore[arg-type]
        elif kind == "seed_random":
            self.seed_text = str(self.rng.randrange(1, 1_000_000))
        elif kind == "seed_clear":
            self.seed_text = ""
        elif kind in ("apply", "cancel"):
            return kind
        return None

    def type_seed(self, char: str) -> None:
        if char.isdigit() and char.isascii() and len(self.seed_text) < SEED_MAX_DIGITS:
            self.seed_text = (self.seed_text + char).lstrip("0") or "0"
            self.error = ""

    def handle_event(self, event: pygame.event.Event) -> Optional[str]:
        if event.type == pygame.MOUSEBUTTONDOWN and getattr(event, "button", 0) == 1:
            for rect, kind, value in self._hits:
                if rect.collidepoint(event.pos):
                    return self.select(kind, value)
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                return "cancel"
            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                return "apply"
            if event.key == pygame.K_BACKSPACE:
                self.seed_text = self.seed_text[:-1]
            elif event.key == pygame.K_DELETE:
                self.seed_text = ""
            else:
                self.type_seed(getattr(event, "unicode", "") or "")
        return None

    # ------------------------------------------------------------------
    # Desenho
    # ------------------------------------------------------------------
    def draw(self, surface: pygame.Surface, area: pygame.Rect, mouse_pos: Tuple[int, int] = (-1, -1)) -> None:
        f = self.fonts
        self._hits = []
        draw_alpha_rect(surface, area, Palette.BG, 215, radius=14)

        compact = area.height < 600
        gap = 12 if compact else 16
        heights = {"size": 44, "wumpus": 54, "strategy": 72, "bottom": 40}
        label_h = 22
        footer_h = 18 + 8 + 44
        content_h = 48 + gap + 4 * (label_h + gap) + sum(heights.values()) + footer_h
        card = pygame.Rect(0, 0, min(CARD_MAX_W, area.width - 24), min(area.height - 24, content_h + 2 * PAD))
        card.center = area.center
        self.card = card
        pygame.draw.rect(surface, Palette.SURFACE, card, border_radius=14)
        pygame.draw.rect(surface, Palette.BORDER, card, 1, border_radius=14)
        pygame.draw.line(surface, Palette.ACCENT, (card.x + 14, card.y), (card.right - 14, card.y), 3)

        inner = card.inflate(-2 * PAD, -2 * PAD)
        x, y, w = inner.x, inner.y, inner.width
        draw_text(surface, "Nova partida", f.get(22, bold=True), Palette.TEXT, (x, y))
        draw_text(surface, "As escolhas valem a partir da próxima partida; a atual não é alterada.",
                  f.get(13), Palette.TEXT_MUTED, (x, y + 30))
        y += 48 + gap

        y = self._section(surface, "Tamanho do tabuleiro", x, y, label_h)
        self._draw_size_row(surface, pygame.Rect(x, y, w, heights["size"]), mouse_pos)
        y += heights["size"] + gap

        y = self._section(surface, "Quantidade de Wumpus", x, y, label_h)
        self._draw_wumpus_row(surface, pygame.Rect(x, y, w, heights["wumpus"]), mouse_pos)
        y += heights["wumpus"] + gap

        y = self._section(surface, "Estratégia do agente", x, y, label_h)
        self._draw_strategy_row(surface, pygame.Rect(x, y, w, heights["strategy"]), mouse_pos)
        y += heights["strategy"] + gap

        col_gap = 16
        speed_w = (w - col_gap) * 2 // 5
        self._section(surface, "Velocidade", x, y, label_h)
        self._section(surface, "Semente (opcional)", x + speed_w + col_gap, y, label_h)
        y += label_h
        self._draw_speed(surface, pygame.Rect(x, y, speed_w, heights["bottom"]), mouse_pos)
        self._draw_seed(surface, pygame.Rect(x + speed_w + col_gap, y, w - speed_w - col_gap, heights["bottom"]),
                        mouse_pos)

        footer = pygame.Rect(x, inner.bottom - 44, w, 44)
        message, color = (self.error, Palette.DANGER) if self.error else (
            "Enter inicia · Esc cancela · digite números para a semente", Palette.TEXT_DIM)
        draw_text(surface, fit_text(message, f.get(12), w), f.get(12), color, (x, footer.y - 10), "midleft")
        cancel = pygame.Rect(x, footer.y, w // 3, footer.height)
        apply = pygame.Rect(cancel.right + 10, footer.y, w - cancel.width - 10, footer.height)
        self._button(surface, cancel, "Cancelar", "cancel", mouse_pos)
        self._button(surface, apply, "Iniciar nova partida", "apply", mouse_pos, primary=True)

    def _section(self, surface: pygame.Surface, title: str, x: int, y: int, label_h: int) -> int:
        draw_text(surface, title.upper(), self.fonts.get(12, bold=True), Palette.TEXT_MUTED, (x, y))
        return y + label_h

    def _option(self, surface: pygame.Surface, rect: pygame.Rect, selected: bool, accent: Color,
                mouse_pos: Tuple[int, int], kind: str, value: object) -> Color:
        fill = lerp_color(Palette.SURFACE_ALT, accent, 0.22) if selected else Palette.SURFACE_ALT
        if rect.collidepoint(mouse_pos):
            fill = lerp_color(fill, (255, 255, 255), 0.08)
        pygame.draw.rect(surface, fill, rect, border_radius=10)
        pygame.draw.rect(surface, accent if selected else Palette.BORDER, rect, 2 if selected else 1, border_radius=10)
        self._hits.append((rect, kind, value))
        return fill

    def _row(self, rect: pygame.Rect, count: int, gap: int = 10) -> List[pygame.Rect]:
        width = (rect.width - gap * (count - 1)) // count
        return [pygame.Rect(rect.x + i * (width + gap), rect.y, width, rect.height) for i in range(count)]

    def _draw_size_row(self, surface: pygame.Surface, rect: pygame.Rect, mouse_pos: Tuple[int, int]) -> None:
        for cell, n in zip(self._row(rect, len(self.size_options)), self.size_options):
            selected = n == self.size
            self._option(surface, cell, selected, Palette.ACCENT, mouse_pos, "size", n)
            icon = pygame.Rect(0, 0, 20, 20)
            label = f"{n} × {n}"
            font = self.fonts.get(16, bold=True)
            total = icon.width + 10 + font.size(label)[0]
            icon.midleft = (cell.centerx - total // 2, cell.centery)
            color = Palette.ACCENT if selected else Palette.TEXT_DIM
            step = icon.width / min(n, 8)
            for k in range(1, min(n, 8)):
                pygame.draw.line(surface, color, (icon.x + k * step, icon.y), (icon.x + k * step, icon.bottom))
                pygame.draw.line(surface, color, (icon.x, icon.y + k * step), (icon.right, icon.y + k * step))
            pygame.draw.rect(surface, color, icon, 1)
            draw_text(surface, label, font, Palette.TEXT if selected else Palette.TEXT_MUTED,
                      (icon.right + 10, cell.centery), "midleft")

    def _draw_wumpus_row(self, surface: pygame.Surface, rect: pygame.Rect, mouse_pos: Tuple[int, int]) -> None:
        for cell, n in zip(self._row(rect, len(self.wumpus_options)), self.wumpus_options):
            selected = n == self.wumpus
            self._option(surface, cell, selected, Palette.DANGER, mouse_pos, "wumpus", n)
            font = self.fonts.get(16, bold=True)
            label = f"{n} Wumpus"
            radius = 11
            shown = min(n, 3)
            total = shown * (2 * radius + 6) + 8 + font.size(label)[0]
            gx = cell.centerx - total // 2 + radius
            for _ in range(shown):
                draw_wumpus(surface, (gx, cell.centery + 3), radius)
                gx += 2 * radius + 6
            draw_text(surface, label, font, Palette.DANGER if selected else Palette.TEXT_MUTED,
                      (gx - radius + 8, cell.centery), "midleft")

    def _draw_strategy_row(self, surface: pygame.Surface, rect: pygame.Rect, mouse_pos: Tuple[int, int]) -> None:
        f = self.fonts
        for cell, (key, name, description, badge) in zip(self._row(rect, len(STRATEGIES)), STRATEGIES):
            selected = key == self.strategy
            badge_color = Palette.SUCCESS if key == "original" else Palette.WARNING
            self._option(surface, cell, selected, Palette.ACCENT, mouse_pos, "strategy", key)
            body = cell.inflate(-24, -16)
            dot = (body.x + 7, body.y + 10)
            pygame.draw.circle(surface, Palette.ACCENT if selected else Palette.TEXT_DIM, dot, 7, 2)
            if selected:
                pygame.draw.circle(surface, Palette.ACCENT, dot, 3)
            draw_text(surface, name, f.get(15, bold=True), Palette.TEXT if selected else Palette.TEXT_MUTED,
                      (body.x + 20, dot[1]), "midleft")
            badge_font = f.get(10, bold=True)
            badge_rect = pygame.Rect(0, 0, badge_font.size(badge)[0] + 12, 18)
            badge_rect.midright = (body.right, dot[1])
            draw_alpha_rect(surface, badge_rect, badge_color, 40, radius=9)
            pygame.draw.rect(surface, badge_color, badge_rect, 1, border_radius=9)
            draw_text(surface, badge, badge_font, badge_color, badge_rect.center, "center")
            small = f.get(12)
            for i, line in enumerate(wrap_limited(description, small, body.width, 2)):
                draw_text(surface, line, small, Palette.TEXT_MUTED, (body.x, body.y + 24 + i * 16))

    def _draw_speed(self, surface: pygame.Surface, rect: pygame.Rect, mouse_pos: Tuple[int, int]) -> None:
        minus = pygame.Rect(rect.x, rect.y, rect.height, rect.height)
        plus = pygame.Rect(rect.right - rect.height, rect.y, rect.height, rect.height)
        # "−" aumenta o intervalo (mais lenta); "+" acelera, como as teclas da aplicação.
        self._button(surface, minus, "−", "speed", mouse_pos, value=1, enabled=self.interval < MAX_INTERVAL)
        self._button(surface, plus, "+", "speed", mouse_pos, value=-1, enabled=self.interval > MIN_INTERVAL)
        mid = pygame.Rect(minus.right + 6, rect.y, plus.left - minus.right - 12, rect.height)
        pygame.draw.rect(surface, Palette.BG, mid, border_radius=8)
        draw_text(surface, format_interval(self.interval), self.fonts.get(15, bold=True), Palette.TEXT,
                  (mid.centerx, mid.centery - 7), "center")
        draw_text(surface, fit_text(speed_name(self.interval), self.fonts.get(11), mid.width - 4), self.fonts.get(11),
                  Palette.TEXT_MUTED, (mid.centerx, mid.centery + 10), "center")

    def _draw_seed(self, surface: pygame.Surface, rect: pygame.Rect, mouse_pos: Tuple[int, int]) -> None:
        f = self.fonts
        button_w = 78
        clear = pygame.Rect(rect.right - button_w, rect.y, button_w, rect.height)
        draw_btn = pygame.Rect(clear.x - 8 - button_w, rect.y, button_w, rect.height)
        field = pygame.Rect(rect.x, rect.y, draw_btn.x - 8 - rect.x, rect.height)
        pygame.draw.rect(surface, Palette.BG, field, border_radius=8)
        pygame.draw.rect(surface, Palette.ACCENT, field, 1, border_radius=8)
        mono = f.get(16, bold=True, mono=True)
        if self.seed_text:
            text_rect = draw_text(surface, self.seed_text, mono, Palette.TEXT, (field.x + 12, field.centery), "midleft")
            caret_x = text_rect.right + 2
        else:
            draw_text(surface, fit_text("aleatória", f.get(14), field.width - 24), f.get(14), Palette.TEXT_DIM,
                      (field.x + 12, field.centery), "midleft")
            caret_x = field.x + 10
        if (pygame.time.get_ticks() // 500) % 2 == 0:
            pygame.draw.line(surface, Palette.ACCENT, (caret_x, field.y + 10), (caret_x, field.bottom - 10), 2)
        self._button(surface, draw_btn, "Sortear", "seed_random", mouse_pos)
        self._button(surface, clear, "Limpar", "seed_clear", mouse_pos, enabled=bool(self.seed_text))

    def _button(self, surface: pygame.Surface, rect: pygame.Rect, label: str, kind: str,
                mouse_pos: Tuple[int, int], value: object = None, primary: bool = False, enabled: bool = True) -> None:
        if not enabled:
            fill, border, text = Palette.SURFACE_ALT, Palette.BORDER, Palette.TEXT_DIM
        elif primary:
            fill, border, text = Palette.ACCENT, Palette.ACCENT, Palette.BG
        else:
            fill, border, text = Palette.SURFACE_ALT, Palette.BORDER, Palette.TEXT
        if enabled and rect.collidepoint(mouse_pos):
            fill = lerp_color(fill, (255, 255, 255), 0.12)
        pygame.draw.rect(surface, fill, rect, border_radius=8)
        pygame.draw.rect(surface, border, rect, 1, border_radius=8)
        font = self.fonts.get(18 if label in ("−", "+") else 14, bold=True)
        draw_text(surface, fit_text(label, font, rect.width - 8), font, text, rect.center, "center")
        if enabled:
            self._hits.append((rect, kind, value))


def option_rects(overlay: ConfigOverlay, kind: str) -> Sequence[Tuple[pygame.Rect, object]]:
    """Áreas clicáveis desenhadas por último (usado pelos testes e por automações)."""
    return [(rect, value) for rect, k, value in overlay._hits if k == kind]
