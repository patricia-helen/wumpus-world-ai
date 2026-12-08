"""Apresentação das decisões do agente: rótulos das ações, tipo de decisão e inferência.

A classificação usa apenas o que a própria interface já exibe (ação executada,
justificativa do agente e se ele carrega o ouro); não altera nem consulta a lógica
de decisão e nunca lê o mapa real.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Optional, Tuple

import pygame

from .components import Color, Palette

# Ações do agente real (português) e do roteiro de demonstração (inglês).
ACTION_DESCRIPTIONS = {
    "SUBIR": "mover para cima",
    "DESCER": "mover para baixo",
    "IR_A_ESQUERDA": "mover para a esquerda",
    "IR_A_DIREITA": "mover para a direita",
    "PEGAR_OURO": "pegar o ouro",
    "ESCALAR": "sair da caverna",
    "ATIRAR_PARA_CIMA": "atirar para cima",
    "ATIRAR_PARA_BAIXO": "atirar para baixo",
    "ATIRAR_PARA_ESQUERDA": "atirar para a esquerda",
    "ATIRAR_PARA_DIREITA": "atirar para a direita",
    "MOVE_UP": "mover para cima",
    "MOVE_DOWN": "mover para baixo",
    "MOVE_LEFT": "mover para a esquerda",
    "MOVE_RIGHT": "mover para a direita",
    "GRAB": "pegar o ouro",
    "CLIMB": "sair da caverna",
    "SHOOT_UP": "atirar para cima",
    "SHOOT_DOWN": "atirar para baixo",
    "SHOOT_LEFT": "atirar para a esquerda",
    "SHOOT_RIGHT": "atirar para a direita",
}

MOVES = {"SUBIR", "DESCER", "IR_A_ESQUERDA", "IR_A_DIREITA", "MOVE_UP", "MOVE_DOWN", "MOVE_LEFT", "MOVE_RIGHT"}
SHOTS = {a for a in ACTION_DESCRIPTIONS if a.startswith(("ATIRAR_", "SHOOT_"))}

# tipo -> (título, cor, ícone)
DECISION_KINDS = {
    "start": ("Início da partida", Palette.TEXT_MUTED, "dot"),
    "explore": ("Exploração segura", Palette.ACCENT, "arrow"),
    "risk": ("Avanço sob risco", Palette.WARNING, "warning"),
    "shoot": ("Disparo da flecha", Palette.DANGER, "target"),
    "probe": ("Sondagem com a flecha", Palette.DANGER, "target"),
    "grab": ("Coleta do ouro", Palette.GOLD, "gold"),
    "return": ("Retorno à origem", Palette.BREEZE, "home"),
    "evacuate": ("Retorno para desistir", Palette.WARNING, "home"),
    "give_up": ("Desistência", Palette.WARNING, "flag"),
    "exit": ("Saída com o ouro", Palette.SUCCESS, "check"),
    "move": ("Movimento", Palette.TEXT_MUTED, "arrow"),
}
INFERENCE_COLOR: Color = Palette.SUCCESS

# Frases de dedução que o motor de inferência antepõe à justificativa.
_INFERENCE = re.compile(
    r"^(Sem brisa/fedor em .*?provados seguros\.|"
    r"Eliminação por (?:brisa|fedor) em .*?confirmado em \(\d+, \d+\)\.)\s*(.*)$",
    re.DOTALL,
)


@dataclass(frozen=True)
class Decision:
    kind: str
    title: str
    color: Color
    icon: str
    inference: Optional[str]   # dedução lógica feita neste turno (se houver)
    motive: str                # justificativa da escolha da ação


def split_reasoning(reasoning: str) -> Tuple[Optional[str], str]:
    match = _INFERENCE.match(reasoning.strip())
    if not match:
        return None, reasoning.strip()
    return match.group(1), match.group(2).strip()


def classify_decision(action: Optional[str], reasoning: str, has_gold: bool) -> Decision:
    inference, motive = split_reasoning(reasoning or "")
    text = motive.lower()
    if action is None:
        kind = "start"
    elif action in ("PEGAR_OURO", "GRAB"):
        kind = "grab"
    elif action in ("ESCALAR", "CLIMB"):
        kind = "exit" if has_gold else "give_up"
    elif action in SHOTS:
        kind = "probe" if "sondando" in text else "shoot"
    elif action in MOVES:
        if has_gold:
            kind = "return"
        elif "sondar" in text:
            kind = "probe"
        elif "retornando a" in text or "evacuar" in text:
            kind = "evacuate"
        elif "explorando célula segura" in text:
            kind = "explore"
        elif "impasse lógico" in text:
            kind = "risk"
        else:
            kind = "move"
    else:
        kind = "move"
    title, color, icon = DECISION_KINDS[kind]
    return Decision(kind, title, color, icon, inference, motive or "—")


# ----------------------------------------------------------------------------
# Ícones (primitivas, sem assets)
# ----------------------------------------------------------------------------

def draw_decision_icon(surface: pygame.Surface, icon: str, center: Tuple[int, int], size: int, color: Color) -> None:
    cx, cy = center
    s = size / 2
    w = max(2, size // 7)
    if icon == "arrow":
        pygame.draw.polygon(surface, color, [(cx - s, cy - s * 0.8), (cx + s, cy), (cx - s, cy + s * 0.8),
                                             (cx - s * 0.45, cy)])
    elif icon == "warning":
        pygame.draw.polygon(surface, color, [(cx, cy - s), (cx + s, cy + s * 0.85), (cx - s, cy + s * 0.85)], w)
        pygame.draw.line(surface, color, (cx, cy - s * 0.3), (cx, cy + s * 0.25), w)
        pygame.draw.circle(surface, color, (cx, cy + s * 0.55), max(1, w // 2 + 1))
    elif icon == "target":
        pygame.draw.circle(surface, color, (cx, cy), int(s), w)
        pygame.draw.circle(surface, color, (cx, cy), max(2, int(s * 0.35)))
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            pygame.draw.line(surface, color, (cx + dx * s * 0.6, cy + dy * s * 0.6),
                             (cx + dx * s * 1.25, cy + dy * s * 1.25), w)
    elif icon == "gold":
        pygame.draw.polygon(surface, color, [(cx, cy - s), (cx + s * 0.8, cy), (cx, cy + s), (cx - s * 0.8, cy)])
    elif icon == "home":
        pygame.draw.polygon(surface, color, [(cx - s, cy - s * 0.05), (cx, cy - s), (cx + s, cy - s * 0.05)], w)
        pygame.draw.rect(surface, color, pygame.Rect(cx - s * 0.65, cy - s * 0.05, s * 1.3, s * 1.0), w)
    elif icon == "flag":
        pygame.draw.line(surface, color, (cx - s * 0.6, cy - s), (cx - s * 0.6, cy + s), w)
        pygame.draw.polygon(surface, color, [(cx - s * 0.6, cy - s), (cx + s, cy - s * 0.5), (cx - s * 0.6, cy)])
    elif icon == "check":
        pygame.draw.circle(surface, color, (cx, cy), int(s), w)
        pygame.draw.lines(surface, color, False, [(cx - s * 0.45, cy), (cx - s * 0.1, cy + s * 0.35),
                                                  (cx + s * 0.5, cy - s * 0.35)], w)
    elif icon == "bulb":  # inferência
        pygame.draw.circle(surface, color, (cx, cy - s * 0.2), int(s * 0.7), w)
        pygame.draw.line(surface, color, (cx - s * 0.35, cy + s * 0.75), (cx + s * 0.35, cy + s * 0.75), w)
        for k in range(3):
            ang = math.pi * (1.15 + 0.35 * k)
            pygame.draw.line(surface, color, (cx + math.cos(ang) * s * 0.95, cy - s * 0.2 + math.sin(ang) * s * 0.95),
                             (cx + math.cos(ang) * s * 1.25, cy - s * 0.2 + math.sin(ang) * s * 1.25), max(1, w - 1))
    else:
        pygame.draw.circle(surface, color, (cx, cy), max(2, int(s * 0.45)))
