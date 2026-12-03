"""Demonstração da interface com dados simulados.

ATENÇÃO: este módulo NÃO é a inteligência artificial do projeto.

- ``MockWorld`` reproduz a interface pública de ``src.environment.world.World``
  (``get_state``, ``get_percepts``, ``step``, ``reset``) com um mapa fixo,
  apenas para a interface poder ser exercitada antes da integração.
- ``DEMO_SCRIPT`` é um roteiro escrito à mão: cada passo traz a ação, um texto
  explicativo e as anotações do mapa mental. Nada é inferido em tempo de
  execução; a interface sinaliza esses dados como "roteiro simulado".

Execução: ``python -m src.ui.demo`` (na raiz do repositório).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .view_state import KnowledgeCell, KnowledgeState, Position, Snapshot

S = KnowledgeState


class MockWorld:
    """Substituto de ``World`` com mapa fixo e as mesmas regras observáveis."""

    START: Position = (0, 0)
    PITS: Tuple[Position, ...] = ((2, 0), (3, 3))
    WUMPUS: Tuple[Position, ...] = ((0, 3),)
    GOLD: Position = (2, 2)
    MOVES = {"MOVE_UP": (-1, 0), "MOVE_DOWN": (1, 0), "MOVE_LEFT": (0, -1), "MOVE_RIGHT": (0, 1)}

    def __init__(self, size: int = 4) -> None:
        if size < 4:
            raise ValueError("Tamanho mínimo é 4x4.")
        self.size = size
        self.reset()

    def reset(self, seed: Optional[int] = None) -> None:
        self.agent_pos: Position = self.START
        self.agent_alive = True
        self.has_gold = False
        self.arrows = 1
        self.pits = list(self.PITS)
        self.wumpus = list(self.WUMPUS)
        self.gold_pos: Optional[Position] = self.GOLD
        self.steps = 0
        self.done = False
        self.won = False
        self.cause_of_death: Optional[str] = None
        self.bump = False
        self.scream = False

    def _neighbors(self, pos: Position) -> List[Position]:
        r, c = pos
        cand = [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]
        return [(a, b) for a, b in cand if 0 <= a < self.size and 0 <= b < self.size]

    def get_percepts(self) -> Dict[str, bool]:
        if not self.agent_alive or self.done:
            return {}
        near = self._neighbors(self.agent_pos)
        percepts = {
            "breeze": any(p in near for p in self.pits),
            "stench": any(w in near for w in self.wumpus),
            "glitter": self.gold_pos == self.agent_pos,
            "bump": self.bump,
            "scream": self.scream,
        }
        self.bump = self.scream = False
        return percepts

    def step(self, action: str):
        if self.done:
            return {}, True, {"status": "game_over", "cause": self.cause_of_death}
        self.steps += 1
        if action in self.MOVES:
            dr, dc = self.MOVES[action]
            r, c = self.agent_pos[0] + dr, self.agent_pos[1] + dc
            if not (0 <= r < self.size and 0 <= c < self.size):
                self.bump = True
            elif (r, c) in self.pits:
                self.agent_alive, self.cause_of_death = False, "pit"
            elif (r, c) in self.wumpus:
                self.agent_alive, self.cause_of_death = False, "wumpus"
            else:
                self.agent_pos = (r, c)
        elif action == "GRAB" and self.gold_pos == self.agent_pos:
            self.has_gold, self.gold_pos = True, None
        elif action == "CLIMB" and self.has_gold and self.agent_pos == self.START:
            self.won = self.done = True
        elif action.startswith("SHOOT_") and self.arrows > 0:
            self.arrows -= 1
        if not self.agent_alive:
            self.done = True
        info = {
            "status": "won" if self.won else ("dead" if not self.agent_alive else "running"),
            "cause": self.cause_of_death,
            "has_gold": self.has_gold,
            "steps": self.steps,
            "score": self._score(),
        }
        return self.get_percepts(), self.done, info

    def _score(self) -> int:
        if not self.agent_alive:
            return -1000
        return -self.steps + (1000 if self.has_gold else 0) + (500 if self.won else 0)

    def get_state(self) -> dict:
        return {
            "size": self.size,
            "agent_pos": self.agent_pos,
            "agent_alive": self.agent_alive,
            "has_gold": self.has_gold,
            "arrows": self.arrows,
            "pits": list(self.pits),
            "wumpus": list(self.wumpus),
            "gold_pos": self.gold_pos,
            "done": self.done,
            "won": self.won,
        }


@dataclass(frozen=True)
class ScriptedStep:
    action: Optional[str]  # None = estado inicial
    reasoning: str
    notes: Dict[Position, Tuple[str, Optional[float]]] = field(default_factory=dict)


# Roteiro fixo para o mapa do MockWorld. As anotações são escritas à mão para
# ilustrar cada estado visual; não representam o resultado do motor de inferência.
DEMO_SCRIPT: Tuple[ScriptedStep, ...] = (
    ScriptedStep(None, "[Roteiro] Início em (0,0). Sem brisa nem fedor: vizinhos anotados como seguros.",
                 {(0, 1): (S.SAFE, 0.0), (1, 0): (S.SAFE, 0.0)}),
    ScriptedStep("MOVE_RIGHT", "[Roteiro] Avança para (0,1), célula marcada como segura.",
                 {(0, 2): (S.SAFE, 0.0), (1, 1): (S.SAFE, 0.0)}),
    ScriptedStep("MOVE_RIGHT", "[Roteiro] Em (0,2) há fedor: (0,3) e (1,2) anotadas como possível Wumpus.",
                 {(0, 3): (S.POSSIBLE_WUMPUS, 0.5), (1, 2): (S.POSSIBLE_WUMPUS, 0.5)}),
    ScriptedStep("MOVE_LEFT", "[Roteiro] Recuo para (0,1) para explorar por um caminho sem risco."),
    ScriptedStep("MOVE_DOWN", "[Roteiro] Em (1,1) nada é percebido: (1,2) e (2,1) passam a seguras; "
                              "o risco de Wumpus concentra-se em (0,3).",
                 {(1, 2): (S.SAFE, 0.0), (2, 1): (S.SAFE, 0.0), (0, 3): (S.POSSIBLE_WUMPUS, 0.95)}),
    ScriptedStep("MOVE_RIGHT", "[Roteiro] (1,2) sem percepções: (2,2) e (1,3) anotadas como seguras.",
                 {(2, 2): (S.SAFE, 0.0), (1, 3): (S.SAFE, 0.0)}),
    ScriptedStep("MOVE_DOWN", "[Roteiro] Brilho em (2,2): o ouro está na célula atual."),
    ScriptedStep("GRAB", "[Roteiro] Pega o ouro. Objetivo agora é voltar a (0,0) pelo caminho conhecido."),
    ScriptedStep("MOVE_UP", "[Roteiro] Retorno pelo caminho visitado: (1,2)."),
    ScriptedStep("MOVE_LEFT", "[Roteiro] Retorno pelo caminho visitado: (1,1)."),
    ScriptedStep("MOVE_UP", "[Roteiro] Retorno pelo caminho visitado: (0,1)."),
    ScriptedStep("MOVE_LEFT", "[Roteiro] Chegada à posição inicial com o ouro."),
    ScriptedStep("CLIMB", "[Roteiro] Sai da caverna com o ouro: partida vencida."),
)


class DemoSimulation:
    """``SimulationSource`` da demonstração: ``MockWorld`` + ``DEMO_SCRIPT``."""

    label = "DEMO · dados simulados"
    is_mock = True

    def __init__(self, size: int = 4, script: Tuple[ScriptedStep, ...] = DEMO_SCRIPT) -> None:
        self.world = MockWorld(size)
        self.script = script
        self._cursor = 0
        self._knowledge: List[List[KnowledgeCell]] = []

    @property
    def finished(self) -> bool:
        return self._cursor >= len(self.script) or self.world.done

    def reset(self) -> Snapshot:
        self.world.reset()
        n = self.world.size
        self._knowledge = [[KnowledgeCell() for _ in range(n)] for _ in range(n)]
        self._cursor = 1
        first = self.script[0]
        self._annotate(first)
        return Snapshot.build(self.world.get_state(), self.world.get_percepts(), self._knowledge,
                              {"steps": 0, "score": 0}, None, first.reasoning)

    def step(self) -> Snapshot:
        if self.finished:
            raise RuntimeError("Roteiro de demonstração encerrado; reinicie a simulação.")
        scripted = self.script[self._cursor]
        self._cursor += 1
        percepts, _, info = self.world.step(scripted.action)
        self._annotate(scripted)
        return Snapshot.build(self.world.get_state(), percepts, self._knowledge, info,
                              scripted.action, scripted.reasoning)

    def _annotate(self, scripted: ScriptedStep) -> None:
        r, c = self.world.agent_pos
        self._knowledge[r][c] = KnowledgeCell(S.VISITED)
        for (nr, nc), (state, risk) in scripted.notes.items():
            if self._knowledge[nr][nc].state != S.VISITED:
                self._knowledge[nr][nc] = KnowledgeCell(state, risk)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Demonstração da interface do Mundo de Wumpus (dados simulados).")
    parser.add_argument("--size", type=int, default=4, help="dimensão N do tabuleiro (N >= 4)")
    parser.add_argument("--interval", type=float, default=0.8, help="segundos entre passos no modo automático")
    args = parser.parse_args(argv)
    if args.size < 4:
        parser.error("--size deve ser >= 4")

    from .renderer import WumpusApp  # importa pygame apenas quando a janela será aberta

    WumpusApp(DemoSimulation(size=args.size), step_interval=args.interval).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
