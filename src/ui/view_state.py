"""Contrato de dados entre a interface e as fontes de simulação.

A interface não conhece ``World`` nem o agente diretamente: ela consome
``Snapshot``s produzidos por uma ``SimulationSource``. A demonstração
(``src/ui/demo.py``) e a integração futura com o ambiente e o agente reais
implementam o mesmo protocolo.

O ``Snapshot`` separa explicitamente:
- ``world``: estado real do ambiente (``World.get_state()``). Contém posições
  de poços, Wumpus e ouro, que só podem ser desenhadas no modo de depuração.
- ``knowledge``: mapa mental do agente (matriz NxN de ``KnowledgeCell``).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping, Optional, Protocol, Sequence, Tuple

Position = Tuple[int, int]  # (linha, coluna), mesmo padrão de src/environment

# Chaves de World.get_state() que revelam o mapa real. Só a camada de depuração
# da interface pode lê-las; nunca devem chegar ao mecanismo de decisão.
HIDDEN_WORLD_KEYS = frozenset({"pits", "wumpus", "gold_pos"})

# Lista de permissão (e não de bloqueio): uma chave nova em get_state() fica
# invisível para a IA até ser liberada aqui de forma explícita.
AGENT_VISIBLE_KEYS = ("size", "agent_pos", "agent_alive", "has_gold", "arrows", "done", "won")


class KnowledgeState:
    UNKNOWN = "UNKNOWN"
    VISITED = "VISITED"
    SAFE = "SAFE"
    POSSIBLE_PIT = "POSSIBLE_PIT"
    POSSIBLE_WUMPUS = "POSSIBLE_WUMPUS"

    ALL = (UNKNOWN, VISITED, SAFE, POSSIBLE_PIT, POSSIBLE_WUMPUS)


PERCEPT_KEYS = ("breeze", "stench", "glitter", "bump", "scream")


@dataclass(frozen=True)
class KnowledgeCell:
    state: str = KnowledgeState.UNKNOWN
    risk_score: Optional[float] = None


KnowledgeGrid = Tuple[Tuple[KnowledgeCell, ...], ...]


def _state_name(value: Any) -> str:
    if isinstance(value, Enum):
        return value.name
    return str(value).upper()


def normalize_cell(raw: Any) -> KnowledgeCell:
    """Converte uma célula da base de conhecimento para ``KnowledgeCell``.

    O formato final da base de conhecimento ainda não foi fixado pelo grupo,
    por isso são aceitos: ``str``, ``Enum``, ``dict`` com ``state`` e
    ``risk_score`` (ou ``risk``) e objetos com esses atributos.
    """
    if raw is None:
        return KnowledgeCell()
    if isinstance(raw, KnowledgeCell):
        return raw

    if isinstance(raw, Mapping):
        state = raw.get("state", KnowledgeState.UNKNOWN)
        risk = raw.get("risk_score", raw.get("risk"))
    elif isinstance(raw, (str, Enum)):
        state, risk = raw, None
    else:
        state = getattr(raw, "state", KnowledgeState.UNKNOWN)
        risk = getattr(raw, "risk_score", getattr(raw, "risk", None))

    name = _state_name(state)
    if name not in KnowledgeState.ALL:
        raise ValueError(f"Estado de conhecimento desconhecido: {state!r}")
    if risk is not None:
        risk = min(1.0, max(0.0, float(risk)))
    return KnowledgeCell(name, risk)


def normalize_knowledge(matrix: Optional[Sequence[Sequence[Any]]], size: int) -> KnowledgeGrid:
    """Valida e normaliza a matriz NxN do mapa mental. ``None`` = tudo desconhecido."""
    if matrix is None:
        return tuple(tuple(KnowledgeCell() for _ in range(size)) for _ in range(size))
    if len(matrix) != size or any(len(row) != size for row in matrix):
        raise ValueError(f"Mapa de conhecimento deve ser {size}x{size}.")
    return tuple(tuple(normalize_cell(cell) for cell in row) for row in matrix)


def normalize_percepts(percepts: Optional[Mapping[str, Any]]) -> dict:
    """Garante as cinco chaves booleanas. ``World`` devolve ``{}`` após o fim da partida."""
    percepts = percepts or {}
    return {key: bool(percepts.get(key, False)) for key in PERCEPT_KEYS}


def agent_observation(world_state: Mapping[str, Any], percepts: Optional[Mapping[str, Any]]) -> Mapping[str, Any]:
    """Visão que a futura integração deve entregar à IA: percepções + dados do próprio agente.

    Remove poços, Wumpus e ouro. Use esta função em vez de repassar
    ``World.get_state()`` diretamente ao agente.
    """
    visible = {key: world_state[key] for key in AGENT_VISIBLE_KEYS if key in world_state}
    visible["percepts"] = MappingProxyType(normalize_percepts(percepts))
    return MappingProxyType(visible)


@dataclass(frozen=True)
class Snapshot:
    """Fotografia imutável de um instante da simulação, pronta para renderizar."""

    world: Mapping[str, Any]
    percepts: Mapping[str, bool]
    knowledge: KnowledgeGrid
    step: int = 0
    score: int = 0
    last_action: Optional[str] = None
    reasoning: str = ""
    status: str = "running"  # running | won | dead | timeout (limite de passos) | gave_up (desistência)
    cause: Optional[str] = None

    @property
    def size(self) -> int:
        return int(self.world["size"])

    @property
    def agent_pos(self) -> Position:
        return tuple(self.world["agent_pos"])  # type: ignore[return-value]

    @property
    def done(self) -> bool:
        return bool(self.world.get("done", False))

    @classmethod
    def build(
        cls,
        world_state: Mapping[str, Any],
        percepts: Optional[Mapping[str, Any]],
        knowledge: Optional[Sequence[Sequence[Any]]],
        info: Optional[Mapping[str, Any]] = None,
        last_action: Optional[str] = None,
        reasoning: str = "",
    ) -> "Snapshot":
        """Monta um snapshot a partir dos formatos de ``World.get_state()`` e ``World.step()``."""
        info = info or {}
        size = int(world_state["size"])
        if world_state.get("won"):
            status = "won"
        elif not world_state.get("agent_alive", True):
            status = "dead"
        else:
            status = "running"
        return cls(
            world=MappingProxyType(dict(world_state)),
            percepts=MappingProxyType(normalize_percepts(percepts)),
            knowledge=normalize_knowledge(knowledge, size),
            step=int(info.get("steps", 0)),
            score=int(info.get("score", 0)),
            last_action=last_action,
            reasoning=reasoning,
            status=status,
            cause=info.get("cause"),
        )


class SimulationSource(Protocol):
    """Fonte de dados que a interface controla (demo ou integração real).

    A fonte recebe o ``World`` completo para montar o ``Snapshot`` da interface,
    mas deve passar ao agente somente ``agent_observation(...)``.
    """

    label: str      # texto exibido no cabeçalho, ex.: "Demonstração · dados simulados"
    is_mock: bool   # True quando as decisões não vêm do agente real

    @property
    def finished(self) -> bool: ...

    def reset(self) -> Snapshot: ...

    def step(self) -> Snapshot: ...
