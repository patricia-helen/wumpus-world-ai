"""Ponto de entrada integrado: Ambiente (José) + Agente Híbrido (Patrícia) + UI (Helen)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.agent.agente_hibrido import AgenteHibridoWumpus  # noqa: E402
from src.environment.world import World  # noqa: E402
from src.ui.renderer import WumpusApp  # noqa: E402
from src.ui.view_state import Snapshot, agent_observation  # noqa: E402

TRADUZIR_ACAO_PARA_AMBIENTE = {
    "SUBIR": "MOVE_UP",
    "DESCER": "MOVE_DOWN",
    "IR_A_ESQUERDA": "MOVE_LEFT",
    "IR_A_DIREITA": "MOVE_RIGHT",
    "PEGAR_OURO": "GRAB",
    "ESCALAR": "CLIMB",
    "ATIRAR_PARA_CIMA": "SHOOT_UP",
    "ATIRAR_PARA_BAIXO": "SHOOT_DOWN",
    "ATIRAR_PARA_ESQUERDA": "SHOOT_LEFT",
    "ATIRAR_PARA_DIREITA": "SHOOT_RIGHT",
}


class SimulacaoReal:
    """Conecta o World real e o AgenteHibridoWumpus ao protocolo SimulationSource da UI."""

    label = "AGENTE HÍBRIDO · Lógica + Q-Learning"
    is_mock = False

    def __init__(self, tamanho: int = 4, num_wumpus: int = 1, seed: Optional[int] = None) -> None:
        self.tamanho = tamanho
        self.num_wumpus = num_wumpus
        self._seed_base = seed
        self._execucoes = 0
        self.mundo = World(size=tamanho, num_wumpus=num_wumpus, seed=seed)
        self.agente = AgenteHibridoWumpus(epsilon=0.0)

    @property
    def finished(self) -> bool:
        return self.mundo.done

    def reset(self) -> Snapshot:
        seed_atual = None if self._seed_base is None else self._seed_base + self._execucoes
        self._execucoes += 1
        self.mundo = World(size=self.tamanho, num_wumpus=self.num_wumpus, seed=seed_atual)
        self.agente.reiniciar(tamanho=self.tamanho, posicao_inicial=self.mundo.agent.pos)
        percepcoes = self.mundo.get_percepts()
        return Snapshot.build(
            self.mundo.get_state(),
            percepcoes,
            self.agente.matriz_conhecimento,
            {"steps": 0, "score": 0},
            None,
            self.agente.ultima_justificativa,
        )

    def step(self) -> Snapshot:
        if self.finished:
            raise RuntimeError("Partida encerrada; reinicie a simulação.")
        percepcoes = self.mundo.get_percepts()
        # Blindagem: entrega ao agente apenas sensores e seu próprio estado
        obs = agent_observation(self.mundo.get_state(), percepcoes)
        acao_pt = self.agente.agir(obs)
        acao_ambiente = TRADUZIR_ACAO_PARA_AMBIENTE[acao_pt]
        proximas_percepcoes, _, info = self.mundo.step(acao_ambiente)
        return Snapshot.build(
            self.mundo.get_state(),
            proximas_percepcoes,
            self.agente.matriz_conhecimento,
            info,
            acao_pt,
            self.agente.ultima_justificativa,
        )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Mundo de Wumpus — Agente Inteligente Híbrido")
    parser.add_argument("--size", type=int, default=4, help="Dimensão N do tabuleiro (N >= 4)")
    parser.add_argument("--wumpus", type=int, default=1, help="Quantidade de Wumpus no mapa")
    parser.add_argument("--seed", type=int, default=None, help="Semente aleatória opcional")
    parser.add_argument("--interval", type=float, default=0.6, help="Segundos entre passos no modo automático")
    parser.add_argument("--demo", action="store_true", help="Executa o roteiro simulado da interface")
    args = parser.parse_args(argv)

    if args.size < 4:
        parser.error("--size deve ser >= 4")

    if args.demo:
        from src.ui.demo import DemoSimulation
        fonte = DemoSimulation(size=args.size)
    else:
        fonte = SimulacaoReal(tamanho=args.size, num_wumpus=args.wumpus, seed=args.seed)

    WumpusApp(fonte, step_interval=args.interval).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())