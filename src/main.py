"""Ponto de entrada integrado: Ambiente (José) + Agente Híbrido (Patrícia) + UI (Helen)."""

from __future__ import annotations

import argparse
import random
import sys
from dataclasses import replace
from pathlib import Path
from typing import List, Optional

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.agent.estrategia_cautelosa import ESTRATEGIAS_IMPASSE, criar_agente  # noqa: E402
from src.environment.world import World  # noqa: E402
from src.ui.match_config import MAX_INTERVAL, MIN_INTERVAL, MatchConfig, clamp_interval  # noqa: E402
from src.ui.renderer import WumpusApp  # noqa: E402
from src.ui.view_state import Snapshot, agent_observation  # noqa: E402

LIMITE_PASSOS_PADRAO = 250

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

    label = "AGENTE HÍBRIDO · Estratégia original"
    is_mock = False
    ROTULOS = {
        "original": "AGENTE HÍBRIDO · Estratégia original",
        "cautelosa": "AGENTE HÍBRIDO · Estratégia cautelosa",
    }

    def __init__(self, tamanho: int = 4, num_wumpus: int = 1, seed: Optional[int] = None,
                 max_passos: int = LIMITE_PASSOS_PADRAO, estrategia: str = "original") -> None:
        self.tamanho = tamanho
        self.num_wumpus = num_wumpus
        self.max_passos = max_passos
        # Sem semente informada, sorteia uma concreta: a partida exibida pode ser reproduzida.
        self.seed_sorteada = seed is None
        self.current_seed: int = random.randrange(1, 1_000_000) if seed is None else seed
        self.mundo = World(size=tamanho, num_wumpus=num_wumpus, seed=self.current_seed)
        self.agente = criar_agente(estrategia)
        self.estrategia = estrategia
        self.label = self.ROTULOS[estrategia]
        self._percepcoes: dict = {}
        # Desfechos que o World não encerra sozinho: "gave_up" (ESCALAR sem ouro) e "timeout".
        self._desfecho: Optional[str] = None

    @property
    def finished(self) -> bool:
        return self.mundo.done or self._desfecho is not None

    def reset(self) -> Snapshot:
        # Reiniciar repete a mesma partida (mesma semente); um mapa novo é escolhido no painel.
        self.mundo = World(size=self.tamanho, num_wumpus=self.num_wumpus, seed=self.current_seed)
        self.agente.reiniciar(tamanho=self.tamanho, posicao_inicial=self.mundo.agent.pos)
        self._desfecho = None
        self._percepcoes = self.mundo.get_percepts()
        return Snapshot.build(
            self.mundo.get_state(),
            self._percepcoes,
            self.agente.matriz_conhecimento,
            {"steps": 0, "score": 0},
            None,
            self.agente.ultima_justificativa,
        )

    def step(self) -> Snapshot:
        if self.finished:
            raise RuntimeError("Partida encerrada; reinicie a simulação.")
        # As percepções vêm do step() anterior: chamar get_percepts() de novo
        # consumiria os eventos de impacto (bump) e grito (scream) antes da decisão.
        obs = agent_observation(self.mundo.get_state(), self._percepcoes)
        acao_pt = self.agente.agir(obs)
        desistiu = acao_pt == "ESCALAR" and not self.mundo.agent.has_gold
        self._percepcoes, _, info = self.mundo.step(TRADUZIR_ACAO_PARA_AMBIENTE[acao_pt])
        snapshot = Snapshot.build(
            self.mundo.get_state(),
            self._percepcoes,
            self.agente.matriz_conhecimento,
            info,
            acao_pt,
            self.agente.ultima_justificativa,
        )
        if not self.mundo.done:
            if desistiu:
                self._desfecho = "gave_up"
            elif self.mundo.agent.steps >= self.max_passos:
                self._desfecho = "timeout"
        return replace(snapshot, status=self._desfecho) if self._desfecho else snapshot


def criar_fonte(config: MatchConfig, max_passos: int = LIMITE_PASSOS_PADRAO) -> SimulacaoReal:
    """Nova partida configurada pela interface: ambiente, agente e base de conhecimento novos."""
    return SimulacaoReal(tamanho=config.size, num_wumpus=config.wumpus, seed=config.seed,
                         max_passos=max_passos, estrategia=config.strategy)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Mundo de Wumpus — Agente Inteligente Híbrido")
    parser.add_argument("--size", type=int, default=4, help="Dimensão N do tabuleiro (N >= 4)")
    parser.add_argument("--wumpus", type=int, default=1, help="Quantidade de Wumpus no mapa")
    parser.add_argument("--seed", type=int, default=None,
                        help="Semente do mapa (omitida: sorteada e exibida na interface)")
    parser.add_argument("--interval", type=float, default=0.6,
                        help="Velocidade: segundos entre passos no modo automático (0.2 a 2.0)")
    parser.add_argument("--max-steps", type=int, default=LIMITE_PASSOS_PADRAO,
                        help="Limite de passos por partida (encerra oscilações sem desfecho)")
    parser.add_argument("--estrategia", choices=ESTRATEGIAS_IMPASSE, default="original",
                        help="Conduta no impasse lógico: original (fronteira de menor risco + Q) "
                             "ou cautelosa (sonda com a flecha ou evacua; experimental)")
    parser.add_argument("--demo", action="store_true", help="Executa o roteiro simulado da interface")
    args = parser.parse_args(argv)

    if args.size < 4:
        parser.error("--size deve ser >= 4")
    intervalo = clamp_interval(args.interval)
    if intervalo != args.interval:
        print(f"Aviso: --interval {args.interval} ajustado para {intervalo} (faixa {MIN_INTERVAL} a {MAX_INTERVAL} s).",
              file=sys.stderr)
    args.interval = intervalo

    if args.demo:
        from src.ui.demo import DemoSimulation
        WumpusApp(DemoSimulation(size=args.size), step_interval=args.interval).run()
        return 0

    config = MatchConfig(size=args.size, wumpus=args.wumpus, strategy=args.estrategia,
                         interval=args.interval, seed=args.seed)
    fonte = SimulacaoReal(tamanho=args.size, num_wumpus=args.wumpus, seed=args.seed,
                          max_passos=args.max_steps, estrategia=args.estrategia)
    WumpusApp(fonte, step_interval=args.interval, config=config,
              source_factory=lambda cfg: criar_fonte(cfg, args.max_steps)).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())