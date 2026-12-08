"""Estratégia cautelosa de impasse (opcional) e detector de ciclos de movimentação.

No impasse lógico o agente original escolhe uma célula de fronteira pelo risco somado
a 0.001 * Q. Como Q varia de cerca de -960 a 2045, esse termo chega a 2.0 e domina o
risco (0 a 1): a tabela Q aprendeu a evitar o último passo para dentro de uma célula
arriscada, então o agente se aproxima da fronteira, recua rumo a outro alvo e repete o
trajeto até o limite de passos.

A estratégia cautelosa nunca entra em célula não provada segura. No impasse ela:
1. usa a flecha para sondar uma célula suspeita apenas de Wumpus (sem risco de poço);
2. se não houver sondagem possível, volta à casa inicial e escala (desistência real).
Ela usa somente a Base de Conhecimento do agente, nunca o mapa oculto.
"""

from __future__ import annotations

from typing import Any, FrozenSet, Mapping, Optional, Set, Tuple

from .agente_hibrido import DIRECAO_TIRO, AgenteHibridoWumpus
from .busca import buscar_caminho_seguro_astar, proximo_movimento_do_caminho
from .conhecimento import DELTA_DISPARO, BaseConhecimento, Posicao

ESTRATEGIAS_IMPASSE = ("original", "cautelosa")


class DetectorCiclos:
    """Conta retornos a uma posição sem que o conhecimento qualitativo tenha mudado.

    Enquanto o agente aprende algo novo (célula visitada, provada segura, perigo
    confirmado, ouro ou flecha), deslocamentos por caminho mínimo nunca repetem posição.
    Repetir posição com o mesmo conhecimento significa andar em círculo.
    """

    def __init__(self) -> None:
        self.reiniciar()

    def reiniciar(self) -> None:
        self.total = 0
        self._assinatura: Optional[Tuple[FrozenSet[Any], bool, bool]] = None
        self._posicoes: Set[Posicao] = set()

    def registrar(self, kb: BaseConhecimento, pos: Posicao) -> bool:
        assinatura = (
            frozenset(
                (p, f.visitada, f.segura, f.poco_confirmado, f.wumpus_confirmado)
                for p, f in kb.celulas.items()
            ),
            kb.tem_ouro,
            kb.tem_flecha,
        )
        if assinatura != self._assinatura:
            self._assinatura = assinatura
            self._posicoes = set()
        repetiu = pos in self._posicoes
        self._posicoes.add(pos)
        self.total += repetiu
        return repetiu


class AgenteCauteloso(AgenteHibridoWumpus):
    """Agente híbrido com a estratégia de impasse cautelosa; demais prioridades inalteradas."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("epsilon", 0.0)
        super().__init__(*args, **kwargs)
        self.detector_ciclos = DetectorCiclos()

    def reiniciar(self, tamanho: int, posicao_inicial: Posicao = (0, 0)) -> None:
        super().reiniciar(tamanho, posicao_inicial)
        self.detector_ciclos.reiniciar()

    def agir(self, observacao: Mapping[str, Any]) -> str:
        if self.kb is not None:
            self.detector_ciclos.registrar(self.kb, tuple(observacao["agent_pos"]))  # type: ignore[arg-type]
            self._registrar_disparo_sem_grito(observacao)
        return super().agir(observacao)

    def _registrar_disparo_sem_grito(self, observacao: Mapping[str, Any]) -> None:
        """Tiro sem grito: a flecha atravessou a linha inteira, logo nela não há Wumpus vivo."""
        assert self.kb is not None
        percepcoes = observacao.get("percepts", {})
        if self._ultima_acao not in DELTA_DISPARO or percepcoes.get("scream") or percepcoes.get("grito"):
            return
        (linha, coluna), (dl, dc) = tuple(observacao["agent_pos"]), DELTA_DISPARO[self._ultima_acao]
        while (linha + dl, coluna + dc) in self.kb.celulas:
            linha, coluna = linha + dl, coluna + dc
            fato = self.kb.celulas[(linha, coluna)]
            if fato.visitada:
                continue
            fato.wumpus_confirmado = False
            fato.suspeitas_wumpus = 0
            # Livre de poço apenas se algum vizinho visitado não sentiu brisa.
            sem_poco = any(
                self.kb.celulas[v].visitada and not self.kb.celulas[v].percepcoes.get("brisa")
                for v in self.kb.vizinhos_perpendiculares((linha, coluna))
            )
            if sem_poco and not fato.poco_confirmado:
                fato.segura = True

    def _resolver_impasse(self, pos: Posicao, chave_estado: str) -> Tuple[str, str]:
        assert self.kb is not None
        if self.kb.tem_flecha:
            sondagem = self._sondar_com_flecha(pos)
            if sondagem:
                return sondagem
        if pos == self.kb.posicao_inicial:
            return "ESCALAR", "Impasse sem célula provada segura: escalando sem o ouro (desistência)."
        caminho = buscar_caminho_seguro_astar(self.kb, pos, {self.kb.posicao_inicial})
        movimento = proximo_movimento_do_caminho(caminho or [])
        if movimento:
            return movimento, f"Impasse sem célula provada segura: retornando a {self.kb.posicao_inicial} para escalar."
        return "ESCALAR", "Impasse absoluto sem movimentos válidos."

    def _sondar_com_flecha(self, pos: Posicao) -> Optional[Tuple[str, str]]:
        """Leva o agente até a vizinha de uma célula suspeita só de Wumpus e atira nela."""
        assert self.kb is not None
        kb = self.kb
        suspeitas = [
            alvo for alvo, f in kb.celulas.items()
            if not f.visitada and f.segura is not True and not f.poco_confirmado
            and f.suspeitas_poco == 0 and f.suspeitas_wumpus > 0
        ]
        melhor = None
        for alvo in suspeitas:
            bases = {v for v in kb.vizinhos_perpendiculares(alvo) if kb.eh_transitavel(v)}
            caminho = buscar_caminho_seguro_astar(kb, pos, bases) if bases else None
            if caminho and (melhor is None or len(caminho) < len(melhor[1])):
                melhor = (alvo, caminho)
        if melhor is None:
            return None
        alvo, caminho = melhor
        if len(caminho) == 1:
            acao = DIRECAO_TIRO[(alvo[0] - pos[0], alvo[1] - pos[1])]
            return acao, f"Impasse: sondando {alvo} (suspeita só de Wumpus) com {acao}."
        movimento = proximo_movimento_do_caminho(caminho)
        return movimento, f"Impasse: indo a {caminho[-1]} para sondar {alvo} com a flecha."


def criar_agente(estrategia: str = "original") -> AgenteHibridoWumpus:
    if estrategia == "cautelosa":
        return AgenteCauteloso()
    if estrategia == "original":
        return AgenteHibridoWumpus(epsilon=0.0)
    raise ValueError(f"Estratégia desconhecida: {estrategia}. Use {ESTRATEGIAS_IMPASSE}.")
