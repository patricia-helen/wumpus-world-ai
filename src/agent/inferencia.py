"""Motor de Inferência Lógica (Modus Ponens + Eliminação) e Estado Abstrato."""

from __future__ import annotations

from typing import List, Tuple
from .conhecimento import BaseConhecimento, Posicao

EstadoAbstrato = Tuple[bool, bool, int, int, bool, bool]


class MotorInferencia:
    """Aplica regras proposicionais sobre a Base de Conhecimento para deduzir novos fatos."""

    def inferir(self, kb: BaseConhecimento, pos_atual: Posicao) -> List[str]:
        """Executa o ciclo de dedução lógica até atingir ponto fixo. Retorna explicações."""
        explicacoes: List[str] = []
        fato = kb.celulas[pos_atual]
        brisa = fato.percepcoes.get("brisa", False)
        fedor = fato.percepcoes.get("fedor", False)
        vizinhos = kb.vizinhos_perpendiculares(pos_atual)

        # Regra 1: Modus Ponens de Segurança (sem brisa e sem fedor => vizinhos perpendiculares seguros)
        if not brisa and not fedor:
            novas_seguras = []
            for v in vizinhos:
                fato_v = kb.celulas[v]
                if fato_v.segura is not True:
                    fato_v.segura = True
                    fato_v.poco_confirmado = False
                    fato_v.wumpus_confirmado = False
                    fato_v.suspeitas_poco = 0
                    fato_v.suspeitas_wumpus = 0
                    novas_seguras.append(v)
            if novas_seguras:
                explicacoes.append(
                    f"Sem brisa/fedor em {pos_atual}: vizinhos perpendiculares {novas_seguras} provados seguros."
                )

        # Regra 2: Propagação de Suspeita (Disjunção)
        if brisa:
            for v in vizinhos:
                fato_v = kb.celulas[v]
                if fato_v.segura is not True and not fato_v.visitada:
                    fato_v.suspeitas_poco += 1

        if fedor:
            for v in vizinhos:
                fato_v = kb.celulas[v]
                if fato_v.segura is not True and not fato_v.visitada:
                    fato_v.suspeitas_wumpus += 1

        # Regra 3: Dedução por Eliminação global (varre todas as casas já visitadas)
        houve_mudanca = True
        while houve_mudanca:
            houve_mudanca = False
            for pos, celula in kb.celulas.items():
                if not celula.visitada:
                    continue
                vizinhos_celula = kb.vizinhos_perpendiculares(pos)

                # Eliminação de Poço
                if celula.percepcoes.get("brisa"):
                    candidatos = [
                        v
                        for v in vizinhos_celula
                        if kb.celulas[v].segura is not True and not kb.celulas[v].wumpus_confirmado
                    ]
                    if len(candidatos) == 1:
                        alvo = candidatos[0]
                        fato_alvo = kb.celulas[alvo]
                        if not fato_alvo.poco_confirmado:
                            fato_alvo.poco_confirmado = True
                            fato_alvo.segura = False
                            houve_mudanca = True
                            explicacoes.append(
                                f"Eliminação por brisa em {pos}: poço confirmado em {alvo}."
                            )

                # Eliminação de Wumpus
                if celula.percepcoes.get("fedor"):
                    candidatos = [
                        v
                        for v in vizinhos_celula
                        if kb.celulas[v].segura is not True and not kb.celulas[v].poco_confirmado
                    ]
                    if len(candidatos) == 1:
                        alvo = candidatos[0]
                        fato_alvo = kb.celulas[alvo]
                        if not fato_alvo.wumpus_confirmado:
                            fato_alvo.wumpus_confirmado = True
                            fato_alvo.segura = False
                            houve_mudanca = True
                            explicacoes.append(
                                f"Eliminação por fedor em {pos}: Wumpus confirmado em {alvo}."
                            )

        return explicacoes

    def extrair_estado_abstrato(self, kb: BaseConhecimento, pos: Posicao) -> EstadoAbstrato:
        """Sintetiza o estado abstrato invariante às coordenadas para a Tabela Q."""
        fato = kb.celulas[pos]
        vizinhos = kb.vizinhos_perpendiculares(pos)
        seguros_nao_visitados = sum(
            1 for v in vizinhos if kb.celulas[v].segura is True and not kb.celulas[v].visitada
        )
        suspeitos_adjacentes = sum(
            1 for v in vizinhos if kb.celulas[v].segura is not True and not kb.eh_letal(v)
        )
        return (
            fato.percepcoes.get("brisa", False),
            fato.percepcoes.get("fedor", False),
            seguros_nao_visitados,
            suspeitos_adjacentes,
            kb.tem_flecha,
            kb.tem_ouro,
        )