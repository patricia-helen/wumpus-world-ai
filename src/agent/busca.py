"""Busca informada (A*) restrita ao subgrafo seguro da Base de Conhecimento."""

from __future__ import annotations

import heapq
from typing import Dict, List, Optional, Set, Tuple
from .conhecimento import BaseConhecimento, Posicao

DESLOCAMENTO_PARA_ACAO: Dict[Tuple[int, int], str] = {
    (-1, 0): "SUBIR",
    (1, 0): "DESCER",
    (0, -1): "IR_A_ESQUERDA",
    (0, 1): "IR_A_DIREITA",
}


def distancia_manhattan(a: Posicao, b: Posicao) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def buscar_caminho_seguro_astar(
    kb: BaseConhecimento,
    inicio: Posicao,
    objetivos: Set[Posicao],
    permitir_objetivo_arriscado: bool = False,
) -> Optional[List[Posicao]]:
    """Encontra o menor caminho de `inicio` até qualquer célula em `objetivos` usando A*."""
    if not objetivos:
        return None
    if inicio in objetivos:
        return [inicio]

    fila_prioridade: List[Tuple[int, int, Posicao]] = []
    heuristica_inicial = min(distancia_manhattan(inicio, obj) for obj in objetivos)
    heapq.heappush(fila_prioridade, (heuristica_inicial, 0, inicio))

    veio_de: Dict[Posicao, Posicao] = {}
    custo_g: Dict[Posicao, int] = {inicio: 0}

    while fila_prioridade:
        _, g_atual, atual = heapq.heappop(fila_prioridade)

        if atual in objetivos:
            caminho = [atual]
            while atual in veio_de:
                atual = veio_de[atual]
                caminho.append(atual)
            caminho.reverse()
            return caminho

        if g_atual > custo_g.get(atual, float("inf")):
            continue

        for proximo in kb.vizinhos_perpendiculares(atual):
            eh_objetivo = proximo in objetivos
            if not kb.eh_transitavel(proximo) and not (
                permitir_objetivo_arriscado and eh_objetivo and not kb.eh_letal(proximo)
            ):
                continue

            novo_g = g_atual + 1
            if novo_g < custo_g.get(proximo, float("inf")):
                veio_de[proximo] = atual
                custo_g[proximo] = novo_g
                h = min(distancia_manhattan(proximo, obj) for obj in objetivos)
                heapq.heappush(fila_prioridade, (novo_g + h, novo_g, proximo))

    return None


def proximo_movimento_do_caminho(caminho: List[Posicao]) -> Optional[str]:
    """Converte os dois primeiros nós de um caminho na ação de movimento em português."""
    if not caminho or len(caminho) < 2:
        return None
    (l1, c1), (l2, c2) = caminho[0], caminho[1]
    return DESLOCAMENTO_PARA_ACAO.get((l2 - l1, c2 - c1))