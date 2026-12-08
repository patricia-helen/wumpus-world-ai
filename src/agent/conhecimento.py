"""Base de Conhecimento (KB) isolada do agente no Mundo de Wumpus."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

Posicao = Tuple[int, int]

DELTA_DISPARO: Dict[str, Posicao] = {
    "ATIRAR_PARA_CIMA": (-1, 0),
    "ATIRAR_PARA_BAIXO": (1, 0),
    "ATIRAR_PARA_ESQUERDA": (0, -1),
    "ATIRAR_PARA_DIREITA": (0, 1),
}


@dataclass
class FatoCelula:
    """Representação simbólica das crenças do agente sobre uma célula (linha, coluna)."""
    visitada: bool = False
    segura: Optional[bool] = None          # True = segura, False = perigo confirmado, None = desconhecida
    poco_confirmado: bool = False
    wumpus_confirmado: bool = False
    suspeitas_poco: int = 0
    suspeitas_wumpus: int = 0
    percepcoes: Dict[str, bool] = field(default_factory=dict)


class BaseConhecimento:
    """Memória passiva baseada em tabela hash (dict) para consulta em tempo O(1)."""

    def __init__(self, tamanho: int, posicao_inicial: Posicao = (0, 0)) -> None:
        self.tamanho = tamanho
        self.posicao_inicial = posicao_inicial
        self.celulas: Dict[Posicao, FatoCelula] = {
            (linha, coluna): FatoCelula()
            for linha in range(tamanho)
            for coluna in range(tamanho)
        }
        # Fato inicial: a casa de partida é sempre segura
        self.celulas[posicao_inicial].segura = True

        self.tem_ouro: bool = False
        self.tem_flecha: bool = True
        self.wumpus_abatidos: int = 0
        self.historico_acoes: List[Tuple[int, Posicao, str]] = []
        self.contagem_visitas: Dict[Posicao, int] = {}

    def vizinhos_perpendiculares(self, pos: Posicao) -> List[Posicao]:
        """Retorna os vizinhos perpendiculares (cima, baixo, esquerda, direita) dentro do tabuleiro NxN."""
        linha, coluna = pos
        candidatos = [
            (linha - 1, coluna),
            (linha + 1, coluna),
            (linha, coluna - 1),
            (linha, coluna + 1),
        ]
        return [
            (nl, nc)
            for nl, nc in candidatos
            if 0 <= nl < self.tamanho and 0 <= nc < self.tamanho
        ]

    def registrar_percepcao(self, pos: Posicao, percepcoes: Dict[str, bool], passo: int) -> None:
        """Fase TELL (percepção): grava os sensores observados na posição atual."""
        fato = self.celulas[pos]
        fato.visitada = True
        fato.segura = True
        fato.poco_confirmado = False
        fato.wumpus_confirmado = False
        fato.suspeitas_poco = 0
        fato.suspeitas_wumpus = 0
        fato.percepcoes = dict(percepcoes)

        self.contagem_visitas[pos] = self.contagem_visitas.get(pos, 0) + 1

        # Se ouviu o grito, um Wumpus morreu na linha do último disparo
        if percepcoes.get("grito"):
            self.wumpus_abatidos += 1
            self._registrar_wumpus_abatido(pos)

    def _registrar_wumpus_abatido(self, pos_atual: Posicao) -> None:
        """Remove a crença de Wumpus apenas da célula atingida pela flecha.

        A flecha para no primeiro Wumpus vivo, então toda célula da linha de tiro
        até o abatido está livre de Wumpus vivo. A primeira célula da linha que
        ainda não era sabidamente segura é, portanto, segura quanto a Wumpus;
        outros Wumpus (fora da linha ou depois dela) continuam no mapa mental.
        """
        disparo = next(
            ((pos, acao) for _, pos, acao in reversed(self.historico_acoes) if acao in DELTA_DISPARO),
            None,
        )
        if disparo is None:
            return
        (linha, coluna), acao = disparo
        dl, dc = DELTA_DISPARO[acao]
        while True:
            linha, coluna = linha + dl, coluna + dc
            fato = self.celulas.get((linha, coluna))
            if fato is None:
                return
            if fato.visitada or fato.segura is True:
                continue
            fato.wumpus_confirmado = False
            fato.suspeitas_wumpus = 0
            if not fato.poco_confirmado and fato.suspeitas_poco == 0:
                fato.segura = True
            # O fedor registrado ao redor era explicado pelo Wumpus abatido; se houver
            # outro Wumpus vizinho, o fedor volta a ser percebido na próxima visita.
            # A percepção da posição atual é posterior ao abate e fica preservada.
            for vizinho in self.vizinhos_perpendiculares((linha, coluna)):
                if vizinho != pos_atual:
                    self.celulas[vizinho].percepcoes.pop("fedor", None)
            return

    def registrar_acao(self, pos: Posicao, acao: str, passo: int) -> None:
        """Fase TELL (ação): registra a decisão executada pelo agente no turno atual."""
        self.historico_acoes.append((passo, pos, acao))
        if acao == "PEGAR_OURO":
            self.tem_ouro = True
        elif acao.startswith("ATIRAR_"):
            self.tem_flecha = False

    def eh_transitavel(self, pos: Posicao) -> bool:
        """Retorna True apenas se a célula foi provada segura ou já foi visitada."""
        fato = self.celulas[pos]
        return fato.visitada or (
            fato.segura is True and not fato.poco_confirmado and not fato.wumpus_confirmado
        )

    def eh_letal(self, pos: Posicao) -> bool:
        """Retorna True se há certeza lógica de poço ou Wumpus vivo."""
        fato = self.celulas[pos]
        return fato.poco_confirmado or fato.wumpus_confirmado

    def celulas_seguras_nao_visitadas(self) -> Set[Posicao]:
        """Retorna todas as células provadas seguras que ainda não foram exploradas."""
        return {
            pos
            for pos, fato in self.celulas.items()
            if fato.segura is True and not fato.visitada and not self.eh_letal(pos)
        }

    def indice_risco(self, pos: Posicao) -> float:
        """Calcula o índice normalizado [0.0, 1.0] de risco para desempate e exibição."""
        fato = self.celulas[pos]
        if fato.visitada or fato.segura is True:
            return 0.0
        if fato.poco_confirmado or fato.wumpus_confirmado:
            return 1.0
        total_evidencias = fato.suspeitas_poco + fato.suspeitas_wumpus
        if total_evidencias == 0:
            return 0.15  # Risco base para célula ainda sem evidências
        return min(0.95, 0.35 + 0.25 * total_evidencias)

    def para_matriz_interface(self) -> List[List[Dict[str, object]]]:
        """Converte a Base de Conhecimento para os códigos visuais esperados pela interface gráfica."""
        matriz: List[List[Dict[str, object]]] = []
        for linha in range(self.tamanho):
            linha_ui: List[Dict[str, object]] = []
            for coluna in range(self.tamanho):
                fato = self.celulas[(linha, coluna)]
                risco = self.indice_risco((linha, coluna))
                if fato.visitada:
                    estado = "VISITED"
                elif fato.wumpus_confirmado or (
                    fato.suspeitas_wumpus > 0 and fato.suspeitas_wumpus >= fato.suspeitas_poco
                ):
                    estado = "POSSIBLE_WUMPUS"
                elif fato.poco_confirmado or fato.suspeitas_poco > 0:
                    estado = "POSSIBLE_PIT"
                elif fato.segura is True:
                    estado = "SAFE"
                else:
                    estado = "UNKNOWN"
                linha_ui.append({"state": estado, "risk_score": risco})
            matriz.append(linha_ui)
        return matriz