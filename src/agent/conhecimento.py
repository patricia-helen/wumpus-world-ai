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
        """Atualiza as crenças após o grito sem afirmar mais do que ele prova.

        A flecha para no primeiro Wumpus vivo da linha de tiro. Candidatas são as
        células da linha que ainda podem conter Wumpus (não visitadas, não provadas
        seguras e sem poço confirmado: poço e Wumpus não dividem célula). Então:
        - a primeira candidata não tem mais Wumpus vivo (morreu nela ou a flecha a atravessou);
        - a célula do abatido só é conhecida se a primeira candidata já era Wumpus
          confirmado ou se for a única candidata; caso contrário, um Wumpus confirmado
          adiante pode ser o abatido e volta a ser apenas suspeito;
        - fedores registrados antes do tiro ao lado de uma possível célula do abatido
          ficam inconclusivos (podiam vir dele) e deixam de alimentar a eliminação;
        - liberar uma célula de Wumpus só a torna segura se também houver prova de que
          não há poço nela.
        """
        disparo = next(
            ((pos, acao) for _, pos, acao in reversed(self.historico_acoes) if acao in DELTA_DISPARO),
            None,
        )
        if disparo is None:
            return
        (linha, coluna), acao = disparo
        dl, dc = DELTA_DISPARO[acao]
        candidatas: List[Posicao] = []
        while (linha + dl, coluna + dc) in self.celulas:
            linha, coluna = linha + dl, coluna + dc
            fato = self.celulas[(linha, coluna)]
            if not fato.visitada and fato.segura is not True and not fato.poco_confirmado:
                candidatas.append((linha, coluna))
        if not candidatas:
            return

        # Possíveis posições do abatido: até o primeiro Wumpus confirmado (inclusive),
        # pois a flecha não passaria por um Wumpus vivo.
        confirmados = [i for i, pos in enumerate(candidatas) if self.celulas[pos].wumpus_confirmado]
        possiveis = candidatas[: confirmados[0] + 1] if confirmados else candidatas
        abatido = possiveis[0] if len(possiveis) == 1 else None

        self._descartar_wumpus(candidatas[0])
        rebaixados: List[Posicao] = []
        if abatido is not None:
            self._descartar_wumpus(abatido)
        else:
            for pos in possiveis[1:]:
                if self.celulas[pos].wumpus_confirmado:  # pode ter sido o abatido: volta a ser suspeito
                    self.celulas[pos].wumpus_confirmado = False
                    rebaixados.append(pos)

        inconclusivos = set()
        for pos in possiveis:
            for vizinho in self.vizinhos_perpendiculares(pos):
                fato = self.celulas[vizinho]
                # A percepção da posição atual é posterior ao abate e continua válida.
                if vizinho != pos_atual and fato.visitada and fato.percepcoes.pop("fedor", False):
                    fato.percepcoes["fedor_inconclusivo"] = True
                    inconclusivos.add(vizinho)
        self._recontar_suspeitas_wumpus(inconclusivos)
        # Rebaixados continuam suspeitos mesmo sem fedor válido: o Wumpus pode estar vivo.
        for pos in rebaixados:
            self.celulas[pos].suspeitas_wumpus = max(1, self.celulas[pos].suspeitas_wumpus)

    def _sem_poco_provado(self, pos: Posicao) -> bool:
        return any(
            self.celulas[v].visitada and not self.celulas[v].percepcoes.get("brisa")
            for v in self.vizinhos_perpendiculares(pos)
        )

    def _descartar_wumpus(self, pos: Posicao) -> None:
        """Registra que não há Wumpus vivo em ``pos``; segura apenas se o poço também estiver descartado."""
        fato = self.celulas[pos]
        fato.wumpus_confirmado = False
        fato.suspeitas_wumpus = 0
        if not fato.poco_confirmado and fato.suspeitas_poco == 0 and self._sem_poco_provado(pos):
            fato.segura = True

    def _recontar_suspeitas_wumpus(self, origens: Set[Posicao]) -> None:
        """Recalcula a suspeita de Wumpus ao redor de fedores que ficaram inconclusivos."""
        for origem in origens:
            for pos in self.vizinhos_perpendiculares(origem):
                fato = self.celulas[pos]
                if fato.visitada or fato.segura is True or fato.wumpus_confirmado:
                    continue
                fato.suspeitas_wumpus = sum(
                    1 for v in self.vizinhos_perpendiculares(pos)
                    if self.celulas[v].visitada and self.celulas[v].percepcoes.get("fedor")
                )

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