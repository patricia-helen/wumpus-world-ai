"""Agente Híbrido (Lógico + Q-Learning) 100% em português."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .busca import buscar_caminho_seguro_astar, proximo_movimento_do_caminho
from .conhecimento import BaseConhecimento, Posicao
from .inferencia import EstadoAbstrato, MotorInferencia

ACOES_MOVIMENTO = ("SUBIR", "DESCER", "IR_A_ESQUERDA", "IR_A_DIREITA")

DELTA_ACAO: Dict[str, Tuple[int, int]] = {
    "SUBIR": (-1, 0),
    "DESCER": (1, 0),
    "IR_A_ESQUERDA": (0, -1),
    "IR_A_DIREITA": (0, 1),
}

DIRECAO_TIRO: Dict[Tuple[int, int], str] = {
    (-1, 0): "ATIRAR_PARA_CIMA",
    (1, 0): "ATIRAR_PARA_BAIXO",
    (0, -1): "ATIRAR_PARA_ESQUERDA",
    (0, 1): "ATIRAR_PARA_DIREITA",
}

MAPA_SENSORES_PARA_PT: Dict[str, str] = {
    "breeze": "brisa",
    "stench": "fedor",
    "glitter": "brilho",
    "bump": "impacto",
    "scream": "grito",
    "brisa": "brisa",
    "fedor": "fedor",
    "brilho": "brilho",
    "impacto": "impacto",
    "grito": "grito",
}


class AgenteHibridoWumpus:
    """Agente baseado em conhecimento com escudo lógico, busca A* e desempate via Q-Learning."""

    def __init__(
        self,
        caminho_tabela_q: Optional[str | Path] = None,
        epsilon: float = 0.0,
        alpha: float = 0.15,
        gamma: float = 0.95,
    ) -> None:
        self.kb: Optional[BaseConhecimento] = None
        self.motor = MotorInferencia()
        self.contador_passos: int = 0
        self.ultima_justificativa: str = "Aguardando primeira percepção."

        # Hiperparâmetros do Q-Learning
        self.epsilon = epsilon
        self.alpha = alpha
        self.gamma = gamma
        self.tabela_q: Dict[str, Dict[str, float]] = {}
        self.caminho_tabela_q = (
            Path(caminho_tabela_q) if caminho_tabela_q else Path(__file__).parent / "tabela_q.json"
        )

        self._ultimo_estado_abstrato: Optional[str] = None
        self._ultima_acao: Optional[str] = None
        self.carregar_tabela_q()

    # ------------------------------------------------------------------
    # Persistência da Tabela Q
    # ------------------------------------------------------------------
    def carregar_tabela_q(self) -> None:
        if self.caminho_tabela_q.exists():
            try:
                self.tabela_q = json.loads(self.caminho_tabela_q.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self.tabela_q = {}

    def salvar_tabela_q(self) -> None:
        self.caminho_tabela_q.write_text(json.dumps(self.tabela_q, indent=2), encoding="utf-8")

    def _chave_estado(self, estado: EstadoAbstrato) -> str:
        return "|".join(str(x) for x in estado)

    def _valor_q(self, chave_estado: str, acao: str) -> float:
        return self.tabela_q.get(chave_estado, {}).get(acao, 0.0)

    def _normalizar_percepcoes(self, percepcoes_brutas: Mapping[str, Any]) -> Dict[str, bool]:
        resultado = {"brisa": False, "fedor": False, "brilho": False, "impacto": False, "grito": False}
        for chave, valor in percepcoes_brutas.items():
            chave_pt = MAPA_SENSORES_PARA_PT.get(chave)
            if chave_pt:
                resultado[chave_pt] = bool(valor)
        return resultado

    def atualizar_valor_q(
        self, recompensa: float, proxima_obs: Optional[Mapping[str, Any]], encerrado: bool
    ) -> None:
        """Atualiza Q(s, a) pela equação de Bellman após receber a recompensa do turno."""
        if self._ultimo_estado_abstrato is None or self._ultima_acao is None:
            return

        q_antigo = self._valor_q(self._ultimo_estado_abstrato, self._ultima_acao)
        if encerrado or proxima_obs is None or self.kb is None:
            max_q_proximo = 0.0
        else:
            pos: Posicao = tuple(proxima_obs["agent_pos"])  # type: ignore[assignment]
            chave_proximo = self._chave_estado(self.motor.extrair_estado_abstrato(self.kb, pos))
            dict_proximo = self.tabela_q.get(chave_proximo, {})
            max_q_proximo = max(dict_proximo.values()) if dict_proximo else 0.0

        novo_q = q_antigo + self.alpha * (recompensa + self.gamma * max_q_proximo - q_antigo)
        self.tabela_q.setdefault(self._ultimo_estado_abstrato, {})[self._ultima_acao] = round(novo_q, 4)

    # ------------------------------------------------------------------
    # Ciclo TELL -> INFER -> ASK
    # ------------------------------------------------------------------
    def reiniciar(self, tamanho: int, posicao_inicial: Posicao = (0, 0)) -> None:
        self.kb = BaseConhecimento(tamanho=tamanho, posicao_inicial=posicao_inicial)
        self.contador_passos = 0
        self.ultima_justificativa = f"Início em {posicao_inicial}. Casa inicial marcada como segura."
        self._ultimo_estado_abstrato = None
        self._ultima_acao = None

    def agir(self, observacao: Mapping[str, Any]) -> str:
        """Recebe a observação filtrada (sem mapa oculto) e retorna uma ação em português."""
        percepcoes = self._normalizar_percepcoes(observacao.get("percepts", {}))
        tamanho = int(observacao["size"])
        pos: Posicao = tuple(observacao["agent_pos"])  # type: ignore[assignment]
        tem_ouro = bool(observacao.get("has_gold", False))
        flechas = int(observacao.get("arrows", 0))

        if self.kb is None or self.kb.tamanho != tamanho:
            self.reiniciar(tamanho=tamanho, posicao_inicial=pos)

        assert self.kb is not None
        self.kb.tem_ouro = tem_ouro
        self.kb.tem_flecha = flechas > 0

        # 1. TELL (Percepção)
        self.kb.registrar_percepcao(pos, percepcoes, self.contador_passos)

        # 2. INFER (Dedução Lógica)
        deducoes = self.motor.inferir(self.kb, pos)
        estado_abstrato = self.motor.extrair_estado_abstrato(self.kb, pos)
        chave_estado = self._chave_estado(estado_abstrato)

        # 3. ASK (Seleção de Ação com Hierarquia Lógica + Q-Learning)
        acao, motivo_decisao = self._perguntar_acao(pos, percepcoes, chave_estado)

        # 4. TELL (Ação)
        self.kb.registrar_acao(pos, acao, self.contador_passos)
        self.contador_passos += 1
        self._ultimo_estado_abstrato = chave_estado
        self._ultima_acao = acao

        prefixo = f"{deducoes[0]} " if deducoes else ""
        self.ultima_justificativa = f"{prefixo}{motivo_decisao}".strip()
        return acao

    def _perguntar_acao(
        self, pos: Posicao, percepcoes: Dict[str, bool], chave_estado: str
    ) -> Tuple[str, str]:
        assert self.kb is not None

        # Prioridade 1: Objetivo imediato (Brilho -> Pegar Ouro)
        if percepcoes.get("brilho") and not self.kb.tem_ouro:
            return "PEGAR_OURO", f"Brilho detectado em {pos}! Executando PEGAR_OURO."

        # Prioridade 2: Vitória imediata (Com ouro na saída -> Escalar)
        if self.kb.tem_ouro and pos == self.kb.posicao_inicial:
            return "ESCALAR", f"Retornou a {pos} com o ouro. Executando ESCALAR para vencer!"

        # Prioridade 3: Fuga segura com A* até a saída (0,0)
        if self.kb.tem_ouro:
            caminho_volta = buscar_caminho_seguro_astar(self.kb, pos, {self.kb.posicao_inicial})
            movimento = proximo_movimento_do_caminho(caminho_volta or [])
            if movimento:
                return (
                    movimento,
                    f"Ouro coletado. Retornando para {self.kb.posicao_inicial} via A* ({movimento}).",
                )

        # Prioridade 4: Combate estratégico (Wumpus confirmado e alinhado)
        if self.kb.tem_flecha:
            acao_tiro = self._verificar_wumpus_alinhado(pos)
            if acao_tiro:
                return acao_tiro, f"Wumpus deduzido na linha de tiro! Executando {acao_tiro}."

        # Prioridade 5: Exploração segura via A* até a célula segura inexplorada mais próxima
        seguras_inexploradas = self.kb.celulas_seguras_nao_visitadas()
        if seguras_inexploradas:
            caminho_exploracao = buscar_caminho_seguro_astar(self.kb, pos, seguras_inexploradas)
            movimento = proximo_movimento_do_caminho(caminho_exploracao or [])
            if movimento:
                alvo = caminho_exploracao[-1]
                return movimento, f"Explorando célula segura inexplorada {alvo} via A* ({movimento})."

        # Prioridade 6: Impasse Lógico -> Caminhar até a fronteira de menor risco ou evacuar
        return self._resolver_impasse(pos, chave_estado)

    def _verificar_wumpus_alinhado(self, pos: Posicao) -> Optional[str]:
        assert self.kb is not None
        linha, coluna = pos
        for (wl, wc), fato in self.kb.celulas.items():
            if not fato.wumpus_confirmado:
                continue
            if wl == linha and wc != coluna:
                return DIRECAO_TIRO[(0, 1 if wc > coluna else -1)]
            if wc == coluna and wl != linha:
                return DIRECAO_TIRO[(1 if wl > linha else -1, 0)]
        return None

    def _resolver_impasse(self, pos: Posicao, chave_estado: str) -> Tuple[str, str]:
        assert self.kb is not None

        # 1. Coleta todas as células não visitadas na fronteira sem morte 100% confirmada
        fronteira_arriscada = {
            cel_pos
            for cel_pos, fato in self.kb.celulas.items()
            if not fato.visitada and not self.kb.eh_letal(cel_pos)
        }

        # Filtra apenas as células da fronteira alcançáveis através da área já explorada
        candidatos_alcancaveis: List[Tuple[Posicao, List[Posicao], float]] = []
        for alvo in fronteira_arriscada:
            caminho = buscar_caminho_seguro_astar(
                self.kb, pos, {alvo}, permitir_objetivo_arriscado=True
            )
            if caminho and len(caminho) >= 2:
                risco = self.kb.indice_risco(alvo)
                custo_total = risco + 0.02 * (len(caminho) - 1)
                candidatos_alcancaveis.append((alvo, caminho, custo_total))

        # 2. Se existe uma célula na fronteira para arriscar (menor risco + Q-Learning)
        if candidatos_alcancaveis:
            if self.epsilon > 0 and random.random() < self.epsilon:
                alvo_escolhido, caminho_escolhido, _ = random.choice(candidatos_alcancaveis)
            else:
                alvo_escolhido, caminho_escolhido, _ = min(
                    candidatos_alcancaveis,
                    key=lambda item: item[2]
                    - 0.001 * self._valor_q(chave_estado, proximo_movimento_do_caminho(item[1]) or ""),
                )

            # Se o próximo passo já é a célula arriscada e há suspeita de Wumpus, atira antes de entrar
            proximo_passo = caminho_escolhido[1]
            if (
                proximo_passo == alvo_escolhido
                and self.kb.tem_flecha
                and self.kb.celulas[alvo_escolhido].suspeitas_wumpus > 0
            ):
                dl, dc = alvo_escolhido[0] - pos[0], alvo_escolhido[1] - pos[1]
                acao_tiro = DIRECAO_TIRO[(dl, dc)]
                return (
                    acao_tiro,
                    f"Impasse na fronteira: disparando {acao_tiro} em {alvo_escolhido} antes de avançar.",
                )

            movimento = proximo_movimento_do_caminho(caminho_escolhido)
            if movimento:
                risco_pct = int(self.kb.indice_risco(alvo_escolhido) * 100)
                return (
                    movimento,
                    f"Impasse lógico: avançando rumo à fronteira {alvo_escolhido} (risco: {risco_pct}% + Q-Learning).",
                )

        # 3. Se todas as saídas estão bloqueadas por perigos confirmados e há flecha:
        if self.kb.tem_flecha:
            for vizinho in self.kb.vizinhos_perpendiculares(pos):
                if self.kb.celulas[vizinho].wumpus_confirmado:
                    dl, dc = vizinho[0] - pos[0], vizinho[1] - pos[1]
                    acao_tiro = DIRECAO_TIRO[(dl, dc)]
                    return acao_tiro, f"Passagem bloqueada por Wumpus confirmado em {vizinho}: atirando!"

        # 4. Último recurso em mapa completamente cercado sem saída segura possível:
        if pos == self.kb.posicao_inicial:
            return "ESCALAR", "Mapa sem saída segura possível. Escalando em (0, 0) para preservar pontuação."

        caminho_fuga = buscar_caminho_seguro_astar(self.kb, pos, {self.kb.posicao_inicial})
        movimento_fuga = proximo_movimento_do_caminho(caminho_fuga or [])
        if movimento_fuga:
            return movimento_fuga, "Sem passagens seguras. Retornando a (0, 0) para evacuar a caverna."

        return "ESCALAR", "Impasse absoluto sem movimentos válidos."

    @property
    def matriz_conhecimento(self) -> Optional[List[List[Dict[str, object]]]]:
        return self.kb.para_matriz_interface() if self.kb else None