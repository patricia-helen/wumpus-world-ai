"""Treinamento offline (headless) da Tabela Q do Agente Híbrido."""

from __future__ import annotations

from src.agent.agente_hibrido import AgenteHibridoWumpus
from src.environment.world import World
from src.ui.view_state import agent_observation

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


def treinar_agente(episodios: int = 3000, tamanho: int = 4) -> AgenteHibridoWumpus:
    agente = AgenteHibridoWumpus(epsilon=0.25)

    for ep in range(episodios):
        agente.epsilon = max(0.02, 0.25 * (1 - ep / episodios))
        mundo = World(size=tamanho, seed=ep)
        agente.reiniciar(tamanho=tamanho, posicao_inicial=mundo.agent.pos)

        encerrado = False
        # Percepções devolvidas pelo step() anterior (get_percepts() consome impacto e grito).
        percepcoes = mundo.get_percepts()
        while not encerrado and mundo.agent.steps < 150:
            obs = agent_observation(mundo.get_state(), percepcoes)
            pos_anterior = mundo.agent.pos
            ouro_anterior = mundo.agent.has_gold
            flechas_anteriores = mundo.agent.arrows

            acao_pt = agente.agir(obs)
            acao_ambiente = TRADUZIR_ACAO_PARA_AMBIENTE[acao_pt]
            percepcoes, encerrado, _ = mundo.step(acao_ambiente)

            # Recompensas alinhadas à especificação teórica
            if encerrado and mundo.won:
                recompensa = 1000.0
            elif encerrado and not mundo.agent.alive:
                recompensa = -1000.0
            elif not ouro_anterior and mundo.agent.has_gold:
                recompensa = 1000.0
            elif percepcoes.get("scream"):
                recompensa = 200.0
            elif flechas_anteriores > mundo.agent.arrows and not percepcoes.get("scream"):
                recompensa = -50.0
            elif mundo.agent.pos == pos_anterior and acao_pt in {"SUBIR", "DESCER", "IR_A_ESQUERDA", "IR_A_DIREITA"}:
                recompensa = -5.0
            else:
                recompensa = -1.0

            proxima_obs = None if encerrado else agent_observation(mundo.get_state(), percepcoes)
            agente.atualizar_valor_q(recompensa, proxima_obs, encerrado)

    agente.epsilon = 0.0
    agente.salvar_tabela_q()
    return agente


if __name__ == "__main__":
    agente_treinado = treinar_agente(episodios=3000, tamanho=4)
    print(f"Treinamento concluído! Estados aprendidos na Tabela Q: {len(agente_treinado.tabela_q)}")