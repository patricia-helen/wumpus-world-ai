"""Testes unitários do Agente Híbrido (Conhecimento, Inferência, Busca A* e Impasses)."""

from src.agent.agente_hibrido import AgenteHibridoWumpus
from src.agent.busca import buscar_caminho_seguro_astar
from src.agent.conhecimento import BaseConhecimento
from src.agent.inferencia import MotorInferencia


def test_modus_ponens_vizinhos_perpendiculares_seguros() -> None:
    kb = BaseConhecimento(tamanho=4, posicao_inicial=(0, 0))
    motor = MotorInferencia()

    kb.registrar_percepcao((0, 0), {"brisa": False, "fedor": False}, passo=0)
    motor.inferir(kb, (0, 0))

    # Vizinhos perpendiculares de (0, 0) são (1, 0) e (0, 1)
    assert kb.celulas[(1, 0)].segura is True
    assert kb.celulas[(0, 1)].segura is True
    # Diagonal (1, 1) permanece desconhecida
    assert kb.celulas[(1, 1)].segura is None


def test_eliminacao_confirma_poco_e_wumpus() -> None:
    kb = BaseConhecimento(tamanho=4, posicao_inicial=(0, 0))
    motor = MotorInferencia()

    # (0, 0) segura -> marca (1, 0) e (0, 1) como seguras
    kb.registrar_percepcao((0, 0), {"brisa": False, "fedor": False}, passo=0)
    motor.inferir(kb, (0, 0))

    # Em (0, 1) sente brisa; vizinhos perpendiculares são (0, 0)[segura], (0, 2) e (1, 1)
    kb.registrar_percepcao((0, 1), {"brisa": True, "fedor": False}, passo=1)
    motor.inferir(kb, (0, 1))

    # Em (1, 0) sem brisa -> prova que (1, 1) e (2, 0) são seguras
    kb.registrar_percepcao((1, 0), {"brisa": False, "fedor": False}, passo=2)
    motor.inferir(kb, (1, 0))

    # Por eliminação, o único vizinho restante de (0, 1) com brisa é (0, 2)
    assert kb.celulas[(0, 2)].poco_confirmado is True
    assert kb.celulas[(0, 2)].segura is False


def test_busca_astar_apenas_por_celulas_seguras() -> None:
    kb = BaseConhecimento(tamanho=4, posicao_inicial=(0, 0))
    kb.celulas[(0, 1)].segura = True
    kb.celulas[(0, 2)].segura = True
    kb.celulas[(1, 2)].segura = True
    kb.celulas[(1, 1)].poco_confirmado = True  # Bloqueio

    caminho = buscar_caminho_seguro_astar(kb, (0, 0), {(1, 2)})
    assert caminho == [(0, 0), (0, 1), (0, 2), (1, 2)]


def test_agente_pega_ouro_e_escala_na_saida() -> None:
    agente = AgenteHibridoWumpus(epsilon=0.0)
    agente.reiniciar(tamanho=4, posicao_inicial=(0, 0))

    obs_brilho = {
        "size": 4,
        "agent_pos": (0, 1),
        "has_gold": False,
        "arrows": 1,
        "percepts": {"breeze": False, "stench": False, "glitter": True, "bump": False, "scream": False},
    }
    assert agente.agir(obs_brilho) == "PEGAR_OURO"

    obs_volta = {
        "size": 4,
        "agent_pos": (0, 1),
        "has_gold": True,
        "arrows": 1,
        "percepts": {"breeze": False, "stench": False, "glitter": False, "bump": False, "scream": False},
    }
    assert agente.agir(obs_volta) == "IR_A_ESQUERDA"

    obs_saida = {
        "size": 4,
        "agent_pos": (0, 0),
        "has_gold": True,
        "arrows": 1,
        "percepts": {"breeze": False, "stench": False, "glitter": False, "bump": False, "scream": False},
    }
    assert agente.agir(obs_saida) == "ESCALAR"