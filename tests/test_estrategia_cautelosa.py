"""Regressões de ciclos de movimentação e da estratégia cautelosa de impasse (opcional)."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pytest

from src.agent.agente_hibrido import AgenteHibridoWumpus
from src.agent.conhecimento import BaseConhecimento
from src.agent.estrategia_cautelosa import AgenteCauteloso, DetectorCiclos, criar_agente
from src.avaliar_metricas import executar_lote_experimental
from src.main import SimulacaoReal, main
from src.ui.view_state import HIDDEN_WORLD_KEYS

MOVIMENTOS = {"SUBIR": (-1, 0), "DESCER": (1, 0), "IR_A_ESQUERDA": (0, -1), "IR_A_DIREITA": (0, 1)}


def rodar(sim, limite=250):
    snaps = [sim.reset()]
    while not sim.finished and len(snaps) <= limite + 1:
        snaps.append(sim.step())
    return snaps


# --------------------------------------------------------------------------
# Detector de ciclos
# --------------------------------------------------------------------------

def test_detector_conta_retorno_sem_conhecimento_novo():
    kb = BaseConhecimento(tamanho=4)
    detector = DetectorCiclos()
    assert not detector.registrar(kb, (0, 0))
    assert not detector.registrar(kb, (1, 0))
    assert detector.registrar(kb, (0, 0))
    assert detector.total == 1


def test_detector_reinicia_quando_o_conhecimento_muda():
    kb = BaseConhecimento(tamanho=4)
    detector = DetectorCiclos()
    detector.registrar(kb, (0, 0))
    detector.registrar(kb, (1, 0))
    kb.celulas[(2, 0)].segura = True  # aprendeu algo novo
    assert not detector.registrar(kb, (0, 0))
    assert detector.total == 0


def test_agente_original_oscila_no_impasse_documentado():
    # 4x4 semente 2: aproxima-se da fronteira e recua (Q domina o risco) até o limite.
    sim = SimulacaoReal(tamanho=4, seed=2, max_passos=60)
    detector = DetectorCiclos()
    sim.reset()
    while not sim.finished:
        detector.registrar(sim.agente.kb, sim.mundo.agent.pos)
        snap = sim.step()
    assert snap.status == "timeout"
    assert detector.total > 20


# --------------------------------------------------------------------------
# Estratégia cautelosa
# --------------------------------------------------------------------------

def test_padrao_continua_sendo_a_estrategia_original():
    sim = SimulacaoReal(tamanho=4, seed=0)
    assert type(sim.agente) is AgenteHibridoWumpus
    assert type(criar_agente()) is AgenteHibridoWumpus
    assert isinstance(criar_agente("cautelosa"), AgenteCauteloso)
    with pytest.raises(ValueError):
        criar_agente("ousada")


def test_cautelosa_encerra_o_impasse_da_semente_2_com_desistencia_real():
    sim = SimulacaoReal(tamanho=4, seed=2, estrategia="cautelosa")
    snaps = rodar(sim)
    assert snaps[-1].status == "gave_up"
    assert snaps[-1].agent_pos == (0, 0) and snaps[-1].last_action == "ESCALAR"
    assert snaps[-1].step < 30
    assert sim.agente.detector_ciclos.total == 0


@pytest.mark.parametrize("tamanho,num_wumpus", [(4, 1), (6, 1), (6, 2), (8, 1)])
@pytest.mark.parametrize("seed", range(15))
def test_cautelosa_sem_ciclos_sem_limite_e_sem_entrar_em_celula_nao_provada(tamanho, num_wumpus, seed):
    sim = SimulacaoReal(tamanho=tamanho, num_wumpus=num_wumpus, seed=seed, estrategia="cautelosa")
    sim.reset()
    agente = sim.agente
    original = agente.agir
    vistas = []

    def agir(obs):
        vistas.append(obs)
        acao = original(obs)
        if acao in MOVIMENTOS:
            dl, dc = MOVIMENTOS[acao]
            destino = (obs["agent_pos"][0] + dl, obs["agent_pos"][1] + dc)
            assert agente.kb.eh_transitavel(destino), (acao, destino)
        return acao

    agente.agir = agir
    snaps = [sim.step()]
    while not sim.finished:
        snaps.append(sim.step())
    assert snaps[-1].status in {"won", "gave_up"}
    assert agente.detector_ciclos.total == 0
    assert all(HIDDEN_WORLD_KEYS.isdisjoint(obs) for obs in vistas)


def test_tiro_sem_grito_libera_a_linha_sem_inventar_seguranca_contra_poco():
    agente = AgenteCauteloso()
    agente.reiniciar(tamanho=4)
    kb = agente.kb
    kb.celulas[(0, 0)].visitada = True
    kb.celulas[(0, 1)].visitada = kb.celulas[(0, 1)].segura = True
    kb.celulas[(0, 1)].percepcoes = {"fedor": True}
    for alvo in [(0, 2), (0, 3)]:
        kb.celulas[alvo].suspeitas_wumpus = 1
    agente._ultima_acao = "ATIRAR_PARA_DIREITA"
    agente._registrar_disparo_sem_grito({"agent_pos": (0, 1), "percepts": {"scream": False}})
    vizinha, distante = kb.celulas[(0, 2)], kb.celulas[(0, 3)]
    assert vizinha.segura is True and vizinha.suspeitas_wumpus == 0
    # (0,3) não tem vizinho visitado: pode ter poço, então continua desconhecida.
    assert distante.suspeitas_wumpus == 0 and distante.segura is not True


def test_tiro_com_grito_nao_aciona_a_liberacao_sem_grito():
    agente = AgenteCauteloso()
    agente.reiniciar(tamanho=4)
    agente.kb.celulas[(0, 2)].wumpus_confirmado = True
    agente._ultima_acao = "ATIRAR_PARA_DIREITA"
    agente._registrar_disparo_sem_grito({"agent_pos": (0, 1), "percepts": {"scream": True}})
    assert agente.kb.celulas[(0, 2)].wumpus_confirmado  # o grito é tratado pela KB


def test_sondagem_atira_so_em_suspeita_exclusiva_de_wumpus():
    agente = AgenteCauteloso()
    agente.reiniciar(tamanho=4)
    kb = agente.kb
    kb.celulas[(0, 0)].visitada = True
    kb.celulas[(0, 1)].suspeitas_wumpus = 1
    kb.celulas[(0, 1)].suspeitas_poco = 1  # também pode ser poço: não sonda
    kb.celulas[(1, 0)].suspeitas_wumpus = 1
    acao, _ = agente._resolver_impasse((0, 0), "")
    assert acao == "ATIRAR_PARA_BAIXO"
    agente.kb.tem_flecha = False
    assert agente._resolver_impasse((0, 0), "")[0] == "ESCALAR"


def test_benchmark_reporta_ciclos_e_cautelosa_nao_chega_ao_limite():
    original = executar_lote_experimental(tamanho=4, partidas=10, limite_passos=120)
    cautelosa = executar_lote_experimental(tamanho=4, partidas=10, limite_passos=120, estrategia="cautelosa")
    assert original["ciclos"] > 0 and original["taxa_limite"] > 0
    assert cautelosa["ciclos"] == 0 and cautelosa["taxa_limite"] == 0
    assert cautelosa["taxa_mortes"] <= original["taxa_mortes"]
    assert cautelosa["taxa_vitoria"] >= original["taxa_vitoria"]


def test_cli_aceita_a_estrategia_e_recusa_valor_invalido(monkeypatch):
    usadas = []
    monkeypatch.setattr("src.main.WumpusApp", lambda fonte, step_interval, **_: usadas.append(fonte) or
                        type("App", (), {"run": lambda self: None})())
    assert main(["--estrategia", "cautelosa", "--seed", "1"]) == 0
    assert isinstance(usadas[0].agente, AgenteCauteloso)
    with pytest.raises(SystemExit):
        main(["--estrategia", "ousada"])
