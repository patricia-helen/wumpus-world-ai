"""Regressões da revisão final e cenários de integração Ambiente + Agente + Interface."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pytest

from src.agent.agente_hibrido import AgenteHibridoWumpus
from src.agent.conhecimento import BaseConhecimento
from src.agent.inferencia import MotorInferencia
from src.avaliar_metricas import classificar_desfecho, executar_lote_experimental
from src.environment.entities import Pit, Wumpus
from src.environment.world import World
from src.main import TRADUZIR_ACAO_PARA_AMBIENTE, SimulacaoReal
from src.ui.view_state import HIDDEN_WORLD_KEYS

LIMITE = 250


def rodar_simulacao(sim, limite=LIMITE):
    snaps = [sim.reset()]
    while not sim.finished and len(snaps) <= limite + 1:
        snaps.append(sim.step())
    return snaps


def espionar_observacoes(sim):
    vistas = []
    original = sim.agente.agir

    def agir(obs):
        vistas.append(obs)
        return original(obs)

    sim.agente.agir = agir
    return vistas


# --------------------------------------------------------------------------
# Regressão 1: grito e impacto devem chegar ao agente após a ação
# --------------------------------------------------------------------------

def test_grito_chega_ao_agente_na_decisao_seguinte():
    # Semente 9 (6x6, 2 Wumpus): o agente atira e mata um Wumpus.
    sim = SimulacaoReal(tamanho=6, num_wumpus=2, seed=9)
    sim.reset()
    vistas = espionar_observacoes(sim)
    gritos_exibidos = 0
    for _ in range(LIMITE):
        if sim.finished:
            break
        gritos_exibidos += sim.step().percepts["scream"]
    assert gritos_exibidos == 1
    assert sum(obs["percepts"]["scream"] for obs in vistas) == 1


def test_impacto_chega_ao_agente_na_decisao_seguinte():
    sim = SimulacaoReal(tamanho=4, seed=0)
    sim.reset()
    vistas = []
    roteiro = iter(["SUBIR", "IR_A_DIREITA"])  # SUBIR em (0, 0) bate na parede
    sim.agente.agir = lambda obs: (vistas.append(obs), next(roteiro))[1]
    colisao = sim.step()
    assert colisao.percepts["bump"] is True and colisao.agent_pos == (0, 0)
    sim.step()
    assert vistas[1]["percepts"]["bump"] is True


# --------------------------------------------------------------------------
# Regressão 2: grito não apaga o conhecimento de outro Wumpus vivo
# --------------------------------------------------------------------------

def _kb_com_dois_wumpus():
    kb = BaseConhecimento(tamanho=6, posicao_inicial=(0, 0))
    for alvo in [(0, 3), (4, 4)]:
        kb.celulas[alvo].wumpus_confirmado = True
        kb.celulas[alvo].segura = False
    kb.celulas[(0, 1)].visitada = kb.celulas[(0, 2)].visitada = True
    kb.celulas[(0, 1)].segura = kb.celulas[(0, 2)].segura = True
    return kb


def test_grito_remove_apenas_o_wumpus_na_linha_de_tiro():
    kb = _kb_com_dois_wumpus()
    kb.registrar_acao((0, 1), "ATIRAR_PARA_DIREITA", passo=4)
    kb.registrar_percepcao((0, 1), {"grito": True}, passo=5)

    abatido, vivo = kb.celulas[(0, 3)], kb.celulas[(4, 4)]
    assert not abatido.wumpus_confirmado and abatido.segura is True
    assert vivo.wumpus_confirmado and vivo.segura is False
    assert kb.eh_letal((4, 4))


def test_grito_nao_declara_segura_celula_com_suspeita_de_poco():
    kb = _kb_com_dois_wumpus()
    kb.celulas[(0, 3)].suspeitas_poco = 1
    kb.registrar_acao((0, 1), "ATIRAR_PARA_DIREITA", passo=4)
    kb.registrar_percepcao((0, 1), {"grito": True}, passo=5)
    assert not kb.celulas[(0, 3)].wumpus_confirmado
    assert kb.celulas[(0, 3)].segura is not True


def test_fedor_antigo_nao_reconfirma_outro_wumpus_apos_abate():
    # (1,3) visitada com fedor tinha como vizinhos o Wumpus abatido (0,3) e a célula
    # desconhecida (2,3). O fedor antigo não pode transformar (2,3) em Wumpus confirmado.
    kb = BaseConhecimento(tamanho=6, posicao_inicial=(0, 0))
    motor = MotorInferencia()
    for pos in [(0, 1), (0, 2), (1, 2), (1, 4)]:
        kb.celulas[pos].visitada = kb.celulas[pos].segura = True
    kb.celulas[(1, 3)].visitada = kb.celulas[(1, 3)].segura = True
    kb.celulas[(1, 3)].percepcoes = {"fedor": True}
    kb.celulas[(0, 3)].wumpus_confirmado = True
    kb.celulas[(0, 3)].segura = False
    kb.registrar_acao((0, 2), "ATIRAR_PARA_DIREITA", passo=3)
    kb.registrar_percepcao((0, 2), {"grito": True}, passo=4)
    motor.inferir(kb, (0, 2))
    assert not kb.celulas[(2, 3)].wumpus_confirmado


def test_fedor_atual_de_outro_wumpus_e_preservado_apos_abate():
    # O agente em (1,2) ouve o grito e ainda sente fedor (outro Wumpus vivo vizinho):
    # essa percepção é posterior ao abate e não pode ser descartada.
    kb = BaseConhecimento(tamanho=6, posicao_inicial=(0, 0))
    kb.celulas[(1, 3)].wumpus_confirmado = True
    kb.celulas[(1, 3)].segura = False
    kb.registrar_acao((1, 2), "ATIRAR_PARA_DIREITA", passo=3)
    kb.registrar_percepcao((1, 2), {"grito": True, "fedor": True}, passo=4)
    assert kb.celulas[(1, 2)].percepcoes["fedor"] is True
    assert not kb.celulas[(1, 3)].wumpus_confirmado


def test_grito_sem_disparo_registrado_nao_altera_crencas():
    kb = _kb_com_dois_wumpus()
    kb.registrar_percepcao((0, 1), {"grito": True}, passo=5)
    assert kb.eh_letal((0, 3)) and kb.eh_letal((4, 4))


@pytest.mark.parametrize("seed", range(40))
def test_dois_wumpus_sem_morte_por_wumpus_apos_abate(seed):
    snaps = rodar_simulacao(SimulacaoReal(tamanho=6, num_wumpus=2, seed=seed))
    assert snaps[-1].cause != "wumpus"


# --------------------------------------------------------------------------
# Regressão 3: a interface não roda indefinidamente com o agente real
# --------------------------------------------------------------------------

def test_simulacao_real_encerra_no_limite_de_passos():
    # Semente 2 (4x4): o agente oscila entre (0,0) e (1,0) sem desfecho.
    sim = SimulacaoReal(tamanho=4, seed=2, max_passos=60)
    snaps = rodar_simulacao(sim, limite=100)
    assert sim.finished
    assert snaps[-1].status == "timeout"
    assert snaps[-1].step == 60


def test_desistencia_real_encerra_a_simulacao():
    sim = SimulacaoReal(tamanho=4, seed=0)
    sim.reset()
    sim.agente.agir = lambda obs: "ESCALAR"  # ESCALAR sem ouro na saída
    snap = sim.step()
    assert sim.finished and snap.status == "gave_up"


# --------------------------------------------------------------------------
# Regressão 4: benchmark separa vitória, morte, desistência e limite
# --------------------------------------------------------------------------

def test_classificacao_de_desfechos():
    vitoria = World(size=4, seed=0)
    vitoria.won = vitoria.done = True
    morte = World(size=4, seed=0)
    morte.agent.alive = False
    limite = World(size=4, seed=0)
    assert classificar_desfecho(vitoria, desistiu=False) == "vitoria"
    assert classificar_desfecho(morte, desistiu=False) == "morte"
    assert classificar_desfecho(limite, desistiu=True) == "desistencia"
    assert classificar_desfecho(limite, desistiu=False) == "limite"


def test_lote_experimental_soma_100_por_cento():
    r = executar_lote_experimental(tamanho=4, partidas=10, limite_passos=120)
    total = r["taxa_vitoria"] + r["taxa_mortes"] + r["taxa_desistencia"] + r["taxa_limite"]
    assert total == pytest.approx(100.0)
    assert r["taxa_limite"] > 0  # sementes 0..9 incluem oscilações conhecidas


# --------------------------------------------------------------------------
# Cenários de integração com o agente real
# --------------------------------------------------------------------------

@pytest.mark.parametrize("tamanho,num_wumpus", [(4, 1), (6, 1), (6, 2), (8, 1)])
@pytest.mark.parametrize("seed", [0, 1, 7, 23, 42])
def test_cenarios_terminam_sem_erro_e_sem_vazar_mapa(tamanho, num_wumpus, seed):
    sim = SimulacaoReal(tamanho=tamanho, num_wumpus=num_wumpus, seed=seed)
    sim.reset()
    vistas = espionar_observacoes(sim)
    snaps = rodar_simulacao(sim)
    assert sim.finished
    assert snaps[-1].status in {"won", "dead", "timeout", "gave_up"}
    assert snaps[-1].step <= LIMITE
    for obs in vistas:
        assert HIDDEN_WORLD_KEYS.isdisjoint(obs)


def test_coleta_do_ouro_e_retorno():
    snaps = rodar_simulacao(SimulacaoReal(tamanho=4, seed=0))
    final = snaps[-1]
    assert final.status == "won" and final.world["has_gold"]
    assert final.agent_pos == (0, 0)
    acoes = [s.last_action for s in snaps]
    assert "PEGAR_OURO" in acoes and acoes[-1] == "ESCALAR"


def test_morte_por_poco_encerra_partida():
    sim = SimulacaoReal(tamanho=4, seed=0)
    sim.reset()
    sim.mundo.pits = [Pit((1, 0))]
    sim.agente.agir = lambda obs: "DESCER"
    snap = sim.step()
    assert sim.finished and snap.status == "dead" and snap.cause == "pit"


def test_morte_por_wumpus_encerra_partida():
    sim = SimulacaoReal(tamanho=4, seed=0)
    sim.reset()
    sim.mundo.wumpus = [Wumpus((0, 1))]
    sim.agente.agir = lambda obs: "IR_A_DIREITA"
    snap = sim.step()
    assert sim.finished and snap.status == "dead" and snap.cause == "wumpus"


def test_disparo_de_flecha_consumida_e_wumpus_abatido():
    sim = SimulacaoReal(tamanho=6, num_wumpus=2, seed=9)
    snaps = rodar_simulacao(sim)
    tiros = [s for s in snaps if (s.last_action or "").startswith("ATIRAR_")]
    assert len(tiros) == 1
    assert tiros[0].world["arrows"] == 0 and tiros[0].percepts["scream"]
    assert len(tiros[0].world["wumpus"]) == 1


def test_reinicio_gera_partida_nova_e_estado_limpo():
    sim = SimulacaoReal(tamanho=4, seed=5)
    primeira = rodar_simulacao(sim)
    segunda_inicio = sim.reset()
    assert not sim.finished
    assert segunda_inicio.step == 0 and segunda_inicio.agent_pos == (0, 0)
    # Conhecimento da partida anterior apagado: só a casa inicial é conhecida (segura).
    estados = [cell.state for row in segunda_inicio.knowledge for cell in row]
    assert segunda_inicio.knowledge[0][0].state == "SAFE"
    assert estados.count("UNKNOWN") == len(estados) - 1
    assert primeira[-1].step > 0
    assert any(s.state == "VISITED" for row in primeira[-1].knowledge for s in row)


def test_traducao_cobre_todas_as_acoes_do_agente():
    from src.agent.agente_hibrido import ACOES_MOVIMENTO, DIRECAO_TIRO
    for acao in [*ACOES_MOVIMENTO, *DIRECAO_TIRO.values(), "PEGAR_OURO", "ESCALAR"]:
        assert acao in TRADUZIR_ACAO_PARA_AMBIENTE
    assert isinstance(AgenteHibridoWumpus(epsilon=0.0).motor, MotorInferencia)


# --------------------------------------------------------------------------
# Regressão 5: inferências após o abate de um Wumpus (semente 148)
# --------------------------------------------------------------------------

def crencas_contraditas(sim):
    """Conferência feita pelo teste (o agente nunca vê o mapa real)."""
    kb, mundo = sim.agente.kb, sim.mundo
    pocos = {p.pos for p in mundo.pits}
    vivos = {w.pos for w in mundo.wumpus if w.alive}
    erros = set()
    for pos, fato in kb.celulas.items():
        if fato.segura is True and (pos in pocos or pos in vivos):
            erros.add(("segura_falsa", pos))
        if fato.poco_confirmado and pos not in pocos:
            erros.add(("poco_falso", pos))
        if fato.wumpus_confirmado and pos not in vivos:
            erros.add(("wumpus_falso", pos))
    return erros


def auditar(sim, limite=LIMITE):
    """Confere as crenças em cada decisão: após o TELL/INFER e antes de a ação ser executada.

    Conferir depois de ``World.step`` acusaria falsamente o Wumpus que acabou de morrer:
    o agente só ouve o grito na decisão seguinte.
    """
    sim.reset()
    erros = set()
    decidir = sim.agente.agir

    def agir(obs):
        acao = decidir(obs)
        erros.update(crencas_contraditas(sim))
        return acao

    sim.agente.agir = agir
    for _ in range(limite):
        if sim.finished:
            break
        sim.step()
    return erros


@pytest.mark.parametrize("estrategia", ["original", "cautelosa"])
def test_semente_148_nao_cria_wumpus_falso_apos_o_abate(estrategia):
    # O tiro sai de (3,2) para cima: (2,2) já é poço confirmado e o Wumpus morre em (1,2).
    # O fedor antigo em (0,2) não pode confirmar um Wumpus inexistente em (0,3).
    sim = SimulacaoReal(tamanho=4, seed=148, estrategia=estrategia)
    assert auditar(sim) == set()
    assert not sim.agente.kb.celulas[(0, 3)].wumpus_confirmado


def _linha_com_poco_e_wumpus():
    # Atirador em (3,2) atira para cima: (2,2) poço confirmado, (1,2) Wumpus, (0,2) visitada com fedor.
    kb = BaseConhecimento(tamanho=4, posicao_inicial=(0, 0))
    for pos in [(0, 0), (0, 1), (0, 2), (1, 1), (3, 2)]:
        kb.celulas[pos].visitada = kb.celulas[pos].segura = True
    kb.celulas[(0, 2)].percepcoes = {"fedor": True}
    kb.celulas[(1, 1)].percepcoes = {"fedor": True}
    kb.celulas[(2, 2)].poco_confirmado = True
    kb.celulas[(2, 2)].segura = False
    kb.celulas[(0, 3)].suspeitas_wumpus = 1
    kb.celulas[(1, 2)].suspeitas_wumpus = 2
    return kb


def test_poco_confirmado_na_linha_nao_e_tomado_como_o_wumpus_abatido():
    kb = _linha_com_poco_e_wumpus()
    kb.registrar_acao((3, 2), "ATIRAR_PARA_CIMA", passo=10)
    kb.registrar_percepcao((3, 2), {"grito": True}, passo=11)
    assert kb.celulas[(2, 2)].poco_confirmado  # o poço continua conhecido
    abatido = kb.celulas[(1, 2)]
    assert not abatido.wumpus_confirmado and abatido.suspeitas_wumpus == 0
    # O fedor antigo de (0,2) podia vir do abatido: deixa de valer como prova.
    assert "fedor" not in kb.celulas[(0, 2)].percepcoes
    assert kb.celulas[(0, 2)].percepcoes["fedor_inconclusivo"]
    assert kb.celulas[(0, 3)].suspeitas_wumpus == 0
    MotorInferencia().inferir(kb, (3, 2))
    assert not kb.celulas[(0, 3)].wumpus_confirmado


def test_posicao_do_abatido_incerta_mantem_a_incerteza():
    # Linha: (0,2) desconhecida e (0,3) Wumpus confirmado. O abatido pode estar em qualquer uma.
    kb = BaseConhecimento(tamanho=6, posicao_inicial=(0, 0))
    kb.celulas[(0, 1)].visitada = kb.celulas[(0, 1)].segura = True
    kb.celulas[(0, 1)].percepcoes = {"brisa": True}  # (0,2) pode ter poço
    kb.celulas[(0, 2)].suspeitas_poco = 1
    kb.celulas[(0, 3)].wumpus_confirmado = True
    kb.celulas[(0, 3)].segura = False
    kb.registrar_acao((0, 1), "ATIRAR_PARA_DIREITA", passo=3)
    kb.registrar_percepcao((0, 1), {"grito": True}, passo=4)
    primeira, confirmado = kb.celulas[(0, 2)], kb.celulas[(0, 3)]
    # (0,2) não tem mais Wumpus vivo, mas nada prova a ausência de poço: não fica segura.
    assert primeira.suspeitas_wumpus == 0 and primeira.segura is not True
    # (0,3) pode ter sido o abatido: deixa de ser certeza, mas continua suspeita.
    assert not confirmado.wumpus_confirmado and confirmado.suspeitas_wumpus >= 1
    assert confirmado.segura is not True


def test_wumpus_rebaixado_continua_suspeito_mesmo_com_fedor_antigo_inconclusivo():
    # Semente 16 (6x6): tiro de (3,3) para cima; (2,3) e (1,3) desconhecidas, (0,3) Wumpus confirmado
    # pelo fedor de (0,2). Esse fedor fica inconclusivo, mas (0,3) pode continuar vivo.
    kb = BaseConhecimento(tamanho=6, posicao_inicial=(0, 0))
    for pos in [(0, 2), (2, 2), (3, 3)]:
        kb.celulas[pos].visitada = kb.celulas[pos].segura = True
        kb.celulas[pos].percepcoes = {"brisa": True}
    kb.celulas[(0, 2)].percepcoes["fedor"] = True
    kb.celulas[(0, 3)].wumpus_confirmado = True
    kb.celulas[(0, 3)].segura = False
    kb.registrar_acao((3, 3), "ATIRAR_PARA_CIMA", passo=16)
    kb.registrar_percepcao((3, 3), {"grito": True, "brisa": True}, passo=17)
    assert kb.celulas[(0, 2)].percepcoes.get("fedor_inconclusivo")
    assert not kb.celulas[(0, 3)].wumpus_confirmado and kb.celulas[(0, 3)].suspeitas_wumpus >= 1


def test_celula_liberada_de_wumpus_com_prova_de_ausencia_de_poco_fica_segura():
    kb = BaseConhecimento(tamanho=6, posicao_inicial=(0, 0))
    kb.celulas[(0, 1)].visitada = kb.celulas[(0, 1)].segura = True  # sem brisa: (0,2) não tem poço
    kb.celulas[(0, 2)].wumpus_confirmado = True
    kb.celulas[(0, 2)].segura = False
    kb.registrar_acao((0, 1), "ATIRAR_PARA_DIREITA", passo=3)
    kb.registrar_percepcao((0, 1), {"grito": True}, passo=4)
    assert kb.celulas[(0, 2)].segura is True and not kb.eh_letal((0, 2))


def test_wumpus_fora_da_linha_e_fedor_independente_sao_preservados():
    kb = BaseConhecimento(tamanho=6, posicao_inicial=(0, 0))
    for pos in [(0, 1), (0, 2), (3, 3), (4, 2)]:
        kb.celulas[pos].visitada = kb.celulas[pos].segura = True
    kb.celulas[(0, 3)].wumpus_confirmado = True
    kb.celulas[(0, 3)].segura = False
    kb.celulas[(4, 4)].wumpus_confirmado = True
    kb.celulas[(4, 4)].segura = False
    kb.celulas[(3, 3)].percepcoes = {"fedor": True}  # longe do abatido: continua prova válida
    kb.registrar_acao((0, 2), "ATIRAR_PARA_DIREITA", passo=5)
    kb.registrar_percepcao((0, 2), {"grito": True}, passo=6)
    assert not kb.celulas[(0, 3)].wumpus_confirmado
    assert kb.celulas[(4, 4)].wumpus_confirmado and kb.eh_letal((4, 4))
    assert kb.celulas[(3, 3)].percepcoes.get("fedor") is True


@pytest.mark.parametrize("tamanho,num_wumpus,sementes", [
    (4, 1, range(140, 150)), (6, 2, range(0, 30)), (8, 2, range(0, 15)),
])
@pytest.mark.parametrize("estrategia", ["original", "cautelosa"])
def test_nenhuma_crenca_contradiz_o_mapa_em_partidas_com_abate(tamanho, num_wumpus, sementes, estrategia):
    for seed in sementes:
        sim = SimulacaoReal(tamanho=tamanho, num_wumpus=num_wumpus, seed=seed, estrategia=estrategia)
        assert auditar(sim) == set(), (tamanho, num_wumpus, seed)


# --------------------------------------------------------------------------
# Relatório de métricas: estratégia identificada e desfechos corretos
# --------------------------------------------------------------------------

def test_relatorio_identifica_estrategia_e_nao_chama_limite_de_evacuacao(tmp_path):
    from src.avaliar_metricas import gerar_relatorio_e_grafico, gerar_tabela_markdown

    resultados = [executar_lote_experimental(tamanho=4, partidas=6, limite_passos=80, estrategia=e)
                  for e in ("original", "cautelosa")]
    tabela = gerar_tabela_markdown(resultados, partidas=6, limite_passos=80)
    assert "Original (padrão)" in tabela and "Cautelosa (opcional)" in tabela
    for coluna in ("Vitórias", "Mortes", "Desistências reais", "Limite de passos", "Média de passos",
                   "Pontuação média"):
        assert coluna in tabela
    assert "Evacuação" not in tabela and "evacuação segura" in tabela.lower()  # citada só como "não é"
    linhas = [linha for linha in tabela.splitlines() if linha.startswith("| Original") or linha.startswith("| Cautelosa")]
    assert len(linhas) == 2

    gerar_relatorio_e_grafico(resultados, pasta=tmp_path)
    gravado = (tmp_path / "resultados_metricas.md").read_text(encoding="utf-8")
    assert "Original (padrão)" in gravado and "Cautelosa (opcional)" in gravado and "Evacuação" not in gravado
    assert (tmp_path / "grafico_desempenho.png").stat().st_size > 10_000
