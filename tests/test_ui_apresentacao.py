"""Acabamento visual: ações em português, tipos de decisão, estados, aviso final, velocidade e semente."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from dataclasses import replace

import pygame
import pytest

import src.ui.renderer as renderer_mod
from src.agent.agente_hibrido import ACOES_MOVIMENTO, DIRECAO_TIRO
from src.main import SimulacaoReal, criar_fonte, main
from src.ui.decision import ACTION_DESCRIPTIONS, classify_decision, split_reasoning
from src.ui.demo import DemoSimulation
from src.ui.match_config import MAX_INTERVAL, MIN_INTERVAL, MatchConfig
from src.ui.renderer import (
    BANNER_FULL_SECONDS, END_BANNERS, MIN_WINDOW, STATUS_LABELS, Renderer, ViewOptions, WumpusApp, status_text,
)

JANELAS = [MIN_WINDOW, (1366, 768)]


@pytest.fixture(scope="module", autouse=True)
def pygame_session():
    pygame.init()
    pygame.display.set_mode((1, 1))
    yield
    pygame.quit()


def app_real(config, window=(1366, 768)):
    app = WumpusApp(criar_fonte(config), step_interval=config.interval, config=config, source_factory=criar_fonte)
    surface = pygame.Surface(window)
    app.update(0)
    app.render(surface)
    return app, surface


def jogar(app, surface=None, limite=300):
    for _ in range(limite):
        if app.finished:
            break
        app.handle_action("step")
        if surface is not None:
            app.update(0)
            app.render(surface)


def textos_desenhados(monkeypatch):
    """Registra todo texto desenhado pelo renderer (e se foi cortado com reticências)."""
    desenhados, cortados = [], []
    draw, fit = renderer_mod.draw_text, renderer_mod.fit_text

    def espiar_draw(surface, text, *args, **kwargs):
        desenhados.append(text)
        return draw(surface, text, *args, **kwargs)

    def espiar_fit(text, font, width):
        resultado = fit(text, font, width)
        if resultado != text:
            cortados.append(text)
        return resultado

    monkeypatch.setattr(renderer_mod, "draw_text", espiar_draw)
    monkeypatch.setattr(renderer_mod, "fit_text", espiar_fit)
    return desenhados, cortados


# --------------------------------------------------------------------------
# Ações reais do agente em português e tipos de decisão
# --------------------------------------------------------------------------

def test_todas_as_acoes_do_agente_real_tem_descricao():
    for acao in [*ACOES_MOVIMENTO, *DIRECAO_TIRO.values(), "PEGAR_OURO", "ESCALAR"]:
        assert ACTION_DESCRIPTIONS.get(acao), acao


def test_separacao_entre_inferencia_e_motivo():
    inferencia, motivo = split_reasoning(
        "Eliminação por brisa em (1, 1): poço confirmado em (1, 2). Explorando célula segura inexplorada (2, 0) via A*.")
    assert inferencia == "Eliminação por brisa em (1, 1): poço confirmado em (1, 2)."
    assert motivo.startswith("Explorando célula segura")
    assert split_reasoning("Wumpus deduzido na linha de tiro! Executando ATIRAR_PARA_CIMA.")[0] is None


@pytest.mark.parametrize("acao,texto,ouro,tipo", [
    ("IR_A_DIREITA", "Explorando célula segura inexplorada (0, 1) via A* (IR_A_DIREITA).", False, "explore"),
    ("SUBIR", "Ouro coletado. Retornando para (0, 0) via A* (SUBIR).", True, "return"),
    ("ATIRAR_PARA_CIMA", "Wumpus deduzido na linha de tiro! Executando ATIRAR_PARA_CIMA.", False, "shoot"),
    ("ATIRAR_PARA_BAIXO", "Impasse: sondando (1, 0) (suspeita só de Wumpus) com ATIRAR_PARA_BAIXO.", False, "probe"),
    ("PEGAR_OURO", "Brilho detectado em (2, 0)! Executando PEGAR_OURO.", False, "grab"),
    ("ESCALAR", "Retornou a (0, 0) com o ouro. Executando ESCALAR para vencer!", True, "exit"),
    ("ESCALAR", "Impasse sem célula provada segura: escalando sem o ouro (desistência).", False, "give_up"),
    ("DESCER", "Impasse sem célula provada segura: retornando a (0, 0) para escalar.", False, "evacuate"),
    ("SUBIR", "Sem passagens seguras. Retornando a (0, 0) para evacuar a caverna.", False, "evacuate"),
    ("DESCER", "Impasse lógico: avançando rumo à fronteira (2, 1) (risco: 60% + Q-Learning).", False, "risk"),
    (None, "Início em (0, 0). Casa inicial marcada como segura.", False, "start"),
])
def test_classificacao_das_decisoes(acao, texto, ouro, tipo):
    assert classify_decision(acao, texto, ouro).kind == tipo


@pytest.mark.parametrize("estrategia", ["original", "cautelosa"])
@pytest.mark.parametrize("tamanho,num_wumpus", [(4, 1), (6, 2)])
def test_todas_as_decisoes_reais_sao_reconhecidas(estrategia, tamanho, num_wumpus):
    # Se o texto do agente mudar, a interface não pode passar a exibir um tipo genérico.
    tipos = set()
    for seed in range(12):
        sim = SimulacaoReal(tamanho=tamanho, num_wumpus=num_wumpus, seed=seed, estrategia=estrategia, max_passos=80)
        sim.reset()
        while not sim.finished:
            snap = sim.step()
            decisao = classify_decision(snap.last_action, snap.reasoning, bool(snap.world.get("has_gold")))
            assert decisao.kind != "move", (seed, snap.last_action, snap.reasoning)
            tipos.add(decisao.kind)
            if snap.reasoning.startswith(("Sem brisa/fedor", "Eliminação por")):
                assert decisao.inference is not None
    assert {"explore", "grab", "return", "exit"} <= tipos


def test_cartao_mostra_acao_real_descricao_tipo_e_inferencia(monkeypatch):
    app, surface = app_real(MatchConfig(8, 1, "original", seed=1), MIN_WINDOW)
    for _ in range(6):  # passo 6: dedução "Sem brisa/fedor" + exploração
        app.handle_action("step")
    desenhados, _ = textos_desenhados(monkeypatch)
    app.render(surface)
    assert app.snapshot.last_action == "IR_A_ESQUERDA"
    assert {"IR_A_ESQUERDA", "mover para a esquerda", "Exploração segura", "Inferência"} <= set(desenhados)


@pytest.mark.parametrize("window", JANELAS)
def test_tiro_e_desistencia_aparecem_no_cartao(window, monkeypatch):
    desenhados, _ = textos_desenhados(monkeypatch)
    app, surface = app_real(MatchConfig(8, 1, "original", seed=1), window)
    for _ in range(10):  # passo 10: tiro com grito
        app.handle_action("step")
    app.render(surface)
    assert "Disparo da flecha" in desenhados and "atirar para baixo" in desenhados
    desenhados.clear()
    app2, surface2 = app_real(MatchConfig(4, 1, "cautelosa", seed=2), window)
    jogar(app2)
    app2.render(surface2)
    assert "Desistência" in desenhados and "DESISTÊNCIA" in desenhados


# --------------------------------------------------------------------------
# Estados padronizados e legibilidade
# --------------------------------------------------------------------------

def test_estados_padronizados_no_cabecalho_cartao_e_aviso():
    snap = DemoSimulation().reset()
    for status, titulo in [("won", "VITÓRIA"), ("dead", "DERROTA"), ("timeout", "LIMITE DE PASSOS"),
                           ("gave_up", "DESISTÊNCIA")]:
        rotulo = status_text(replace(snap, status=status), running=False)[0]
        assert rotulo.upper() == titulo == END_BANNERS[status][0]


def test_partida_em_andamento_nao_aparece_como_executando_quando_pausada():
    # Snapshot.status vale "running" durante a partida; o rótulo depende do app.
    snap = DemoSimulation().reset()
    assert snap.status == "running"
    assert status_text(snap, running=False)[0] == "Pronta"
    assert status_text(replace(snap, step=3), running=False)[0] == "Pausada"
    assert status_text(replace(snap, step=3), running=True)[0] == "Executando"


@pytest.mark.parametrize("window", JANELAS)
@pytest.mark.parametrize("status", ["won", "dead", "timeout", "gave_up"])
def test_rotulos_de_estado_nao_sao_cortados(window, status, monkeypatch):
    _, cortados = textos_desenhados(monkeypatch)
    snap = replace(DemoSimulation().reset(), status=status, cause="pit" if status == "dead" else None)
    Renderer().draw(pygame.Surface(window), snap, ViewOptions(wumpus_count=2))
    rotulos = {label for label, _ in STATUS_LABELS.values()}
    assert not rotulos & set(cortados)


@pytest.mark.parametrize("window", JANELAS)
@pytest.mark.parametrize("config", [MatchConfig(4, 1, "original", seed=0), MatchConfig(6, 2, "cautelosa", seed=119),
                                    MatchConfig(8, 1, "original", seed=3)])
def test_partidas_reais_sem_textos_do_painel_cortados(window, config, monkeypatch):
    _, cortados = textos_desenhados(monkeypatch)
    app, surface = app_real(config, window)
    jogar(app, surface)
    # Só a dedução longa recebe reticências de propósito quando o espaço é curto.
    assert all(t.endswith(" …") for t in cortados), cortados


@pytest.mark.parametrize("window", JANELAS)
def test_cartoes_do_painel_nao_se_sobrepoem_e_historico_preservado(window):
    app, surface = app_real(MatchConfig(8, 1, "original", seed=1), window)
    jogar(app, surface, limite=12)
    pl = app.renderer.panel_layout
    cards = [pl.status, pl.decision, pl.history, pl.controls] + ([pl.percepts] if pl.percepts else [])
    for i, a in enumerate(cards):
        assert all(not a.colliderect(b) for b in cards[i + 1:])
    assert app.renderer.history_capacity >= 3
    assert pl.reasoning_lines >= 2


# --------------------------------------------------------------------------
# Aviso de vitória / desistência
# --------------------------------------------------------------------------

def _fim(config, window=MIN_WINDOW, segundos=1.0):
    app, surface = app_real(config, window)
    jogar(app)
    for _ in range(round(segundos / 0.1)):
        app.update(0.1)
    return app, surface


@pytest.mark.parametrize("window", JANELAS)
def test_aviso_de_vitoria_traz_passos_pontos_estrategia_e_semente(window, monkeypatch):
    app, surface = _fim(MatchConfig(4, 1, "original", seed=0), window)
    desenhados, _ = textos_desenhados(monkeypatch)
    app.render(surface)
    assert app.snapshot.status == "won"
    assert "VITÓRIA" in desenhados
    assert "10 passos · 1.490 pontos" in desenhados
    assert "Estratégia original · semente 0" in desenhados


def test_aviso_sem_semente_no_modo_demonstracao(monkeypatch):
    app = WumpusApp(DemoSimulation())
    jogar(app)
    desenhados, _ = textos_desenhados(monkeypatch)
    app.render(pygame.Surface(MIN_WINDOW))
    assert "VITÓRIA" in desenhados and not any("semente" in t for t in desenhados)


def test_aviso_vira_faixa_compacta_e_libera_o_tabuleiro(monkeypatch):
    app, surface = _fim(MatchConfig(4, 1, "original", seed=0), segundos=BANNER_FULL_SECONDS + 0.5)
    desenhados, _ = textos_desenhados(monkeypatch)
    app.render(surface)
    assert "VITÓRIA · 10 passos · 1.490 pontos" in desenhados
    assert "Ouro coletado e agente fora da caverna" not in desenhados


def test_aviso_nao_reaparece_inteiro_apos_reinicio():
    app, _ = _fim(MatchConfig(4, 1, "original", seed=0))
    assert app.view.end_time is not None
    app.handle_action("reset")
    assert app.view.end_time is None


# --------------------------------------------------------------------------
# Velocidade: fonte única, terminologia e linha de comando
# --------------------------------------------------------------------------

def test_limites_de_velocidade_tem_fonte_unica():
    assert (WumpusApp.MIN_INTERVAL, WumpusApp.MAX_INTERVAL) == (MIN_INTERVAL, MAX_INTERVAL)


def test_teclas_e_painel_usam_o_mesmo_passo_e_os_mesmos_limites():
    app, surface = app_real(MatchConfig(interval=0.6, seed=0))
    app.handle_action("faster")
    assert app.step_interval == pytest.approx(0.4)
    for _ in range(30):
        app.handle_action("slower")
    assert app.step_interval == pytest.approx(MAX_INTERVAL)
    app.handle_action("configure")
    assert app.config_overlay.interval == pytest.approx(MAX_INTERVAL)


@pytest.mark.parametrize("valor,esperado", [(0.05, MIN_INTERVAL), (5.0, MAX_INTERVAL), (0.6, 0.6)])
def test_intervalo_da_linha_de_comando_e_ajustado_a_faixa(valor, esperado, monkeypatch, capsys):
    usados = []

    class AppFalso:
        def __init__(self, fonte, step_interval=0.8, config=None, source_factory=None):
            usados.append((step_interval, config))

        def run(self):
            return None

    monkeypatch.setattr("src.main.WumpusApp", AppFalso)
    assert main(["--interval", str(valor), "--seed", "1"]) == 0
    assert usados[-1][0] == pytest.approx(esperado) and usados[-1][1].interval == pytest.approx(esperado)
    aviso = capsys.readouterr().err
    assert ("ajustado" in aviso) == (valor != esperado)
    assert WumpusApp(DemoSimulation(), step_interval=valor).step_interval == pytest.approx(esperado)


def test_cartao_usa_o_termo_velocidade(monkeypatch):
    desenhados, _ = textos_desenhados(monkeypatch)
    app, surface = app_real(MatchConfig(seed=0))
    app.render(surface)
    assert "Velocidade" in desenhados and "0,6 s/passo" in desenhados and "Intervalo" not in desenhados


# --------------------------------------------------------------------------
# Semente: sorteada quando omitida, repetida no reinício e oferecida no painel
# --------------------------------------------------------------------------

def _trajeto(sim, passos=40):
    snaps = [sim.reset()]
    for _ in range(passos):
        if sim.finished:
            break
        snaps.append(sim.step())
    return [(s.agent_pos, s.last_action) for s in snaps]


def test_semente_omitida_e_sorteada_exibida_e_reproduzivel():
    sim = SimulacaoReal(tamanho=6, num_wumpus=2, seed=None)
    assert isinstance(sim.current_seed, int) and sim.seed_sorteada
    original = _trajeto(sim)
    repeticao = SimulacaoReal(tamanho=6, num_wumpus=2, seed=sim.current_seed)
    assert _trajeto(repeticao) == original


def test_reiniciar_repete_a_mesma_partida():
    sim = SimulacaoReal(tamanho=6, num_wumpus=1, seed=7)
    primeira = _trajeto(sim)
    assert sim.current_seed == 7
    assert _trajeto(sim) == primeira and sim.current_seed == 7


def test_semente_aleatoria_aparece_no_cabecalho_no_aviso_e_no_painel(monkeypatch):
    app, surface = app_real(MatchConfig(4, 1, "cautelosa", seed=None), MIN_WINDOW)
    seed = app.source.current_seed
    assert f"semente {seed}" in [t for t, _ in app.view.match_tags] and app.view.seed == seed
    app.handle_action("reset")
    assert app.source.current_seed == seed and app.view.seed == seed
    app.handle_action("configure")
    assert app.config_overlay.seed_text == str(seed)


# --------------------------------------------------------------------------
# Isolamento do mapa oculto
# --------------------------------------------------------------------------

@pytest.mark.parametrize("window", JANELAS)
def test_painel_e_aviso_nao_dependem_do_mapa_real(window):
    app, _ = _fim(MatchConfig(6, 2, "cautelosa", seed=119), window)
    snap = app.snapshot
    alterado = replace(snap, world={**snap.world, "pits": [(5, 5)], "wumpus": [(4, 4)], "gold_pos": (3, 3)})
    a, b = pygame.Surface(window), pygame.Surface(window)
    renderer = Renderer()
    renderer.draw(a, snap, app.view)
    renderer.draw(b, alterado, app.view)
    assert pygame.image.tobytes(a, "RGB") == pygame.image.tobytes(b, "RGB")
