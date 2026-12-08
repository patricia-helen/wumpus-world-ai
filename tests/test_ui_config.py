"""Configuração da partida pela interface: modelo, painel, aplicação e compatibilidade."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame
import pytest

from src.agent.agente_hibrido import AgenteHibridoWumpus
from src.agent.estrategia_cautelosa import AgenteCauteloso
from src.main import LIMITE_PASSOS_PADRAO, SimulacaoReal, criar_fonte, main
from src.ui.demo import DemoSimulation
from src.ui.match_config import ConfigOverlay, MatchConfig, option_rects
from src.ui.renderer import MIN_WINDOW, Renderer, WumpusApp, content_area
from src.ui.view_state import HIDDEN_WORLD_KEYS


@pytest.fixture(scope="module", autouse=True)
def pygame_session():
    pygame.init()
    pygame.display.set_mode((1, 1))
    yield
    pygame.quit()


def real_app(config=MatchConfig(seed=0), window=(1280, 780)):
    app = WumpusApp(criar_fonte(config), step_interval=config.interval, config=config, source_factory=criar_fonte)
    surface = pygame.Surface(window)
    app.update(0)
    app.render(surface)
    return app, surface


def open_overlay(app, surface):
    app.handle_action("configure")
    app.update(0)
    app.render(surface)  # posiciona as áreas clicáveis do painel
    return app.config_overlay


def click(app, rect):
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=rect.center))


def choose(app, surface, kind, value):
    rect = next(r for r, v in option_rects(app.config_overlay, kind) if v == value)
    click(app, rect)
    app.render(surface)


def key(app, k, char=""):
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=k, unicode=char))


# --------------------------------------------------------------------------
# Modelo e validação
# --------------------------------------------------------------------------

def test_configuracao_padrao_e_valida_e_preserva_a_estrategia_original():
    config = MatchConfig().validate()
    assert (config.size, config.wumpus, config.strategy, config.seed) == (4, 1, "original", None)


@pytest.mark.parametrize("kwargs", [
    {"size": 3}, {"wumpus": -1}, {"strategy": "ousada"}, {"interval": 0.1}, {"interval": 2.5},
    {"seed": -1}, {"seed": 10 ** 9},
])
def test_configuracao_invalida_e_recusada(kwargs):
    with pytest.raises(ValueError):
        MatchConfig(**kwargs).validate()


def test_semente_aceita_apenas_digitos_e_tem_limite():
    overlay = ConfigOverlay(MatchConfig())
    for char in "12a3-é٣4567890123":
        overlay.type_seed(char)
    assert overlay.seed_text == "123456789"
    assert overlay.draft().seed == 123456789


def test_sortear_e_limpar_semente():
    overlay = ConfigOverlay(MatchConfig(seed=5))
    overlay.select("seed_random")
    assert overlay.seed_text.isdigit() and overlay.seed_text != ""
    overlay.select("seed_clear")
    assert overlay.draft().seed is None


def test_velocidade_fica_dentro_dos_limites():
    overlay = ConfigOverlay(MatchConfig(interval=0.6))
    for _ in range(20):
        overlay.select("speed", -1)
    assert overlay.draft().interval == 0.2
    for _ in range(20):
        overlay.select("speed", 1)
    assert overlay.draft().interval == 2.0


def test_valores_da_linha_de_comando_fora_das_opcoes_continuam_selecionaveis():
    overlay = ConfigOverlay(MatchConfig(size=10, wumpus=3, interval=5.0))
    assert overlay.size_options == (4, 6, 8, 10) and overlay.wumpus_options == (1, 2, 3)
    assert overlay.draft().interval == 2.0  # intervalo da CLI fora da faixa é ajustado no rascunho


# --------------------------------------------------------------------------
# Seleção pelos controles do painel
# --------------------------------------------------------------------------

@pytest.mark.parametrize("size", [4, 6, 8])
def test_selecao_de_tamanho(size):
    app, surface = real_app()
    open_overlay(app, surface)
    choose(app, surface, "size", size)
    key(app, pygame.K_RETURN)
    assert app.config_overlay is None
    assert app.snapshot.size == size and app.source.mundo.size == size
    assert app.source.agente.kb.tamanho == size


@pytest.mark.parametrize("wumpus", [1, 2])
def test_selecao_de_quantidade_de_wumpus(wumpus):
    app, surface = real_app()
    open_overlay(app, surface)
    choose(app, surface, "size", 6)
    choose(app, surface, "wumpus", wumpus)
    click(app, option_rects(app.config_overlay, "apply")[0][0])
    assert len(app.source.mundo.wumpus) == wumpus
    assert (f"{wumpus} Wumpus", ) == tuple(t for t, _ in app.view.match_tags if "Wumpus" in t)


def test_alternancia_entre_estrategias_reinicia_agente_conhecimento_e_ambiente():
    app, surface = real_app(MatchConfig(size=4, seed=2))
    for _ in range(15):
        app.handle_action("step")
    agente_antigo, mundo_antigo = app.source.agente, app.source.mundo

    open_overlay(app, surface)
    choose(app, surface, "strategy", "cautelosa")
    key(app, pygame.K_RETURN)
    assert isinstance(app.source.agente, AgenteCauteloso)
    assert app.source.agente is not agente_antigo and app.source.mundo is not mundo_antigo
    assert app.snapshot.step == 0 and app.view.history == [] and app.view.trail == [(0, 0)]
    assert app.source.agente.kb.celulas[(0, 0)].segura is True
    assert not any(f.visitada for f in app.source.agente.kb.celulas.values())
    assert app.source.agente.detector_ciclos.total == 0
    assert "cautelosa" in app.view.source_label

    open_overlay(app, surface)
    choose(app, surface, "strategy", "original")
    key(app, pygame.K_RETURN)
    assert type(app.source.agente) is AgenteHibridoWumpus
    assert "original" in app.view.source_label


def test_mesma_semente_reproduz_o_cenario():
    app, surface = real_app(MatchConfig(size=6, wumpus=2, seed=9))
    for _ in range(30):
        app.handle_action("step")
    trajeto = [s.agent_pos for s in app.timeline]
    open_overlay(app, surface)
    key(app, pygame.K_RETURN)  # mesma configuração
    for _ in range(30):
        app.handle_action("step")
    assert [s.agent_pos for s in app.timeline] == trajeto
    assert ("semente 9" in [t for t, _ in app.view.match_tags])


def test_configuracao_so_vale_na_nova_partida_e_cancelar_nao_altera_nada():
    app, surface = real_app(MatchConfig(size=4, seed=1))
    app.handle_action("toggle_run")
    fonte, passo = app.source, app.snapshot.step
    open_overlay(app, surface)
    assert not app.view.running  # a partida é pausada ao abrir a configuração
    choose(app, surface, "size", 8)
    choose(app, surface, "strategy", "cautelosa")
    for _ in range(10):
        app.update(1.0)  # o tempo passa, mas a partida não avança nem muda
    assert app.source is fonte and app.snapshot.step == passo and app.snapshot.size == 4
    key(app, pygame.K_ESCAPE)
    assert app.alive and app.config_overlay is None  # Esc fecha o painel, não a aplicação
    assert app.source is fonte and app.config.size == 4 and app.config.strategy == "original"


def test_controles_da_partida_ficam_inativos_com_o_painel_aberto():
    app, surface = real_app()
    open_overlay(app, surface)
    for k in (pygame.K_n, pygame.K_SPACE, pygame.K_r, pygame.K_d, pygame.K_q):
        key(app, k)
    assert app.snapshot.step == 0 and not app.view.running and not app.view.debug and app.alive
    assert not any(button.enabled for button in app.buttons)
    key(app, pygame.K_ESCAPE)
    app.update(0)
    assert all(b.enabled for b in app.buttons)


def test_velocidade_escolhida_e_aplicada_na_nova_partida():
    app, surface = real_app(MatchConfig(interval=1.0))
    open_overlay(app, surface)
    for _ in range(2):
        click(app, next(r for r, v in option_rects(app.config_overlay, "speed") if v == -1))
        app.render(surface)
    key(app, pygame.K_RETURN)
    assert app.step_interval == pytest.approx(0.6) and app.view.step_interval == pytest.approx(0.6)


def test_semente_digitada_no_painel():
    app, surface = real_app(MatchConfig(seed=None))
    overlay = open_overlay(app, surface)
    assert overlay.seed_text == str(app.source.current_seed)  # abre com a semente em exibição
    key(app, pygame.K_DELETE)
    for char in "42":
        key(app, getattr(pygame, f"K_{char}"), char)
    key(app, pygame.K_BACKSPACE)
    key(app, pygame.K_7, "7")
    key(app, pygame.K_KP_ENTER)
    assert app.config.seed == 47 and app.source.current_seed == 47


def test_erro_ao_criar_o_mundo_mantem_a_partida_atual():
    def fabrica(config):
        raise ValueError("Grid pequeno demais para os perigos escolhidos.")

    config = MatchConfig(seed=0)
    app = WumpusApp(criar_fonte(config), config=config, source_factory=fabrica)
    surface = pygame.Surface(MIN_WINDOW)
    fonte = app.source
    open_overlay(app, surface)
    key(app, pygame.K_RETURN)
    assert app.source is fonte and app.config_overlay is not None
    assert "pequeno demais" in app.config_overlay.error
    app.render(surface)  # a mensagem de erro é desenhada sem falhar


def test_quatro_por_quatro_com_dois_wumpus_e_um_mundo_valido():
    sim = criar_fonte(MatchConfig(size=4, wumpus=2, seed=3))
    sim.reset()
    for _ in range(LIMITE_PASSOS_PADRAO + 1):
        if sim.finished:
            break
        sim.step()
    assert sim.finished


# --------------------------------------------------------------------------
# Modo demonstração e linha de comando
# --------------------------------------------------------------------------

def test_modo_demonstracao_preservado_sem_configuracao():
    app = WumpusApp(DemoSimulation())
    surface = pygame.Surface(MIN_WINDOW)
    app.update(0)
    app.render(surface)
    configure = next(b for b in app.buttons if b.action == "configure")
    assert not configure.enabled and not app.can_configure
    key(app, pygame.K_c)
    assert app.config_overlay is None
    for _ in range(40):
        app.handle_action("step")
    assert app.snapshot.status == "won" and app.view.match_tags == []


def _capturar_app(monkeypatch):
    chamadas = []

    class AppFalso:
        def __init__(self, fonte, step_interval=0.8, config=None, source_factory=None):
            chamadas.append({"fonte": fonte, "intervalo": step_interval, "config": config,
                             "fabrica": source_factory})

        def run(self):
            return None

    monkeypatch.setattr("src.main.WumpusApp", AppFalso)
    return chamadas


def test_argumentos_da_linha_de_comando_continuam_compativeis(monkeypatch):
    chamadas = _capturar_app(monkeypatch)
    assert main(["--size", "6", "--wumpus", "2", "--seed", "9", "--interval", "0.4",
                 "--max-steps", "80", "--estrategia", "cautelosa"]) == 0
    c = chamadas[-1]
    assert isinstance(c["fonte"], SimulacaoReal) and c["fonte"].max_passos == 80
    assert c["config"] == MatchConfig(size=6, wumpus=2, strategy="cautelosa", interval=0.4, seed=9)
    nova = c["fabrica"](MatchConfig(size=8, wumpus=1, strategy="original", seed=1))
    assert nova.max_passos == 80 and nova.tamanho == 8 and type(nova.agente) is AgenteHibridoWumpus

    assert main([]) == 0  # padrão: 4x4, 1 Wumpus, estratégia original
    assert chamadas[-1]["config"] == MatchConfig(size=4, wumpus=1, strategy="original", interval=0.6, seed=None)

    assert main(["--demo", "--size", "5"]) == 0
    assert isinstance(chamadas[-1]["fonte"], DemoSimulation) and chamadas[-1]["fabrica"] is None
    with pytest.raises(SystemExit):
        main(["--size", "3"])


# --------------------------------------------------------------------------
# Layout em diferentes resoluções
# --------------------------------------------------------------------------

@pytest.mark.parametrize("window", [MIN_WINDOW, (1024, 700), (1280, 780), (1366, 768), (1920, 1080), (2560, 700)])
@pytest.mark.parametrize("size", [4, 8, 15])
def test_painel_de_configuracao_cabe_na_area_do_tabuleiro(window, size):
    app, surface = real_app(MatchConfig(size=size, wumpus=2, strategy="cautelosa", seed=1), window)
    overlay = open_overlay(app, surface)
    area = content_area(app.renderer.layout)
    assert area.contains(overlay.card)
    assert not overlay.card.colliderect(app.renderer.layout.panel)
    for rect, _, _ in overlay._hits:
        assert overlay.card.contains(rect)
    hits = [r for r, _, _ in overlay._hits]
    for i, a in enumerate(hits):  # nenhuma área clicável sobreposta a outra
        assert all(not a.colliderect(b) for b in hits[i + 1:])


@pytest.mark.parametrize("window", [MIN_WINDOW, (1280, 720), (1920, 1080)])
def test_seis_botoes_sem_sobrepor_o_historico(window):
    app, surface = real_app(window=window)
    pl = app.renderer.panel_layout
    assert pl.history.bottom <= pl.controls.top
    assert app.renderer.history_capacity >= 3
    rects = [b.rect for b in app.buttons]
    assert all(pl.controls.contains(r) for r in rects)
    assert all(not a.colliderect(b) for i, a in enumerate(rects) for b in rects[i + 1:])
    assert pygame.Rect((0, 0), window).contains(pl.controls)


@pytest.mark.parametrize("window", [MIN_WINDOW, (1280, 780)])
@pytest.mark.parametrize("debug", [False, True])
def test_etiquetas_do_cabecalho_nao_sobrepoem_as_pilulas(window, debug, monkeypatch):
    import src.ui.renderer as renderer_mod

    app, surface = real_app(MatchConfig(size=6, wumpus=2, strategy="cautelosa", seed=123456789), window)
    if debug:
        app.handle_action("toggle_debug")
    pilulas = []
    original = renderer_mod.draw_pill

    def espiar(surface, text, *args, **kwargs):
        rect = original(surface, text, *args, **kwargs)
        pilulas.append((text, rect))
        return rect

    monkeypatch.setattr(renderer_mod, "draw_pill", espiar)
    app.render(surface)
    tags = {text for text, _ in app.view.match_tags}
    header = [(t, r) for t, r in pilulas if r.bottom <= app.renderer.layout.header.bottom + 4]
    for i, (_, a) in enumerate(header):
        assert all(not a.colliderect(b) for _, b in header[i + 1:])
    desenhadas = [t for t, _ in header if t in tags]
    assert desenhadas[:1] == ["6 × 6"]  # a ordem é preservada; só as últimas são omitidas
    if window == (1280, 780) and not debug:
        assert desenhadas == ["6 × 6", "2 Wumpus", "semente 123456789"]


def test_clique_no_botao_configurar_abre_o_painel():
    app, surface = real_app()
    configure = next(b for b in app.buttons if b.action == "configure")
    click(app, configure.rect)
    assert app.config_overlay is not None


# --------------------------------------------------------------------------
# Isolamento do mapa real
# --------------------------------------------------------------------------

def test_nova_partida_configurada_continua_usando_observacao_filtrada():
    app, surface = real_app()
    open_overlay(app, surface)
    choose(app, surface, "size", 6)
    choose(app, surface, "wumpus", 2)
    choose(app, surface, "strategy", "cautelosa")
    key(app, pygame.K_RETURN)
    vistas = []
    original = app.source.agente.agir
    app.source.agente.agir = lambda obs: (vistas.append(obs), original(obs))[1]
    for _ in range(40):
        app.handle_action("step")
    assert vistas and all(HIDDEN_WORLD_KEYS.isdisjoint(obs) for obs in vistas)


def test_painel_aberto_nao_revela_o_mapa_real(monkeypatch):
    def proibido(*_args, **_kwargs):
        raise AssertionError("camada de depuração desenhada com debug desligado")

    monkeypatch.setattr(Renderer, "_draw_debug_layer", proibido)
    app, surface = real_app(MatchConfig(size=6, wumpus=2, seed=4), MIN_WINDOW)
    open_overlay(app, surface)
    for _ in range(3):
        app.update(0.1)
        app.render(surface)
