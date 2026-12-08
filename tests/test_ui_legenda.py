"""Legenda do tabuleiro: conteúdo fiel ao código, layout nas resoluções suportadas e controles."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from dataclasses import replace

import pygame
import pytest

from src.environment.entities import Gold, Pit, Wumpus
from src.environment.world import World
from src.main import criar_fonte
from src.ui.components import FontBook
from src.ui.legend import COMPACT_ITEMS, LINK_LABEL, SECTIONS, LegendOverlay, legend_texts
from src.ui.match_config import MatchConfig
from src.ui.renderer import MIN_WINDOW, Renderer, WumpusApp, content_area

JANELAS = [MIN_WINDOW, (1024, 700), (1366, 768), (1920, 1080), (2560, 700)]


@pytest.fixture(scope="module", autouse=True)
def pygame_session():
    pygame.init()
    pygame.display.set_mode((1, 1))
    yield
    pygame.quit()


def app_real(window=(1366, 768), config=MatchConfig(6, 2, "cautelosa", seed=119)):
    app = WumpusApp(criar_fonte(config), config=config, source_factory=criar_fonte)
    surface = pygame.Surface(window)
    app.update(0)
    app.render(surface)
    return app, surface


def key(app, k, char=""):
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=k, unicode=char))


def click(app, pos):
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pos))


# --------------------------------------------------------------------------
# Conteúdo
# --------------------------------------------------------------------------

def test_legenda_cobre_estados_elementos_e_percepcoes():
    nomes = {name for _, items in SECTIONS for _, name, _ in items}
    for esperado in ("? Desconhecida", "Visitada", "Segura (marca de visto)", "W? Possível Wumpus",
                     "W! Wumpus confirmado", "P? Possível poço", "P! Poço confirmado", "Explorador",
                     "Monstro desenhado", "Silhueta escura", "Pepita dourada", "Linha de percurso",
                     "Destaque luminoso", "Brisa", "Fedor", "Brilho", "Colisão", "Grito"):
        assert esperado in nomes
    assert [title for title, _ in SECTIONS] == ["Conhecimento do agente", "Elementos visuais", "Percepções"]


def test_todos_os_caracteres_da_legenda_existem_na_fonte():
    # Evita símbolos que a fonte do sistema não desenha (ex.: "✓" virava um quadrado vazio).
    fonts = FontBook()
    for texto in legend_texts():
        for fonte in (fonts.get(11), fonts.get(12), fonts.get(13), fonts.get(13, bold=True)):
            assert None not in fonte.metrics(texto), texto


def _mundo(pits=(), wumpus=(), ouro=(3, 3)):
    mundo = World(size=4, seed=0)
    mundo.pits = [Pit(p) for p in pits]
    mundo.wumpus = [Wumpus(w) for w in wumpus]
    mundo.gold = Gold(ouro)
    return mundo


def test_brisa_e_fedor_vem_das_celulas_vizinhas_ortogonais():
    assert _mundo(pits=[(0, 1)]).get_percepts()["breeze"]
    assert not _mundo(pits=[(1, 1)]).get_percepts()["breeze"]      # diagonal não conta
    assert _mundo(wumpus=[(1, 0)]).get_percepts()["stench"]
    assert not _mundo(wumpus=[(1, 1)]).get_percepts()["stench"]


def test_fedor_so_de_wumpus_vivo_e_grito_quando_a_flecha_mata():
    mundo = _mundo(wumpus=[(0, 1)])
    percepcoes, _, _ = mundo.step("SHOOT_RIGHT")
    assert percepcoes["scream"] and not percepcoes["stench"]   # morto não fede


def test_brilho_na_celula_atual_e_colisao_sem_sair_do_lugar():
    assert _mundo(ouro=(0, 0)).get_percepts()["glitter"]
    assert not _mundo(ouro=(0, 1)).get_percepts()["glitter"]
    mundo = _mundo()
    percepcoes, _, _ = mundo.step("MOVE_UP")
    assert percepcoes["bump"] and mundo.agent.pos == (0, 0)


def test_estados_da_legenda_correspondem_aos_rotulos_do_tabuleiro():
    from src.ui.renderer import CONFIRMED_RISK, risk_display
    from src.ui.view_state import KnowledgeCell, KnowledgeState
    assert risk_display(KnowledgeCell(KnowledgeState.POSSIBLE_WUMPUS, 1.0)) == (1.0, True)        # W!
    assert risk_display(KnowledgeCell(KnowledgeState.POSSIBLE_WUMPUS, 0.6)) == (0.6, False)       # W? com %
    assert CONFIRMED_RISK > 0.95


# --------------------------------------------------------------------------
# Legenda compacta
# --------------------------------------------------------------------------

@pytest.mark.parametrize("window", JANELAS)
def test_legenda_compacta_cabe_sem_cortes_e_sem_tomar_o_tabuleiro(window):
    app, _ = app_real(window)
    r = app.renderer
    linhas = r._legend_rows(r.layout.legend.width)
    assert 1 <= len(linhas) <= 2
    assert sum(len(linha) for linha in linhas) == len(COMPACT_ITEMS) + 1
    for linha in linhas:
        x, item = linha[-1]
        assert x + item[4] <= r.layout.legend.width
    assert r.layout.legend.bottom <= window[1]
    assert window[1] - r.layout.legend.bottom >= 0 and r.layout.cell >= 40
    assert r.layout.legend.contains(r.legend_link_rect.inflate(-8, -8))
    assert r.history_capacity >= 3


def test_link_e_tecla_l_abrem_a_legenda_completa():
    app, surface = app_real()
    click(app, app.renderer.legend_link_rect.center)
    assert app.legend_overlay is not None
    key(app, pygame.K_l, "l")
    assert app.legend_overlay is None
    key(app, pygame.K_l, "l")
    assert app.legend_overlay is not None


def test_legenda_pausa_bloqueia_controles_e_esc_so_fecha_o_painel():
    app, surface = app_real()
    app.handle_action("toggle_run")
    key(app, pygame.K_l, "l")
    assert app.legend_overlay is not None and not app.view.running
    passo = app.snapshot.step
    for k in (pygame.K_n, pygame.K_SPACE, pygame.K_r):
        key(app, k)
    for _ in range(20):
        app.update(0.1)
    assert app.snapshot.step == passo and not app.view.running
    app.update(0)
    assert not any(b.enabled for b in app.buttons)
    key(app, pygame.K_ESCAPE)
    assert app.legend_overlay is None and app.alive


def test_clique_fora_ou_no_botao_fecha_a_legenda():
    app, surface = app_real()
    key(app, pygame.K_l, "l")
    app.render(surface)
    click(app, app.legend_overlay.card.center)  # clique dentro do cartão não fecha
    assert app.legend_overlay is not None
    click(app, app.legend_overlay.close_rect.center)
    assert app.legend_overlay is None
    key(app, pygame.K_l, "l")
    app.render(surface)
    click(app, (app.legend_overlay.card.right + 5, app.legend_overlay.card.bottom + 5))
    assert app.legend_overlay is None


def test_legenda_e_configuracao_nao_ficam_abertas_juntas():
    app, surface = app_real()
    key(app, pygame.K_l, "l")
    app.handle_action("configure")
    assert app.legend_overlay is None and app.config_overlay is not None
    app.handle_action("toggle_legend")
    assert app.legend_overlay is None


# --------------------------------------------------------------------------
# Legenda completa: layout
# --------------------------------------------------------------------------

@pytest.mark.parametrize("window", JANELAS)
def test_legenda_completa_sem_textos_cortados_ou_sobrepostos(window):
    app, surface = app_real(window)
    key(app, pygame.K_l, "l")
    app.render(surface)
    legenda = app.legend_overlay
    area = content_area(app.renderer.layout)
    assert not legenda.overflow
    assert area.contains(legenda.card) and not legenda.card.colliderect(app.renderer.layout.panel)
    assert all(legenda.card.contains(r) for r in legenda.text_rects)
    tinta = [r.inflate(0, -r.height * 0.3) for r in legenda.text_rects]
    assert not any(a.colliderect(b) for i, a in enumerate(tinta) for b in tinta[i + 1:])
    assert not legenda.close_rect.collidelist(tinta[1:]) != -1


@pytest.mark.parametrize("window,colunas", [(MIN_WINDOW, 2), ((1366, 768), 3)])
def test_legenda_completa_usa_colunas_conforme_a_largura(window, colunas):
    app, surface = app_real(window)
    key(app, pygame.K_l, "l")
    app.render(surface)
    assert app.legend_overlay.wide == (colunas == 3)


@pytest.mark.parametrize("window", [MIN_WINDOW, (1366, 768)])
def test_legenda_nao_depende_do_mapa_real(window):
    app, _ = app_real(window)
    key(app, pygame.K_l, "l")
    snap = app.snapshot
    alterado = replace(snap, world={**snap.world, "pits": [(5, 5)], "wumpus": [(4, 4)], "gold_pos": (3, 3)})
    a, b = pygame.Surface(window), pygame.Surface(window)
    for s in (snap, alterado):
        destino = a if s is snap else b
        layout = app.renderer.draw(destino, s, app.view)
        app.legend_overlay.draw(destino, content_area(layout), (-1, -1), app.view.time)
    assert pygame.image.tobytes(a, "RGB") == pygame.image.tobytes(b, "RGB")


def test_legenda_aberta_no_modo_demonstracao():
    from src.ui.demo import DemoSimulation
    app = WumpusApp(DemoSimulation())
    key(app, pygame.K_l, "l")
    surface = pygame.Surface(MIN_WINDOW)
    app.update(0)
    app.render(surface)
    assert app.legend_overlay is not None and not app.legend_overlay.overflow


def test_rotulo_do_atalho():
    assert LINK_LABEL.endswith("L")
    assert isinstance(LegendOverlay().handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_a)), type(None))
    assert Renderer().legend_link_rect.width == 0
