"""Testes da interface em modo headless (SDL dummy)."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame
import pytest

from src.ui.components import FontBook, render_text, wrap_limited
from src.ui.demo import DEMO_SCRIPT, DemoSimulation, MockWorld
from src.ui.renderer import (
    CARD_PAD, CARD_TITLE, HISTORY_MIN_LINES, MIN_WINDOW, Renderer, ViewOptions, WumpusApp,
    compute_layout, compute_panel_layout,
)
from src.ui.view_state import (
    AGENT_VISIBLE_KEYS, HIDDEN_WORLD_KEYS, KnowledgeCell, KnowledgeState, Snapshot, agent_observation,
    normalize_cell, normalize_knowledge, normalize_percepts,
)


@pytest.fixture(scope="module", autouse=True)
def pygame_session():
    pygame.init()
    pygame.display.set_mode((1, 1))
    yield
    pygame.quit()


def run_demo(size=4):
    sim = DemoSimulation(size=size)
    snaps = [sim.reset()]
    while not sim.finished:
        snaps.append(sim.step())
    return sim, snaps


# --------------------------------------------------------------------------
# Contrato de dados
# --------------------------------------------------------------------------

def test_normalize_cell_accepts_multiple_formats():
    assert normalize_cell("safe") == KnowledgeCell(KnowledgeState.SAFE)
    assert normalize_cell({"state": "POSSIBLE_PIT", "risk_score": 1.7}).risk_score == 1.0
    assert normalize_cell({"state": "POSSIBLE_WUMPUS", "risk": 0.4}).risk_score == 0.4
    assert normalize_cell(None) == KnowledgeCell()
    with pytest.raises(ValueError):
        normalize_cell("WUMPUS_HERE")


def test_normalize_knowledge_validates_shape():
    assert len(normalize_knowledge(None, 5)) == 5
    with pytest.raises(ValueError):
        normalize_knowledge([["UNKNOWN"] * 4] * 3, 4)


def test_empty_percepts_from_finished_world_become_false():
    assert normalize_percepts({}) == {k: False for k in ("breeze", "stench", "glitter", "bump", "scream")}


# --------------------------------------------------------------------------
# Demonstração
# --------------------------------------------------------------------------

@pytest.mark.parametrize("size", [4, 5, 8, 12])
def test_demo_collects_gold_and_returns_home(size):
    sim, snaps = run_demo(size)
    final = snaps[-1]
    assert final.status == "won" and final.world["has_gold"] and final.agent_pos == (0, 0)
    assert len(snaps) == len(DEMO_SCRIPT)
    assert any(s.last_action == "GRAB" for s in snaps)


def test_demo_percepts_match_mock_world():
    _, snaps = run_demo()
    by_pos = {s.agent_pos: s.percepts for s in snaps if s.status == "running"}
    assert by_pos[(0, 2)]["stench"]
    assert by_pos[(2, 2)]["glitter"] or any(s.percepts["glitter"] for s in snaps)
    assert not by_pos[(0, 0)]["breeze"]


def test_demo_script_never_marks_real_hazard_as_safe():
    _, snaps = run_demo()
    hazards = set(MockWorld.PITS) | set(MockWorld.WUMPUS)
    for snap in snaps:
        for (r, c) in hazards:
            assert snap.knowledge[r][c].state not in (KnowledgeState.SAFE, KnowledgeState.VISITED)


def test_demo_step_after_end_raises():
    sim, _ = run_demo()
    with pytest.raises(RuntimeError):
        sim.step()


# --------------------------------------------------------------------------
# Renderização
# --------------------------------------------------------------------------

@pytest.mark.parametrize("size", [4, 6, 10, 15])
@pytest.mark.parametrize("window", [(960, 640), (1280, 780), (1920, 1080)])
def test_board_fits_window(size, window):
    layout = compute_layout(*window, size)
    assert layout.board.right < layout.panel.left
    assert layout.board.bottom <= window[1]
    assert layout.cell * size == layout.board.width


@pytest.mark.parametrize("size", [4, 7, 15])
def test_render_every_demo_frame(size):
    _, snaps = run_demo(size)
    surface = pygame.Surface((1280, 780))
    renderer = Renderer()
    for debug in (False, True):
        for snap in snaps:
            renderer.draw(surface, snap, ViewOptions(debug=debug, observed={snap.agent_pos: dict(snap.percepts)}))


def _hidden_variant(snap: Snapshot, **world_overrides) -> Snapshot:
    world = dict(snap.world, **world_overrides)
    return Snapshot(world, snap.percepts, snap.knowledge, snap.step, snap.score,
                    snap.last_action, snap.reasoning, snap.status, snap.cause)


def test_hidden_world_is_not_rendered_without_debug():
    """Dois mundos com mesmo conhecimento e mapas reais diferentes devem gerar a mesma imagem."""
    base = DemoSimulation().reset()
    a = _hidden_variant(base, pits=[(2, 0), (3, 3)], wumpus=[(0, 3)], gold_pos=(2, 2))
    b = _hidden_variant(base, pits=[(1, 3)], wumpus=[(3, 1)], gold_pos=(3, 2))
    renderer = Renderer()

    def render(snap, debug):
        surface = pygame.Surface((1280, 780))
        renderer.draw(surface, snap, ViewOptions(debug=debug))
        return pygame.image.tobytes(surface, "RGB")

    assert render(a, debug=False) == render(b, debug=False)
    assert render(a, debug=True) != render(b, debug=True)


# --------------------------------------------------------------------------
# Controles
# --------------------------------------------------------------------------

def test_app_controls():
    app = WumpusApp(DemoSimulation())
    app.handle_action("step")
    assert app.snapshot.step == 1 and len(app.view.history) == 1

    app.handle_action("toggle_run")
    assert app.view.running
    for _ in range(200):
        app.update(0.1)
    assert app.finished and not app.view.running and app.snapshot.status == "won"
    assert not app.buttons[0].enabled

    app.handle_action("toggle_debug")
    assert app.view.debug
    app.handle_action("reset")
    assert app.snapshot.step == 0 and app.view.history == [] and app.view.trail == [(0, 0)]

    app.handle_action("faster")
    assert app.step_interval < 0.8
    app.handle_action("quit")
    assert not app.alive


def test_keyboard_and_button_events():
    app = WumpusApp(DemoSimulation())
    app.render(pygame.Surface((1280, 780)))  # posiciona os botões
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_n))
    assert app.snapshot.step == 1
    step_button = app.buttons[1]
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=step_button.rect.center))
    assert app.snapshot.step == 2
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_d))
    assert app.view.debug
    app.handle_event(pygame.event.Event(pygame.QUIT))
    assert not app.alive


def test_run_loop_exits_on_quit_event():
    app = WumpusApp(DemoSimulation())
    pygame.init()
    pygame.event.post(pygame.event.Event(pygame.QUIT))
    app.run(max_frames=120)
    assert not app.alive
    pygame.init()
    pygame.display.set_mode((1, 1))


# --------------------------------------------------------------------------
# Layout responsivo, painel compacto e legibilidade
# --------------------------------------------------------------------------

WINDOWS = [MIN_WINDOW, (1024, 700), (1280, 720), (1280, 780), (1366, 768), (1600, 900), (1920, 1080), (2560, 700)]


def _board_frame(layout):
    # Tabuleiro + moldura de depuração + rótulos de linha/coluna.
    frame = layout.board.inflate(12, 12)
    return frame.union(pygame.Rect(layout.board.x - 26, layout.board.y - 24, 26, 24))


@pytest.mark.parametrize("window", WINDOWS)
@pytest.mark.parametrize("size", [4, 5, 8, 10, 12, 15])
def test_layout_regions_do_not_overlap(window, size):
    screen = pygame.Rect((0, 0), window)
    layout = compute_layout(*window, size, legend_rows=2)
    regions = {"header": layout.header, "board": _board_frame(layout), "legend": layout.legend,
               "panel": layout.panel}
    for name, rect in regions.items():
        assert screen.contains(rect), name
    names = list(regions)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not regions[a].colliderect(regions[b]), (a, b)


@pytest.mark.parametrize("window", WINDOWS)
@pytest.mark.parametrize("wanted_lines", [1, 3, 5])
def test_panel_cards_fit_and_keep_history(window, wanted_lines):
    layout = compute_layout(*window, 4)
    pl = compute_panel_layout(layout.panel, layout.compact, wanted_lines)
    cards = [r for r in (pl.status, pl.percepts, pl.decision, pl.history, pl.controls) if r is not None]
    for card in cards:
        assert layout.panel.contains(card)
    for i, a in enumerate(cards):
        for b in cards[i + 1:]:
            assert not a.colliderect(b)
    history_lines = (pl.history.height - CARD_PAD - CARD_TITLE) // pl.history_line_h
    assert history_lines >= HISTORY_MIN_LINES
    assert pl.reasoning_lines >= 1


def test_small_window_uses_compact_panel_and_shows_history():
    app = WumpusApp(DemoSimulation())
    for _ in range(8):
        app.handle_action("step")
    app.render(pygame.Surface(MIN_WINDOW))
    assert app.renderer.layout.compact
    assert app.renderer.history_capacity >= HISTORY_MIN_LINES
    app.render(pygame.Surface((1280, 780)))
    assert not app.renderer.layout.compact


def test_legend_wraps_instead_of_truncating():
    renderer = Renderer()
    snap = DemoSimulation().reset()
    total = len(renderer._legend_items())
    for window, expected_rows in ((MIN_WINDOW, 2), ((1600, 900), 1)):
        renderer.draw(pygame.Surface(window), snap, ViewOptions())
        legend = renderer.layout.legend
        rows = renderer._legend_rows(legend.width)
        assert len(rows) == expected_rows
        assert sum(len(r) for r in rows) == total
        for row in rows:
            last_x, item = row[-1]
            assert last_x + item[4] <= legend.width
        assert legend.bottom <= window[1]


@pytest.mark.parametrize("size", range(4, 16))
def test_cells_remain_legible_at_minimum_window(size):
    layout = compute_layout(*MIN_WINDOW, size, legend_rows=2)
    assert layout.cell >= 28


def test_text_cache_keeps_font_alive_in_key():
    # Chavear por id(font) reaproveitaria imagens quando um id fosse reciclado após a coleta.
    from src.ui import components

    font = FontBook().get(23)
    render_text("chave", font, (1, 2, 3))
    assert any(key[0] is font and key[1] == "chave" for key in components._TEXT_CACHE)


def test_text_cache_never_mixes_fonts_of_different_sizes():
    heights = []
    for size in (10, 30, 60, 12, 48):
        font = FontBook().get(size, bold=True)  # FontBook descartado a cada iteração
        heights.append(render_text("W?", font, (255, 255, 255)).get_height())
    assert heights[0] < heights[1] < heights[2]
    assert heights[3] < heights[4]


@pytest.mark.parametrize("debug", [False, True])
def test_reused_renderer_matches_fresh_renderer_over_consecutive_frames(debug):
    """Caches e camadas reutilizadas não podem alterar a imagem de um frame para o outro.

    Cobre a regressão em que o tabuleiro ficava preto a partir do 2º frame com debug ligado.
    """
    app = WumpusApp(DemoSimulation(size=6))
    cached = Renderer()
    for window in [(1280, 780), MIN_WINDOW, (1600, 900)]:
        app.handle_action("reset")
        app.view.debug = debug
        while True:
            app.view.agent_progress = 1.0
            a, b = pygame.Surface(window), pygame.Surface(window)
            cached.draw(a, app.snapshot, app.view)
            cached.draw(a, app.snapshot, app.view)  # 2º frame idêntico com o mesmo renderer
            Renderer().draw(b, app.snapshot, app.view)
            assert pygame.image.tobytes(a, "RGB") == pygame.image.tobytes(b, "RGB"), (window, app.snapshot.step)
            if app.finished:
                break
            app.handle_action("step")


def test_wrap_limited_marks_cut_text():
    font = FontBook().get(14)
    lines = wrap_limited("palavra " * 60, font, 200, 2)
    assert len(lines) == 2 and lines[-1].endswith("…")
    assert wrap_limited("curto", font, 200, 3) == ["curto"]


# --------------------------------------------------------------------------
# Controles, rolagem do histórico e animação
# --------------------------------------------------------------------------

def test_history_scroll_by_wheel_keys_and_reset_on_new_step(monkeypatch):
    app = WumpusApp(DemoSimulation())
    for _ in range(10):
        app.handle_action("step")
    app.render(pygame.Surface(MIN_WINDOW))
    capacity = app.renderer.history_capacity
    total = len(app.view.history)
    assert total > capacity

    monkeypatch.setattr(pygame.mouse, "get_pos", lambda: app.renderer.panel_layout.history.center)
    app.handle_event(pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=-1))
    assert app.view.history_scroll == 1
    app.handle_event(pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=-50))
    assert app.view.history_scroll == total - capacity  # limitado ao fim da lista

    monkeypatch.setattr(pygame.mouse, "get_pos", lambda: (5, 5))
    app.handle_event(pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=1))
    assert app.view.history_scroll == total - capacity  # roda fora do cartão é ignorada

    app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_HOME, unicode=""))
    assert app.view.history_scroll == 0
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_PAGEDOWN, unicode=""))
    assert app.view.history_scroll > 0
    app.handle_action("step")
    assert app.view.history_scroll == 0


def test_speed_keys_work_by_character_on_any_keyboard_layout():
    app = WumpusApp(DemoSimulation())
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_UNKNOWN, unicode="+"))
    assert app.step_interval == pytest.approx(0.6)
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_UNKNOWN, unicode="-"))
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_UNKNOWN, unicode="-"))
    assert app.step_interval == pytest.approx(1.0)
    for _ in range(20):
        app.handle_action("faster")
    assert app.step_interval == pytest.approx(WumpusApp.MIN_INTERVAL)


def test_long_frame_does_not_skip_steps_or_animation():
    app = WumpusApp(DemoSimulation())
    app.handle_action("step")
    assert app.view.agent_progress == 0.0
    app.update(5.0)  # janela bloqueada por vários segundos (ex.: arrasto no Windows)
    assert app.view.agent_progress == pytest.approx(WumpusApp.MAX_FRAME_DT / WumpusApp.MOVE_DURATION)

    app.handle_action("toggle_run")
    app.update(5.0)
    app.update(5.0)
    assert app.snapshot.step == 2  # o 2º frame longo conta só MAX_FRAME_DT: sem rajada de passos


def test_disabled_buttons_ignore_clicks_after_game_end():
    app = WumpusApp(DemoSimulation())
    while not app.finished:
        app.handle_action("step")
    app.update(0.01)
    app.render(pygame.Surface((1280, 780)))
    steps = app.snapshot.step
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=app.buttons[1].rect.center))
    assert app.snapshot.step == steps
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=app.buttons[2].rect.center))
    assert app.snapshot.step == 0


def test_resize_below_minimum_is_clamped():
    app = WumpusApp(DemoSimulation())
    pygame.init()
    pygame.event.post(pygame.event.Event(pygame.VIDEORESIZE, w=500, h=300, size=(500, 300)))
    app.run(max_frames=3)
    assert app.renderer.layout.header.width == MIN_WINDOW[0] - 40
    pygame.init()
    pygame.display.set_mode((1, 1))


# --------------------------------------------------------------------------
# Separação entre mapa real e conhecimento do agente
# --------------------------------------------------------------------------

@pytest.mark.parametrize("size", [4, 9, 15])
def test_no_frame_reveals_hidden_world_without_debug(size, monkeypatch):
    _, snaps = run_demo(size)
    renderer = Renderer()

    def forbidden(*_args, **_kwargs):
        raise AssertionError("camada de depuração desenhada com debug desligado")

    monkeypatch.setattr(Renderer, "_draw_debug_layer", forbidden)
    surface_a, surface_b = pygame.Surface(MIN_WINDOW), pygame.Surface(MIN_WINDOW)
    for snap in snaps:
        alt = _hidden_variant(snap, pits=[(size - 1, 1)], wumpus=[(1, size - 1)], gold_pos=(size - 1, size - 1))
        view = ViewOptions(observed={snap.agent_pos: dict(snap.percepts)})
        renderer.draw(surface_a, snap, view)
        renderer.draw(surface_b, alt, view)
        assert pygame.image.tobytes(surface_a, "RGB") == pygame.image.tobytes(surface_b, "RGB")


def test_agent_observation_hides_real_map():
    world_state = MockWorld().get_state()
    world_state["future_secret"] = "nova chave do ambiente"
    obs = agent_observation(world_state, {"breeze": 1})
    assert HIDDEN_WORLD_KEYS.isdisjoint(obs)
    assert "future_secret" not in obs  # lista de permissão, não de bloqueio
    assert set(obs) == set(AGENT_VISIBLE_KEYS) | {"percepts"}
    assert obs["percepts"]["breeze"] is True and obs["percepts"]["scream"] is False
    with pytest.raises(TypeError):
        obs["pits"] = []


def test_snapshot_world_is_read_only():
    snap = DemoSimulation().reset()
    with pytest.raises(TypeError):
        snap.world["pits"] = []
    with pytest.raises(TypeError):
        snap.percepts["breeze"] = True


# --------------------------------------------------------------------------
# Revisão final: legibilidade do risco e novos desfechos
# --------------------------------------------------------------------------

def test_risk_shown_only_for_possible_hazards():
    from src.ui.renderer import risk_display
    assert risk_display(KnowledgeCell(KnowledgeState.UNKNOWN, 0.15)) == (None, False)
    assert risk_display(KnowledgeCell(KnowledgeState.SAFE, 0.0)) == (None, False)
    assert risk_display(KnowledgeCell(KnowledgeState.VISITED, 0.0)) == (None, False)
    assert risk_display(KnowledgeCell(KnowledgeState.POSSIBLE_PIT, 0.6)) == (0.6, False)
    assert risk_display(KnowledgeCell(KnowledgeState.POSSIBLE_WUMPUS, 1.0)) == (1.0, True)
    assert risk_display(KnowledgeCell(KnowledgeState.POSSIBLE_PIT, None)) == (None, False)


@pytest.mark.parametrize("status,label", [("timeout", "Limite de passos"), ("gave_up", "Desistência"),
                                          ("dead", "Derrota"), ("won", "Vitória")])
def test_extra_outcomes_render_with_label_and_banner(status, label):
    from dataclasses import replace
    from src.ui.renderer import END_BANNERS, status_text
    snap = replace(DemoSimulation().reset(), status=status)
    assert status_text(snap, running=False)[0] == label
    assert status in END_BANNERS
    Renderer().draw(pygame.Surface(MIN_WINDOW), snap, ViewOptions())


def test_end_banner_does_not_cover_board_center():
    from dataclasses import replace
    snap = replace(DemoSimulation().reset(), status="timeout")
    plain, ended = pygame.Surface((1280, 780)), pygame.Surface((1280, 780))
    renderer = Renderer()
    renderer.draw(plain, DemoSimulation().reset(), ViewOptions())
    renderer.draw(ended, snap, ViewOptions())
    center = renderer.layout.board.center
    assert plain.get_at(center) == ended.get_at(center)
