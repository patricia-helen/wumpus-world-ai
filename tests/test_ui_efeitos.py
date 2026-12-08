"""Efeitos visuais e desenhos do mapa mental: isolamento do mapa oculto, gatilhos e desempenho."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import time
from dataclasses import replace

import pygame
import pytest

import src.ui.renderer as renderer_mod
from src.main import SimulacaoReal, criar_fonte
from src.ui.demo import DemoSimulation
from src.ui.effects import (
    DURATIONS, MAX_EFFECTS, Effect, PendingScream, derive_effects, make_effect, prune,
)
from src.ui.match_config import MatchConfig
from src.ui.renderer import MIN_WINDOW, Renderer, ViewOptions, WumpusApp
from src.ui.view_state import KnowledgeCell, KnowledgeState, Snapshot

JANELAS = [MIN_WINDOW, (1366, 768)]
CENARIOS = [MatchConfig(4, 1, "original", seed=0), MatchConfig(4, 1, "cautelosa", seed=6),
            MatchConfig(6, 2, "cautelosa", seed=119)]


@pytest.fixture(scope="module", autouse=True)
def pygame_session():
    pygame.init()
    pygame.display.set_mode((1, 1))
    yield
    pygame.quit()


def ocultar_diferente(snap: Snapshot) -> Snapshot:
    """Mesmo snapshot com outro mapa real: nada visível no modo normal pode mudar."""
    n = snap.size
    return replace(snap, world={**snap.world, "pits": [(n - 1, n - 1), (1, n - 1)], "wumpus": [(n - 1, 0), (2, 2)],
                                "gold_pos": (0, n - 1)})


def snapshots(config, limite=250):
    sim = criar_fonte(config)
    snaps = [sim.reset()]
    while not sim.finished and len(snaps) <= limite:
        snaps.append(sim.step())
    return snaps


def com_conhecimento(snap: Snapshot, celulas) -> Snapshot:
    grade = [list(linha) for linha in snap.knowledge]
    for (r, c), cell in celulas.items():
        grade[r][c] = cell
    return replace(snap, knowledge=tuple(tuple(linha) for linha in grade))


W_CONFIRMADO = KnowledgeCell(KnowledgeState.POSSIBLE_WUMPUS, 1.0)
W_SUSPEITO = KnowledgeCell(KnowledgeState.POSSIBLE_WUMPUS, 0.6)


# --------------------------------------------------------------------------
# Isolamento: efeitos e desenhos não dependem do mapa real
# --------------------------------------------------------------------------

@pytest.mark.parametrize("config", CENARIOS)
def test_efeitos_derivados_nao_dependem_do_mapa_real(config):
    snaps = snapshots(config)
    pend_a = pend_b = None
    for i in range(1, len(snaps)):
        a, pend_a = derive_effects(snaps[i - 1], snaps[i], float(i), pend_a)
        b, pend_b = derive_effects(ocultar_diferente(snaps[i - 1]), ocultar_diferente(snaps[i]), float(i), pend_b)
        assert a == b


@pytest.mark.parametrize("window", JANELAS)
@pytest.mark.parametrize("config", CENARIOS)
def test_nenhum_quadro_animado_revela_o_mapa_real(window, config):
    app = WumpusApp(criar_fonte(config), config=config, source_factory=criar_fonte)
    a, b = pygame.Surface(window), pygame.Surface(window)
    renderer = Renderer()
    for _ in range(80):
        if app.finished:
            break
        app.handle_action("step")
        for dt in (0.05, 0.1, 0.15):  # quadros durante os efeitos (flecha, grito, ouro, entrada)
            app.update(dt)
            renderer.draw(a, app.snapshot, app.view)
            renderer.draw(b, ocultar_diferente(app.snapshot), app.view)
            assert pygame.image.tobytes(a, "RGB") == pygame.image.tobytes(b, "RGB")


def _registrar_desenhos(monkeypatch):
    chamadas = []
    for nome in ("draw_wumpus", "draw_wumpus_suspect", "draw_gold"):
        original = getattr(renderer_mod, nome)

        def espiao(surface, center, radius, *args, _nome=nome, _orig=original, **kwargs):
            chamadas.append((_nome, center))
            return _orig(surface, center, radius, *args, **kwargs)

        monkeypatch.setattr(renderer_mod, nome, espiao)
    return chamadas


def _celula_de(renderer, ponto):
    board, cell = renderer.layout.board, renderer.layout.cell
    return (int((ponto[1] - board.y) // cell), int((ponto[0] - board.x) // cell))


def test_wumpus_desconhecido_nao_aparece_e_conhecimento_define_o_desenho(monkeypatch):
    base = DemoSimulation(size=6).reset()
    snap = com_conhecimento(base, {(2, 3): W_CONFIRMADO, (4, 1): W_SUSPEITO})
    # Mapa real com Wumpus em células que o agente desconhece: nada deve ser desenhado nelas.
    snap = replace(snap, world={**snap.world, "wumpus": [(5, 5), (0, 4)]})
    chamadas = _registrar_desenhos(monkeypatch)
    renderer = Renderer()
    renderer.draw(pygame.Surface((1366, 768)), snap, ViewOptions())
    desenhos = {(nome, _celula_de(renderer, centro)) for nome, centro in chamadas}
    assert ("draw_wumpus", (2, 3)) in desenhos
    assert ("draw_wumpus_suspect", (4, 1)) in desenhos
    assert not any(celula in {(5, 5), (0, 4)} for _, celula in desenhos)
    assert sum(nome == "draw_wumpus" for nome, _ in chamadas) == 1


def test_modo_depuracao_continua_mostrando_o_mapa_real(monkeypatch):
    base = DemoSimulation(size=6).reset()
    snap = replace(base, world={**base.world, "wumpus": [(5, 5)]})
    chamadas = _registrar_desenhos(monkeypatch)
    Renderer().draw(pygame.Surface((1366, 768)), snap, ViewOptions(debug=True))
    assert any(nome == "draw_wumpus" for nome, _ in chamadas)


def test_ouro_so_aparece_onde_o_agente_sentiu_brilho(monkeypatch):
    base = DemoSimulation(size=6).reset()
    snap = replace(base, world={**base.world, "gold_pos": (5, 0)})
    chamadas = _registrar_desenhos(monkeypatch)
    renderer = Renderer()
    renderer.draw(pygame.Surface((1366, 768)), snap, ViewOptions())
    assert not any(nome == "draw_gold" for nome, _ in chamadas)
    chamadas.clear()
    renderer.draw(pygame.Surface((1366, 768)), snap, ViewOptions(observed={(3, 4): {"glitter": True}}))
    assert [_celula_de(renderer, c) for n, c in chamadas if n == "draw_gold"] == [(3, 4)]
    chamadas.clear()
    com_ouro = replace(snap, world={**snap.world, "has_gold": True})
    renderer.draw(pygame.Surface((1366, 768)), com_ouro, ViewOptions(observed={(3, 4): {"glitter": True}}))
    assert not any(n == "draw_gold" and _celula_de(renderer, c) == (3, 4) for n, c in chamadas)


# --------------------------------------------------------------------------
# Gatilhos dos efeitos
# --------------------------------------------------------------------------

def _par(acao, **mudancas):
    antes = DemoSimulation(size=6).reset()
    depois = replace(antes, last_action=acao, **mudancas)
    return antes, depois


def test_flecha_usa_a_direcao_da_acao_e_nunca_o_alvo():
    antes, depois = _par("ATIRAR_PARA_BAIXO")
    efeitos, _ = derive_effects(antes, depois, 1.0)
    assert [(e.kind, e.direction, e.pos) for e in efeitos] == [("arrow", (1, 0), depois.agent_pos)]


def test_grito_gera_aviso_e_abate_so_onde_o_agente_tinha_certeza():
    antes, tiro = _par("ATIRAR_PARA_DIREITA", percepts={**DemoSimulation().reset().percepts, "scream": True})
    tiro = com_conhecimento(tiro, {(0, 3): W_CONFIRMADO, (0, 5): W_SUSPEITO})
    efeitos, pendente = derive_effects(antes, tiro, 1.0)
    assert {e.kind for e in efeitos} == {"arrow", "scream"}
    assert pendente == PendingScream(frozenset({(0, 3)}))
    # Próximo snapshot: o agente deixou de ver Wumpus em (0,3) -> abate marcado ali.
    depois = replace(tiro, last_action="IR_A_DIREITA", percepts=antes.percepts,
                     knowledge=com_conhecimento(tiro, {(0, 3): KnowledgeCell(KnowledgeState.SAFE, 0.0)}).knowledge)
    efeitos, pendente = derive_effects(tiro, depois, 2.0, pendente)
    assert [(e.kind, e.pos) for e in efeitos if e.kind == "defeat"] == [("defeat", (0, 3))]
    assert pendente is None


def test_abate_nao_e_marcado_quando_o_agente_mantem_a_duvida():
    antes, tiro = _par("ATIRAR_PARA_DIREITA", percepts={**DemoSimulation().reset().percepts, "scream": True})
    tiro = com_conhecimento(tiro, {(0, 3): W_CONFIRMADO})
    _, pendente = derive_effects(antes, tiro, 1.0)
    rebaixado = com_conhecimento(replace(tiro, last_action="SUBIR", percepts=antes.percepts), {(0, 3): W_SUSPEITO})
    efeitos, _ = derive_effects(tiro, rebaixado, 2.0, pendente)
    assert not [e for e in efeitos if e.kind == "defeat"]


def test_grito_sem_wumpus_confirmado_na_linha_nao_marca_celula():
    antes, tiro = _par("ATIRAR_PARA_DIREITA", percepts={**DemoSimulation().reset().percepts, "scream": True})
    efeitos, pendente = derive_effects(antes, tiro, 1.0)
    assert "scream" in {e.kind for e in efeitos} and pendente is None


def test_coleta_do_ouro_vitoria_morte_impacto_e_entrada():
    antes = DemoSimulation(size=6).reset()
    ouro = replace(antes, last_action="PEGAR_OURO", world={**antes.world, "has_gold": True})
    assert [e.kind for e in derive_effects(antes, ouro, 1.0)[0]] == ["gold"]
    venceu = replace(ouro, last_action="ESCALAR", status="won")
    assert "victory" in [e.kind for e in derive_effects(ouro, venceu, 2.0)[0]]
    morreu = replace(antes, last_action="IR_A_DIREITA", status="dead", world={**antes.world, "agent_pos": (0, 1)})
    assert {"enter", "death"} <= {e.kind for e in derive_effects(antes, morreu, 3.0)[0]}
    bateu = replace(antes, last_action="SUBIR", percepts={**antes.percepts, "bump": True})
    assert [(e.kind, e.direction) for e in derive_effects(antes, bateu, 4.0)[0]] == [("bump", (-1, 0))]


@pytest.mark.parametrize("config,tipos", [
    (MatchConfig(4, 1, "original", seed=0), {"enter", "gold", "victory"}),
    (MatchConfig(4, 1, "cautelosa", seed=6), {"enter", "arrow", "gold", "victory"}),
    (MatchConfig(6, 2, "cautelosa", seed=119), {"enter", "arrow", "scream", "gold", "victory"}),
])
def test_cenarios_da_apresentacao_disparam_os_efeitos_esperados(config, tipos):
    snaps = snapshots(config)
    vistos, pendente = set(), None
    for i in range(1, len(snaps)):
        efeitos, pendente = derive_effects(snaps[i - 1], snaps[i], float(i), pendente)
        vistos |= {e.kind for e in efeitos}
    assert tipos <= vistos


def test_tiro_sem_grito_da_cautelosa_nao_mostra_aviso_de_abate():
    snaps = snapshots(MatchConfig(4, 1, "cautelosa", seed=6))
    tiro = next(i for i, s in enumerate(snaps) if (s.last_action or "").startswith("ATIRAR"))
    efeitos, _ = derive_effects(snaps[tiro - 1], snaps[tiro], 1.0)
    assert "arrow" in {e.kind for e in efeitos} and "scream" not in {e.kind for e in efeitos}


# --------------------------------------------------------------------------
# Ciclo de vida, velocidade e independência da simulação
# --------------------------------------------------------------------------

def test_efeitos_expiram_e_anel_de_entrada_nao_acumula():
    efeitos = [make_effect("enter", 0.0, (0, k)) for k in range(5)] + [make_effect("arrow", 0.0, (0, 0), (0, 1))]
    vivos = prune(efeitos, 0.1)
    assert [e.kind for e in vivos].count("enter") == 1 and vivos[0].pos == (0, 4)
    assert prune(efeitos, 10.0) == []
    muitos = [make_effect("arrow", 0.0, (0, 0), (0, 1)) for _ in range(MAX_EFFECTS + 10)]
    assert len(prune(muitos, 0.0)) == MAX_EFFECTS


def test_efeitos_continuam_perceptiveis_na_velocidade_maxima():
    app = WumpusApp(criar_fonte(MatchConfig(6, 2, "cautelosa", seed=119)), step_interval=0.2,
                    config=MatchConfig(6, 2, "cautelosa", seed=119, interval=0.2), source_factory=criar_fonte)
    assert app.move_duration <= app.step_interval  # o deslizamento termina antes do próximo passo
    app.handle_action("toggle_run")
    flecha = None
    for _ in range(400):
        app.update(1 / 60)
        flecha = flecha or next((e for e in app.view.effects if e.kind == "arrow"), None)
        if flecha and app.view.time - flecha.start > 0.25:
            break
    assert flecha is not None
    # Outro passo já aconteceu, mas a flecha continua no ar (duração própria).
    assert app.view.time - flecha.start > app.step_interval and flecha in app.view.effects
    assert DURATIONS["arrow"] > app.step_interval


def _rodar_automatico(config, monkeypatch=None, sem_efeitos=False):
    if sem_efeitos:
        monkeypatch.setattr(renderer_mod, "derive_effects", lambda prev, snap, now, pend: ([], None))
    app = WumpusApp(criar_fonte(config), step_interval=config.interval, config=config, source_factory=criar_fonte)
    app.handle_action("toggle_run")
    quadros, tempos = 0, []
    superficie = pygame.Surface(MIN_WINDOW)
    while not app.finished and quadros < 6000:
        app.update(1 / 60)
        if quadros % 10 == 0:
            app.render(superficie)
        if len(app.timeline) > len(tempos) + 1:
            tempos.append(quadros)
        quadros += 1
    return [(s.agent_pos, s.last_action) for s in app.timeline], tempos, app


def test_efeitos_nao_alteram_decisoes_nem_ritmo_da_simulacao(monkeypatch):
    config = MatchConfig(6, 2, "cautelosa", seed=119, interval=0.2)
    esperado = [(s.agent_pos, s.last_action) for s in snapshots(config)]
    com_efeitos, ritmo_com, app = _rodar_automatico(config)
    sem_efeitos, ritmo_sem, _ = _rodar_automatico(config, monkeypatch, sem_efeitos=True)
    assert com_efeitos == sem_efeitos == esperado
    assert ritmo_com == ritmo_sem  # cada passo acontece no mesmo quadro, com ou sem animações
    assert app.snapshot.status == "won"


def test_reinicio_e_nova_partida_limpam_os_efeitos():
    config = MatchConfig(6, 2, "cautelosa", seed=119)
    app = WumpusApp(criar_fonte(config), config=config, source_factory=criar_fonte)
    for _ in range(11):
        app.handle_action("step")
    assert app.view.effects
    app.handle_action("reset")
    assert app.view.effects == [] and app.view.facing == (0, 1)


@pytest.mark.parametrize("window", JANELAS)
def test_efeitos_ficam_dentro_do_tabuleiro(window):
    config = MatchConfig(6, 2, "cautelosa", seed=119)
    app = WumpusApp(criar_fonte(config), config=config, source_factory=criar_fonte)
    while not (app.snapshot.last_action or "").startswith("ATIRAR"):
        app.handle_action("step")
    for _ in range(6):  # 0,6 s: as ondas do grito (agente na linha 0) já passariam da borda
        app.update(0.1)
    com, sem = pygame.Surface(window), pygame.Surface(window)
    renderer = Renderer()
    renderer.draw(com, app.snapshot, app.view)
    renderer.draw(sem, app.snapshot, replace(app.view, effects=()))
    moldura = renderer.layout.board.inflate(12, 12)
    diferentes = [(x, y) for x in range(0, window[0], 4) for y in range(0, window[1], 4)
                  if com.get_at((x, y)) != sem.get_at((x, y))]
    assert diferentes and all(moldura.collidepoint(p) for p in diferentes)


def test_tempo_de_quadro_compativel_com_60_fps():
    config = MatchConfig(8, 2, "cautelosa", seed=1)
    app = WumpusApp(criar_fonte(config), config=config, source_factory=criar_fonte)
    for _ in range(10):
        app.handle_action("step")
    superficie = pygame.Surface((1366, 768))
    app.render(superficie)
    inicio = time.perf_counter()
    for _ in range(30):
        app.update(1 / 60)
        app.render(superficie)
    assert (time.perf_counter() - inicio) / 30 < 1 / 30  # folga generosa para máquinas mais lentas


def test_agente_real_continua_sem_acesso_ao_mapa():
    from src.ui.view_state import HIDDEN_WORLD_KEYS
    sim = SimulacaoReal(tamanho=6, num_wumpus=2, seed=119, estrategia="cautelosa")
    sim.reset()
    vistas, decidir = [], sim.agente.agir
    sim.agente.agir = lambda obs: (vistas.append(obs), decidir(obs))[1]
    while not sim.finished:
        sim.step()
    assert vistas and all(HIDDEN_WORLD_KEYS.isdisjoint(o) for o in vistas)


def test_effect_e_imutavel():
    efeito = make_effect("gold", 1.0, (2, 2))
    assert isinstance(efeito, Effect) and efeito.duration == DURATIONS["gold"]
    with pytest.raises(Exception):
        efeito.start = 5.0  # type: ignore[misc]
