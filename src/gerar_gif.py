"""Gera um GIF animado de uma partida vitoriosa do Agente Híbrido para o README.md."""

from __future__ import annotations

import inspect
import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import imageio.v2 as imageio
import pygame

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

import src.main as main_mod  # noqa: E402
from src.ui.renderer import WumpusApp  # noqa: E402


def criar_fonte_simulacao(tamanho: int = 4, seed: int = 0):
    # Localiza automaticamente a classe/fábrica de SimulationSource em src/main.py
    for nome, obj in inspect.getmembers(main_mod):
        if inspect.isclass(obj) and hasattr(obj, "step") and hasattr(obj, "reset"):
            try:
                return obj(size=tamanho, seed=seed)
            except TypeError:
                try:
                    return obj(tamanho=tamanho, seed=seed)
                except TypeError:
                    return obj()
        if inspect.isfunction(obj) and any(k in nome.lower() for k in ("source", "fonte", "simula")):
            try:
                return obj(size=tamanho, seed=seed)
            except TypeError:
                return obj(tamanho=tamanho)
    raise RuntimeError("Não foi possível instanciar SimulationSource a partir de src/main.py")


def encontrar_seed_vitoriosa(tamanho: int = 4, max_seeds: int = 40) -> int:
    for seed in range(max_seeds):
        fonte = criar_fonte_simulacao(tamanho=tamanho, seed=seed)
        snap = fonte.reset()
        while not fonte.finished and not snap.done and snap.step < 80:
            snap = fonte.step()
        if snap.status == "won" and 8 <= snap.step <= 35:
            return seed
    return 0


def gerar_gif(saida: Path, tamanho: int = 4) -> None:
    pygame.init()
    screen = pygame.display.set_mode((1100, 680))

    seed = encontrar_seed_vitoriosa(tamanho=tamanho)
    fonte = criar_fonte_simulacao(tamanho=tamanho, seed=seed)
    app = WumpusApp(fonte, window_size=(1100, 680))
    app.view.running = True
    app.view.debug = True  # Mostra também a camada de depuração (poços, Wumpus e ouro) para ilustrar o trabalho

    frames = []

    def capturar_frame(repeticoes: int = 1) -> None:
        app.view.agent_progress = 1.0
        app.view.time += 0.35
        app._sync_buttons()
        app.render(screen)
        arr = pygame.surfarray.array3d(screen).swapaxes(0, 1)
        for _ in range(repeticoes):
            frames.append(arr)

    capturar_frame(repeticoes=2)

    while not app.finished and app.snapshot.step < 80:
        app.advance()
        capturar_frame(repeticoes=1)

    capturar_frame(repeticoes=5)

    saida.parent.mkdir(exist_ok=True)
    imageio.mimsave(saida, frames, duration=0.45, loop=0)
    pygame.quit()
    print(f"GIF gerado com sucesso (seed={seed}, {len(frames)} frames) em: {saida}")


if __name__ == "__main__":
    gerar_gif(RAIZ / "docs" / "demo_agente.gif", tamanho=4)