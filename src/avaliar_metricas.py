"""Avaliação experimental (100 partidas por tamanho) para gerar tabelas e gráficos dos slides."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.agent.agente_hibrido import AgenteHibridoWumpus  # noqa: E402
from src.environment.world import World  # noqa: E402
from src.main import TRADUZIR_ACAO_PARA_AMBIENTE  # noqa: E402
from src.ui.view_state import agent_observation  # noqa: E402


def executar_lote_experimental(tamanho: int, partidas: int = 100, limite_passos: int = 250) -> Dict[str, float]:
    vitorias = 0
    mortes = 0
    evacuacoes = 0
    total_passos = 0
    total_score = 0.0

    for seed in range(partidas):
        mundo = World(size=tamanho, num_wumpus=1, seed=seed)
        agente = AgenteHibridoWumpus(epsilon=0.0)
        agente.reiniciar(tamanho=tamanho, posicao_inicial=mundo.agent.pos)

        ultimo_info = {"score": 0}
        while not mundo.done and mundo.agent.steps < limite_passos:
            obs = agent_observation(mundo.get_state(), mundo.get_percepts())
            acao_pt = agente.agir(obs)
            acao_env = TRADUZIR_ACAO_PARA_AMBIENTE[acao_pt]
            _, _, ultimo_info = mundo.step(acao_env)

        total_passos += mundo.agent.steps
        total_score += getattr(mundo, "score", ultimo_info.get("score", 0))

        if mundo.won:
            vitorias += 1
        elif not mundo.agent.alive:
            mortes += 1
        else:
            evacuacoes += 1  # Saiu vivo em (0,0) sem ouro por mapa insolúvel ou limite de passos

    return {
        "tamanho": tamanho,
        "partidas": partidas,
        "taxa_vitoria": round((vitorias / partidas) * 100, 1),
        "taxa_mortes": round((mortes / partidas) * 100, 1),
        "taxa_evacuacao": round((evacuacoes / partidas) * 100, 1),
        "media_passos": round(total_passos / partidas, 1),
        "media_score": round(total_score / partidas, 1),
    }


def gerar_relatorio_e_grafico(resultados: List[Dict[str, float]]) -> None:
    pasta_docs = RAIZ / "docs"
    pasta_docs.mkdir(exist_ok=True)

    # 1. Salvar tabela Markdown pronta para copiar nos slides
    linhas_md = [
        "# Resultados Experimentais — Agente Híbrido (100 Partidas por Cenário)\n",
        "| Tabuleiro | Taxa de Vitória (%) | Taxa de Mortes (%) | Evacuação Segura (%) | Média de Passos | Pontuação Média |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in resultados:
        n = int(r["tamanho"])
        linhas_md.append(
            f"| {n}x{n} | {r['taxa_vitoria']}% | {r['taxa_mortes']}% | "
            f"{r['taxa_evacuacao']}% | {r['media_passos']} | {r['media_score']} |"
        )

    caminho_md = pasta_docs / "resultados_metricas.md"
    caminho_md.write_text("\n".join(linhas_md) + "\n", encoding="utf-8")

    # 2. Gerar gráfico comparativo para apresentação
    rotulos = [f"{int(r['tamanho'])}x{int(r['tamanho'])}" for r in resultados]
    vitorias = [r["taxa_vitoria"] for r in resultados]
    mortes = [r["taxa_mortes"] for r in resultados]
    evacuacoes = [r["taxa_evacuacao"] for r in resultados]
    passos = [r["media_passos"] for r in resultados]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8), dpi=150)
    x = range(len(rotulos))
    largura = 0.26

    b1 = ax1.bar([i - largura for i in x], vitorias, width=largura, label="Vitória (%)", color="#2e7d32")
    b2 = ax1.bar(x, evacuacoes, width=largura, label="Evacuação Segura (%)", color="#f9a825")
    b3 = ax1.bar([i + largura for i in x], mortes, width=largura, label="Mortes (%)", color="#c62828")

    ax1.set_title("Desfecho das Partidas por Dimensão (100 episódios)")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(rotulos)
    ax1.set_ylabel("Percentual (%)")
    ax1.set_ylim(0, 112)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right", fontsize=8.5)

    for barras in (b1, b2, b3):
        for barra in barras:
            h = barra.get_height()
            ax1.annotate(
                f"{h:.0f}%",
                xy=(barra.get_x() + barra.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )

    bp = ax2.bar(rotulos, passos, width=0.45, color="#1565c0")
    ax2.set_title("Média de Passos até Encerrar o Episódio")
    ax2.set_ylabel("Passos médios")
    ax2.set_ylim(0, max(passos) * 1.22)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    for barra in bp:
        h = barra.get_height()
        ax2.annotate(
            f"{h:.1f}",
            xy=(barra.get_x() + barra.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            fontweight="bold",
        )

    plt.tight_layout()
    caminho_png = pasta_docs / "grafico_desempenho.png"
    plt.savefig(caminho_png)
    print(f"\nRelatório salvo em: {caminho_md}")
    print(f"Gráfico salvo em:   {caminho_png}\n")


if __name__ == "__main__":
    cenarios = [4, 6, 8]
    resultados_finais = []
    for dim in cenarios:
        res = executar_lote_experimental(tamanho=dim, partidas=100)
        resultados_finais.append(res)
        print(
            f"Tabuleiro {dim}x{dim} -> Vitória: {res['taxa_vitoria']}% | "
            f"Mortes: {res['taxa_mortes']}% | Evacuação: {res['taxa_evacuacao']}% | "
            f"Passos médios: {res['media_passos']} | Score médio: {res['media_score']}"
        )
    gerar_relatorio_e_grafico(resultados_finais)