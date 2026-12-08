"""Avaliação experimental (100 partidas por tamanho) para gerar tabelas e gráficos dos slides."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.agent.estrategia_cautelosa import DetectorCiclos, criar_agente  # noqa: E402
from src.environment.world import World  # noqa: E402
from src.main import TRADUZIR_ACAO_PARA_AMBIENTE  # noqa: E402
from src.ui.view_state import agent_observation  # noqa: E402


def classificar_desfecho(mundo: World, desistiu: bool) -> str:
    """vitoria | morte | desistencia (ESCALAR sem ouro) | limite (sem desfecho até o limite de passos)."""
    if mundo.won:
        return "vitoria"
    if not mundo.agent.alive:
        return "morte"
    return "desistencia" if desistiu else "limite"


def executar_lote_experimental(tamanho: int, partidas: int = 100, limite_passos: int = 250,
                               num_wumpus: int = 1, estrategia: str = "original") -> Dict[str, float]:
    contagem = {"vitoria": 0, "morte": 0, "desistencia": 0, "limite": 0}
    total_passos = 0
    total_score = 0.0
    total_ciclos = 0
    detector = DetectorCiclos()  # apenas mede; não interfere nas decisões

    for seed in range(partidas):
        mundo = World(size=tamanho, num_wumpus=num_wumpus, seed=seed)
        agente = criar_agente(estrategia)
        agente.reiniciar(tamanho=tamanho, posicao_inicial=mundo.agent.pos)
        detector.reiniciar()

        ultimo_info = {"score": 0}
        desistiu = False
        # As percepções de cada decisão são as devolvidas pelo step() anterior:
        # get_percepts() consome os eventos de impacto e grito.
        percepcoes = mundo.get_percepts()
        while not mundo.done and mundo.agent.steps < limite_passos:
            detector.registrar(agente.kb, mundo.agent.pos)
            acao_pt = agente.agir(agent_observation(mundo.get_state(), percepcoes))
            desistiu = acao_pt == "ESCALAR" and not mundo.agent.has_gold
            percepcoes, _, ultimo_info = mundo.step(TRADUZIR_ACAO_PARA_AMBIENTE[acao_pt])
            if desistiu:
                break  # o World não encerra ESCALAR sem ouro; a desistência encerra o episódio

        total_passos += mundo.agent.steps
        total_score += ultimo_info.get("score", 0)
        total_ciclos += detector.total
        contagem[classificar_desfecho(mundo, desistiu)] += 1

    def taxa(chave: str) -> float:
        return round((contagem[chave] / partidas) * 100, 1)

    return {
        "tamanho": tamanho,
        "partidas": partidas,
        "num_wumpus": num_wumpus,
        "estrategia": estrategia,
        "ciclos": total_ciclos,
        "taxa_vitoria": taxa("vitoria"),
        "taxa_mortes": taxa("morte"),
        "taxa_desistencia": taxa("desistencia"),
        "taxa_limite": taxa("limite"),
        "media_passos": round(total_passos / partidas, 1),
        "media_score": round(total_score / partidas, 1),
    }


def gerar_relatorio_e_grafico(resultados: List[Dict[str, float]]) -> None:
    pasta_docs = RAIZ / "docs"
    pasta_docs.mkdir(exist_ok=True)

    # 1. Salvar tabela Markdown pronta para copiar nos slides
    linhas_md = [
        "# Resultados Experimentais — Agente Híbrido (100 Partidas por Cenário)\n",
        "| Tabuleiro | Vitória (%) | Mortes (%) | Desistência (%) | Limite de passos (%) | Média de Passos | Pontuação Média |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in resultados:
        n = int(r["tamanho"])
        linhas_md.append(
            f"| {n}x{n} | {r['taxa_vitoria']}% | {r['taxa_mortes']}% | {r['taxa_desistencia']}% | "
            f"{r['taxa_limite']}% | {r['media_passos']} | {r['media_score']} |"
        )

    caminho_md = pasta_docs / "resultados_metricas.md"
    caminho_md.write_text("\n".join(linhas_md) + "\n", encoding="utf-8")

    # 2. Gerar gráfico comparativo para apresentação
    rotulos = [f"{int(r['tamanho'])}x{int(r['tamanho'])}" for r in resultados]
    vitorias = [r["taxa_vitoria"] for r in resultados]
    mortes = [r["taxa_mortes"] for r in resultados]
    sem_desfecho = [r["taxa_desistencia"] + r["taxa_limite"] for r in resultados]
    passos = [r["media_passos"] for r in resultados]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8), dpi=150)
    x = range(len(rotulos))
    largura = 0.26

    b1 = ax1.bar([i - largura for i in x], vitorias, width=largura, label="Vitória (%)", color="#2e7d32")
    b2 = ax1.bar(x, sem_desfecho, width=largura, label="Desistência / limite de passos (%)", color="#f9a825")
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
            f"Mortes: {res['taxa_mortes']}% | Desistência: {res['taxa_desistencia']}% | "
            f"Limite: {res['taxa_limite']}% | "
            f"Passos médios: {res['media_passos']} | Score médio: {res['media_score']}"
        )
    gerar_relatorio_e_grafico(resultados_finais)