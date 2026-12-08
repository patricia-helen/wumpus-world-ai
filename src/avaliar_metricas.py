"""Avaliação experimental (100 partidas por tamanho) para gerar tabelas e gráficos dos slides."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional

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


CENARIOS = [(4, 1), (6, 1), (6, 2), (8, 1)]
ESTRATEGIAS = ("original", "cautelosa")
NOME_ESTRATEGIA = {"original": "Original (padrão)", "cautelosa": "Cautelosa (opcional)"}
PARTIDAS, LIMITE_PASSOS = 100, 250

# Cores de desfecho (status): verde e vermelho nunca adjacentes na barra empilhada;
# cada segmento leva o percentual escrito e há legenda, então a cor nunca atua sozinha.
DESFECHOS = (
    ("taxa_vitoria", "Vitória", "#0aac23", "#ffffff"),
    ("taxa_desistencia", "Desistência real", "#fbb315", "#0b0b0b"),
    ("taxa_limite", "Limite de passos", "#9e9e9e", "#0b0b0b"),
    ("taxa_mortes", "Morte", "#dc3c3d", "#ffffff"),
)


def rotulo_cenario(r: Dict[str, float]) -> str:
    n, w = int(r["tamanho"]), int(r["num_wumpus"])
    return f"{n}x{n} · {w} Wumpus"


def gerar_tabela_markdown(resultados: List[Dict[str, float]], partidas: int = PARTIDAS,
                          limite_passos: int = LIMITE_PASSOS) -> str:
    linhas = [
        f"# Resultados Experimentais — Agente Híbrido ({partidas} partidas por cenário)\n",
        f"Sementes 0 a {partidas - 1} (as mesmas em todos os cenários e estratégias), limite de "
        f"{limite_passos} passos por partida. Gerado por `python src/avaliar_metricas.py`.\n",
        "| Estratégia | Tabuleiro | Wumpus | Vitórias (%) | Mortes (%) | Desistências reais (%) | "
        "Limite de passos (%) | Média de passos | Pontuação média |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in resultados:
        n = int(r["tamanho"])
        linhas.append(
            f"| {NOME_ESTRATEGIA[str(r['estrategia'])]} | {n}x{n} | {int(r['num_wumpus'])} | "
            f"{r['taxa_vitoria']}% | {r['taxa_mortes']}% | {r['taxa_desistencia']}% | {r['taxa_limite']}% | "
            f"{r['media_passos']} | {r['media_score']} |"
        )
    linhas += [
        "",
        "**Definições dos desfechos**",
        "",
        "- **Vitória:** o agente pegou o ouro e escalou na casa inicial.",
        "- **Morte:** o agente entrou em um poço ou na casa de um Wumpus vivo.",
        "- **Desistência real:** o agente escalou na casa inicial **sem** o ouro, por não haver caminho "
        "provado seguro. Não é vitória.",
        f"- **Limite de passos:** a partida chegou a {limite_passos} passos sem vitória, morte ou desistência "
        "(o agente oscilou sem progresso). Não é evacuação segura.",
        "",
        "A estratégia **original** é a padrão da aplicação; a **cautelosa** é uma alternativa opcional "
        "(`--estrategia cautelosa` ou painel Configurar).",
    ]
    return "\n".join(linhas) + "\n"


def gerar_grafico(resultados: List[Dict[str, float]], caminho_png: Path, partidas: int = PARTIDAS) -> None:
    linhas = [r for e in ESTRATEGIAS for r in resultados if r["estrategia"] == e]
    rotulos = [f"{NOME_ESTRATEGIA[str(r['estrategia'])].split()[0]} · {rotulo_cenario(r)}" for r in linhas]
    y = list(range(len(linhas)))[::-1]
    tinta, tinta_sec, grade = "#191919", "#666666", "#e7e7e7"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 0.62 * len(linhas) + 2.2), dpi=150,
                                   gridspec_kw={"width_ratios": [2.3, 1]}, sharey=True)
    fig.patch.set_facecolor("#ffffff")
    esquerda = [0.0] * len(linhas)
    for chave, nome, cor, cor_texto in DESFECHOS:
        valores = [float(r[chave]) for r in linhas]
        ax1.barh(y, valores, left=esquerda, height=0.62, color=cor, edgecolor="#ffffff", linewidth=2, label=nome)
        for yi, x0, v in zip(y, esquerda, valores):
            if v >= 7:
                ax1.text(x0 + v / 2, yi, f"{v:.0f}%", ha="center", va="center", fontsize=8.5, color=cor_texto)
        esquerda = [a + b for a, b in zip(esquerda, valores)]
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Partidas (%)", color=tinta_sec)
    ax1.set_title(f"Desfecho das partidas ({partidas} por cenário)", color=tinta, loc="left", fontsize=11)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, frameon=False, fontsize=9)

    passos = [float(r["media_passos"]) for r in linhas]
    ax2.barh(y, passos, height=0.62, color="#2a78d6")
    for yi, v in zip(y, passos):
        ax2.text(v + 3, yi, f"{v:.1f}", va="center", fontsize=8.5, color=tinta)
    ax2.set_xlim(0, max(passos) * 1.2)
    ax2.set_xlabel("Passos", color=tinta_sec)
    ax2.set_title("Média de passos por partida", color=tinta, loc="left", fontsize=11)

    ax1.set_yticks(y)
    ax1.set_yticklabels(rotulos, fontsize=9, color=tinta)
    for ax in (ax1, ax2):
        ax.grid(axis="x", color=grade, linewidth=0.8)
        ax.set_axisbelow(True)
        for lado in ("top", "right", "left"):
            ax.spines[lado].set_visible(False)
        ax.spines["bottom"].set_color("#c2c2c2")
        ax.tick_params(colors=tinta_sec, length=0)
    # Separador visual entre as duas estratégias
    meio = len(linhas) / 2 - 0.5
    for ax in (ax1, ax2):
        ax.axhline(meio, color="#c2c2c2", linewidth=0.8, linestyle="--")

    plt.tight_layout()
    fig.savefig(caminho_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def gerar_relatorio_e_grafico(resultados: List[Dict[str, float]], pasta: Optional[Path] = None) -> None:
    pasta_docs = pasta or RAIZ / "docs"
    pasta_docs.mkdir(exist_ok=True)
    caminho_md = pasta_docs / "resultados_metricas.md"
    caminho_md.write_text(gerar_tabela_markdown(resultados), encoding="utf-8")
    caminho_png = pasta_docs / "grafico_desempenho.png"
    gerar_grafico(resultados, caminho_png)
    print(f"\nRelatório salvo em: {caminho_md}")
    print(f"Gráfico salvo em:   {caminho_png}\n")


if __name__ == "__main__":
    resultados_finais = []
    for estrategia in ESTRATEGIAS:
        for dim, num_wumpus in CENARIOS:
            res = executar_lote_experimental(tamanho=dim, partidas=PARTIDAS, limite_passos=LIMITE_PASSOS,
                                             num_wumpus=num_wumpus, estrategia=estrategia)
            resultados_finais.append(res)
            print(
                f"{estrategia:<9} {rotulo_cenario(res)} -> Vitória: {res['taxa_vitoria']}% | "
                f"Mortes: {res['taxa_mortes']}% | Desistência: {res['taxa_desistencia']}% | "
                f"Limite: {res['taxa_limite']}% | Passos médios: {res['media_passos']} | "
                f"Score médio: {res['media_score']}"
            )
    gerar_relatorio_e_grafico(resultados_finais)
