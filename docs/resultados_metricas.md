# Resultados Experimentais — Agente Híbrido (100 partidas por cenário)

Sementes 0 a 99 (as mesmas em todos os cenários e estratégias), limite de 250 passos por partida. Gerado por `python src/avaliar_metricas.py`.

| Estratégia | Tabuleiro | Wumpus | Vitórias (%) | Mortes (%) | Desistências reais (%) | Limite de passos (%) | Média de passos | Pontuação média |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Original (padrão) | 4x4 | 1 | 64.0% | 0.0% | 0.0% | 36.0% | 98.7 | 861.3 |
| Original (padrão) | 6x6 | 1 | 41.0% | 1.0% | 0.0% | 58.0% | 153.6 | 451.8 |
| Original (padrão) | 6x6 | 2 | 34.0% | 0.0% | 0.0% | 66.0% | 170.9 | 339.1 |
| Original (padrão) | 8x8 | 1 | 30.0% | 2.0% | 0.0% | 68.0% | 180.0 | 250.8 |
| Cautelosa (opcional) | 4x4 | 1 | 65.0% | 0.0% | 35.0% | 0.0% | 12.3 | 962.7 |
| Cautelosa (opcional) | 6x6 | 1 | 45.0% | 0.0% | 55.0% | 0.0% | 18.0 | 657.0 |
| Cautelosa (opcional) | 6x6 | 2 | 42.0% | 0.0% | 58.0% | 0.0% | 17.8 | 612.2 |
| Cautelosa (opcional) | 8x8 | 1 | 29.0% | 0.0% | 71.0% | 0.0% | 21.7 | 413.3 |

**Definições dos desfechos**

- **Vitória:** o agente pegou o ouro e escalou na casa inicial.
- **Morte:** o agente entrou em um poço ou na casa de um Wumpus vivo.
- **Desistência real:** o agente escalou na casa inicial **sem** o ouro, por não haver caminho provado seguro. Não é vitória.
- **Limite de passos:** a partida chegou a 250 passos sem vitória, morte ou desistência (o agente oscilou sem progresso). Não é evacuação segura.

A estratégia **original** é a padrão da aplicação; a **cautelosa** é uma alternativa opcional (`--estrategia cautelosa` ou painel Configurar).
