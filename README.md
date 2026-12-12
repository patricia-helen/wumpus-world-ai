# Mundo de Wumpus — Agente Inteligente Híbrido (IA)

Implementação de um agente inteligente híbrido baseado em conhecimento, inferência lógica proposicional, busca informada (**A\***) e aprendizado por reforço (**Q-Learning**) para resolução do problema clássico do **Mundo de Wumpus** em tabuleiros $N \times N$ (mundo estático e parcialmente observável).

![Demonstração do Agente Híbrido no Mundo de Wumpus](docs/demo_agente.gif)

## Estrutura do Projeto

- `assets/` — Reservado (os personagens e efeitos da interface são desenhados de forma procedural, sem imagens externas)
- `docs/` — Métricas consolidadas (`resultados_metricas.md`), gráfico de desempenho (`grafico_desempenho.png`) e GIF de demonstração (`demo_agente.gif`, gravado antes das animações)
- `src/environment/` — Motor do mundo $N \times N$ (`world.py`), entidades (`entities.py`), geração procedural (`generator.py`) e métricas do ambiente (`metrics.py`)
- `src/agent/` — Módulo do Agente Híbrido em português:
  - `conhecimento.py` — Base de conhecimento (`BaseConhecimento`), fatos por célula e cálculo de risco
  - `inferencia.py` — Motor de inferência lógica proposicional (`MotorInferencia`) e extração de estado abstrato
  - `busca.py` — Planejamento de rotas seguras e retorno à saída com algoritmo **A\***
  - `agente_hibrido.py` — Controlador principal (`AgenteHibridoWumpus`) integrando escudo lógico, A\* e desempate via Q-Learning
  - `estrategia_cautelosa.py` — Estratégia de impasse opcional (sonda com a flecha ou evacua, sem entrar em célula não provada segura) e detector de ciclos de movimentação
  - `treinador.py` — Script de treinamento *headless* para geração e atualização da política em `tabela_q.json`
- `src/ui/` — Interface gráfica responsiva em Pygame (`renderer.py`, `components.py`), painel de configuração da partida (`match_config.py`), apresentação das decisões do agente (`decision.py`), efeitos visuais (`effects.py`), legenda (`legend.py`), contrato de visualização (`view_state.py`) e modo demonstração (`demo.py`)
- `src/main.py` — Ponto de entrada da aplicação e camada adaptadora entre o agente (PT-BR) e o ambiente/UI
- `src/avaliar_metricas.py` — Benchmark experimental *headless* (100 partidas por dimensão) com geração de tabela e gráficos em Matplotlib
- `src/gerar_gif.py` — Gera o GIF de demonstração (`docs/demo_agente.gif`) a partir de uma partida real
- `tests/` — Suíte de 470 testes automatizados com `pytest` (`test_agente.py`, `test_environment.py`, `test_estrategia_cautelosa.py`, `test_integracao.py`, `test_ui.py`, `test_ui_apresentacao.py`, `test_ui_config.py`, `test_ui_efeitos.py`, `test_ui_legenda.py`)
- `CONTRACT.md` — Especificação rápida de chamadas e contratos entre Ambiente, Agente e Interface

## Configuração do Ambiente Local

1. **Clone o repositório:**
   - **Via SSH:** `git clone git@github.com:patricia-helen/wumpus-world-ai.git`
   - **Via HTTPS:** `git clone https://github.com/patricia-helen/wumpus-world-ai.git`

2. **Entre na pasta, crie e ative o ambiente virtual:**
   - `cd wumpus-world-ai`
   - Linux/macOS: `python3 -m venv venv` e `source venv/bin/activate`
   - Windows (PowerShell): `python -m venv venv` e `.\venv\Scripts\Activate.ps1`

3. **Instale as dependências:**
   - `pip install -r requirements.txt`
   - *Nota: O projeto utiliza `pygame-ce` (Community Edition) para compatibilidade com Python 3.12+, mantendo a importação padrão `import pygame`.*

## Execução, Treinamento e Testes

> **Windows:** rode os comandos **na pasta raiz do projeto** e com o Python do ambiente virtual — por exemplo
> `.\venv\Scripts\python.exe src\main.py --size 6 --wumpus 2 --estrategia cautelosa --seed 119`.
> O `python` do sistema normalmente não tem o `pygame` (“No module named 'pygame'”), e fora da pasta do projeto o caminho `.\venv\...` não é encontrado.

- **Executar a interface gráfica com o Agente Híbrido (padrão $4 \times 4$ ou tamanho customizado):**
  `python src/main.py`
  `python src/main.py --size 6`
  `python src/main.py --size 6 --wumpus 2 --seed 9 --max-steps 250`
- **Executar com a estratégia de impasse cautelosa (experimental; o padrão é `original`):**
  `python src/main.py --size 6 --wumpus 2 --estrategia cautelosa`
- **Configurar a partida pela interface:** botão **Configurar** (tecla `C`) — tamanho, quantidade de Wumpus, estratégia, velocidade e semente; as escolhas valem ao clicar em **Iniciar nova partida**.
- **Semente e reinício:** sem `--seed`, a semente é sorteada e exibida no cabeçalho e no aviso final, permitindo reproduzir a partida. **Reiniciar** (`R`) repete a mesma partida; para outro mapa, use **Configurar** → **Sortear** ou **Limpar**.
- **Velocidade:** `--interval` e as teclas `+`/`−` usam a mesma faixa, de 0,2 s a 2,0 s por passo; valores fora dela são ajustados ao limite mais próximo, com aviso no terminal.
- **Atalhos na janela:** `Espaço` inicia/pausa · `N` ou `→` avança um passo · `R` repete a partida · `C` configurar · `L` legenda completa · `D` depuração (mapa real) · `+`/`−` velocidade · `PageUp`/`PageDown` rolam o histórico · `Esc` sai (ou fecha o painel aberto).
- **Executar no modo demonstração guiada:**
  `python src/main.py --demo`
- **Treinar a Tabela Q do agente (*headless*):**
  `python -m src.agent.treinador`
- **Gerar métricas experimentais e gráficos (100 partidas por cenário — 4×4, 6×6 com 1 e 2 Wumpus, 8×8 — para as duas estratégias):**
  `python src/avaliar_metricas.py`
- **Rodar toda a suíte de testes automatizados (470 testes):**
  `pytest`

## Resultados Experimentais (100 Partidas por Cenário)

Sementes 0 a 99 (as mesmas para todos os cenários e estratégias) e limite de 250 passos por partida. Para regenerar: `python src/avaliar_metricas.py` (atualiza `docs/resultados_metricas.md` e `docs/grafico_desempenho.png`).

| Estratégia | Tabuleiro | Wumpus | Vitórias | Mortes | Desistências reais | Limite de passos | Média de passos | Pontuação média |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Original (padrão) | 4x4 | 1 | 64% | 0% | 0% | 36% | 98.7 | 861.3 |
| Original (padrão) | 6x6 | 1 | 41% | 1% | 0% | 58% | 153.6 | 451.8 |
| Original (padrão) | 6x6 | 2 | 34% | 0% | 0% | 66% | 170.9 | 339.1 |
| Original (padrão) | 8x8 | 1 | 30% | 2% | 0% | 68% | 180.0 | 250.8 |
| Cautelosa (opcional) | 4x4 | 1 | 65% | 0% | 35% | 0% | 12.3 | 962.7 |
| Cautelosa (opcional) | 6x6 | 1 | 45% | 0% | 55% | 0% | 18.0 | 657.0 |
| Cautelosa (opcional) | 6x6 | 2 | 42% | 0% | 58% | 0% | 17.8 | 612.2 |
| Cautelosa (opcional) | 8x8 | 1 | 29% | 0% | 71% | 0% | 21.7 | 413.3 |

- **Desistência real:** o agente escala na casa inicial sem o ouro por não haver caminho provado seguro — não é vitória.
- **Limite de passos:** a partida chega a 250 passos sem vitória, morte ou desistência (o agente oscila sem progresso) — não é evacuação segura.
- A estratégia **original** é a padrão; a **cautelosa** é opcional (`--estrategia cautelosa` ou painel **Configurar**).

![Gráfico de Desempenho do Agente Híbrido](docs/grafico_desempenho.png)

## Estratégias de Decisão

As duas estratégias compartilham a base de conhecimento, a inferência e o planejamento A*; a diferença está no **impasse** (quando nenhuma casa não visitada pode ser provada segura):

- **Original (padrão):** vai até a casa da fronteira de menor custo — índice de risco + distância − 0,001·Q (tabela Q). Pode arriscar e, em alguns mapas, oscila entre casas até o limite de passos.
- **Cautelosa (opcional):** nunca entra em casa não provada segura; usa a flecha para sondar uma casa suspeita só de Wumpus ou volta a (0,0) e escala sem o ouro (desistência real).

## Pontuação e Recompensas

- **Pontuação da partida (`world.py`):** −1 por ação, +1000 enquanto carrega o ouro, +500 ao sair com ele; morte = −1000.
- **Recompensas do treino do Q-Learning (`treinador.py`), não usadas na pontuação:** vitória +1000, ouro +1000, grito +200, tiro sem acerto −50, movimento bloqueado −5, demais −1, morte −1000.
- **Geração do mundo (`generator.py`):** posições sorteadas por semente fora da zona inicial (casa (0,0) e vizinhas sem perigo); poços = máx(2, 15% das casas). O gerador **não** verifica se o ouro é alcançável.

## Demonstração

Sementes conferidas para demonstrar o agente:

- `.\venv\Scripts\python.exe src\main.py --size 4 --seed 0` — original: deduz poço e Wumpus e vence em 10 passos.
- `.\venv\Scripts\python.exe src\main.py --size 6 --wumpus 2 --estrategia cautelosa --seed 119` — abate um Wumpus com grito (passo 11), confirma o segundo (passo 29) e vence em 53 passos.

## Arquitetura e Isolamento de Informação

Para garantir que o agente atue sob observabilidade parcial real (sem ler posições ocultas de poços, Wumpus ou ouro), a comunicação entre módulos segue duas regras:
- **Blindagem de Estado:** O agente recebe apenas percepções locais (`breeze`, `stench`, `glitter`, `bump`, `scream`) e seus próprios atributos filtrados via `agent_observation()` (`src/ui/view_state.py`).
- **Mapa Mental Explícito:** A interface gráfica renderiza o tabuleiro exclusivamente a partir da matriz de crenças do agente (`UNKNOWN`, `VISITED`, `SAFE`, `POSSIBLE_PIT`, `POSSIBLE_WUMPUS` e `risk_score`), revelando o mapa real apenas quando o modo de depuração (`Tecla D`) é ativado.

## Fluxo de Trabalho no GitHub (Git Flow)

- **`main`**: Código estável e testado (atualizada apenas via Pull Request ao final de cada etapa). **Proibido push direto.**
- **`develop`**: Branch de integração contínua das funcionalidades. **Proibido push direto.**
- **`feat/<nome-da-tarefa>`**: Branch individual criada sempre a partir da `develop`.

### Passo a Passo para Desenvolver uma Tarefa

1. Atualize a `develop`: `git checkout develop && git pull origin develop`
2. Crie sua branch: `git checkout -b feat/nome-da-tarefa`
3. Valide os testes antes de subir: `pytest`
4. Faça commit e push: `git add . && git commit -m "feat: descricao" && git push -u origin feat/nome-da-tarefa`
5. Abra um **Pull Request (PR)** apontando para **`develop`** e peça revisão de 1 colega.
