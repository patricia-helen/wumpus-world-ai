# Mundo de Wumpus — Agente Inteligente (IA)

Implementação de um agente inteligente baseado em conhecimento e inferência probabilística para resolução do problema clássico do **Mundo de Wumpus** em ambientes dinâmicos $N \times N$.

## Estrutura do Projeto

- `assets/` — Sprites, ícones e recursos visuais
- `docs/` — Especificação oficial do trabalho (`especificacao-trabalho.md`), diagramas e métricas
- `src/environment/` — Motor do mundo NxN (`world.py`), entidades (`entities.py`), geração procedural segura (`generator.py`) e simulações em lote (`metrics.py`)
- `src/agent/` — Base de conhecimento (`knowledge_base.py`), motor de inferência lógico-probabilística (`inference.py`) e busca de caminhos (`pathfinding.py`)
- `src/ui/` — Interface gráfica responsiva em Pygame (`renderer.py`, `components.py`), contrato de visualização (`view_state.py`) e demonstração (`demo.py`)
- `src/main.py` — Ponto de entrada da aplicação
- `tests/` — Suíte de testes automatizados com `pytest` (`test_environment.py`, `test_ui.py`, `test_agent.py`)
- `CONTRACT.md` — Especificação rápida de chamadas entre Ambiente, Agente e Interface

## Configuração do Ambiente Local

1. **Clone o repositório:**
   - **Via SSH:** `git clone git@github.com:patricia-helen/wumpus-world-ai.git`
   - **Via HTTPS:** `git clone https://github.com/patricia-helen/wumpus-world-ai.git`

2. **Entre na pasta, crie e ative o ambiente virtual:**
   - `cd wumpus-world-ai`
   - `python3 -m venv venv`
   - `source venv/bin/activate` (Linux/macOS) ou `.\venv\Scripts\Activate.ps1` (Windows)

3. **Instale as dependências:**
   - `pip install -r requirements.txt`
   - *Nota: O projeto utiliza `pygame-ce` (Community Edition) para compatibilidade com Python 3.12+, mantendo a importação padrão `import pygame`.*

## Execução e Testes

- **Executar a aplicação (modo demonstração atual):**
  `python src/main.py`
- **Rodar todos os testes automatizados (modo headless):**
  `pytest`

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
