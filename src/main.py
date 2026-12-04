"""Ponto de entrada da aplicação.

Enquanto o ambiente e o agente não estão integrados na develop, abre a
demonstração da interface com dados simulados.
"""

import sys
from pathlib import Path

# Permite executar como `python src/main.py`, mantendo os imports `src.*` usados nos testes.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ui.demo import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
