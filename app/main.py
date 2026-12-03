"""
Entry point: `uvicorn app.main:app --reload`.
"""

from __future__ import annotations

import sys

from app import create_app
from app.config import ConfigError

try:
    app = create_app()
except ConfigError as exc:
    print(f"\n[Scholia] Erro de configuração:\n{exc}\n", file=sys.stderr)
    raise SystemExit(1)
