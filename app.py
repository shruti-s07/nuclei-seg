"""Entry point for hosting (Vercel looks for app.py). Locally use: python -m src.web"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.web import app  # noqa: E402

__all__ = ["app"]
