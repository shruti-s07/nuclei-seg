"""Entry point for hosting (Vercel looks for app.py). Locally use: python -m src.web"""
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from src.web import app
except Exception:  # show the startup error instead of a blank 500, so deploy problems are visible
    _err = traceback.format_exc()
    print(_err, file=sys.stderr)
    from flask import Flask

    app = Flask(__name__)

    @app.route("/", defaults={"path": ""})
    @app.route("/<path:path>")
    def startup_error(path):
        return f"<pre>STARTUP ERROR\n\n{_err}</pre>", 500

__all__ = ["app"]
