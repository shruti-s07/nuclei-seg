"""Entry point for hosting (Vercel looks for app.py). Locally use: python -m src.web"""
import sys
import traceback
from pathlib import Path

from flask import Flask

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Fallback app, replaced by the real one below. If the real app fails to start, this one
# shows the startup error instead of a blank 500, so deploy problems are visible.
app = Flask(__name__)

try:
    from src.web import app  # noqa: F811
except Exception:
    _err = traceback.format_exc()
    print(_err, file=sys.stderr)

    @app.route("/", defaults={"path": ""})
    @app.route("/<path:path>")
    def startup_error(path):
        return f"<pre>STARTUP ERROR\n\n{_err}</pre>", 500
