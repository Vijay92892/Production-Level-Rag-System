"""Entry point: settings, code reloading and the page menu in the side panel."""

import hashlib
import os
import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent

# On Streamlit Community Cloud, settings come from the app's Secrets page.
try:
    for key, value in st.secrets.items():
        if isinstance(value, (str, int, float)):
            os.environ.setdefault(key, str(value))
except FileNotFoundError:
    pass  # running locally with a .env file


def load_latest_code() -> str:
    """Drop the old rag/ code from memory when a new version was deployed.

    Streamlit Cloud updates the files without restarting Python, so without this the app
    would keep running the old code until someone rebooted it.
    """
    files = sorted((APP_DIR / "rag").glob("*.py"))
    version = hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()
    if getattr(sys.modules.get("rag"), "loaded_version", version) != version:
        for name in [m for m in sys.modules if m == "rag" or m.startswith("rag.")]:
            del sys.modules[name]
    import rag

    rag.loaded_version = version
    return version


load_latest_code()
st.set_page_config(page_title="Ask the docs", page_icon=":material/menu_book:")
st.navigation(
    [
        st.Page(APP_DIR / "app_pages" / "chat.py", title="Ask the docs", icon=":material/chat:", default=True),
        st.Page(APP_DIR / "app_pages" / "evaluation.py", title="Evaluation", icon=":material/fact_check:"),
        st.Page(APP_DIR / "app_pages" / "health.py", title="Health", icon=":material/monitor_heart:"),
    ]
).run()
