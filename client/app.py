"""Portable Streamlit entry point; implementation stays in root app.py."""
from pathlib import Path
import os
import sys
import runpy
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
snapshot = os.getenv("HAZARDSCOPE_SNAPSHOT")
if snapshot is None:
    import streamlit as st
    try:
        snapshot = st.secrets.get("HAZARDSCOPE_SNAPSHOT")
    except FileNotFoundError:
        pass
if snapshot == "1":
    from deploy.snapshot import install
    install()
runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
