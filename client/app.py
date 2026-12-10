"""Portable Streamlit entry point; implementation stays in root app.py."""
from pathlib import Path
import sys
import runpy
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
