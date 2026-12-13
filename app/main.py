"""Run with: streamlit run app/main.py"""
import runpy, sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
runpy.run_path(str(root / "streamlit_app.py"), run_name="__main__")
