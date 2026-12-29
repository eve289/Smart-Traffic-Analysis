"""启动智慧交通流量分析平台。"""
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    raise SystemExit(subprocess.call([
        sys.executable, "-m", "streamlit", "run", "dashboard/app.py",
        "--server.address=127.0.0.1", "--server.port=8502", *sys.argv[1:]
    ], cwd=root))
