from pathlib import Path

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"

MEAN_PATH = DATA_DIR / "avg_mat.csv"
STD_PATH = DATA_DIR / "std_mat.csv"
PARAMS_PATH = DATA_DIR / "params.csv"
OUTPUT_PATH = ROOT / "resultado.csv"
