import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline import fetch_and_build

if __name__ == "__main__":
    result = fetch_and_build()
    print(f"Created {result['test_rows']:,} held-out evaluation records.")
    print(f"Failure recall: {result['model']['recall']:.3f} · PR-AUC: {result['model']['pr_auc']:.3f}")
