"""Check the trained model files against the validated contract (read-only).

Checks: both files present, 17 features in the exact order, best_iteration
146, 146 trees in the file, and that the model scores a NaN-containing row
(pair_days_since_last_purchase is NULL for never-bought pairs).

  python scripts/verify_model.py                 # uses <repo>/models/
  HM_RECO_ROOT=/path/to/drive/copy python scripts/verify_model.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hm_reco.config import FEATURE_COLS, ProjectPaths  # noqa: E402
from hm_reco.ranking.ranker import ModelContractError, Ranker  # noqa: E402


def main() -> None:
    paths = ProjectPaths.from_env()
    try:
        ranker = Ranker.load(paths.model_path, paths.metadata_path)
    except (FileNotFoundError, ModelContractError) as exc:
        sys.exit(f"FAILED: {exc}")

    meta = ranker.metadata
    print("Model file      :", paths.model_path)
    print("Model type      :", meta.get("model_type"))
    print("best_iteration  :", meta.get("best_iteration"))
    print("trees           :", ranker.booster.num_trees())
    print("features (17)   :", list(FEATURE_COLS) == list(meta["feature_cols"]))
    print("params          :", json.dumps(meta.get("params"), sort_keys=True))
    print("validation      :", meta.get("validation_period"))

    row = pd.DataFrame([{c: 0.0 for c in FEATURE_COLS}])
    row.loc[0, "pair_days_since_last_purchase"] = np.nan
    score = ranker.predict(row)
    print("smoke score     :", float(score[0]))
    print("OK: model matches the validated contract.")


if __name__ == "__main__":
    main()
