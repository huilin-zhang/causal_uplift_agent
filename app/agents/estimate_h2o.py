"""Optional H2O Uplift Random Forest candidate (pipeline section 4.2, uplift tree ensemble).

H2O's uplift forest takes a binary treatment, so it is fit once per coupon arm against the shared control.
It needs Java. Set UPLIFT_JAVA_HOME or JAVA_HOME, or put java on PATH; otherwise the round records why it was
skipped. Predictions are kept for validation and test only: the frozen policy is served by the Python models.
"""

from __future__ import annotations

import logging
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from app.agents.contracts import RoundSpec
from app.core.config import ROOT

logger = logging.getLogger(__name__)
SETTINGS = {"ntrees": 50, "max_depth": 6, "min_rows": 100, "uplift_metric": "KL", "sample_rate": 0.632}


def java_home() -> str | None:
    for name in ("UPLIFT_JAVA_HOME", "JAVA_HOME"):
        home = os.environ.get(name)
        if home and (Path(home) / "bin" / ("java.exe" if os.name == "nt" else "java")).is_file():
            return home
    found = shutil.which("java")
    return str(Path(found).resolve().parents[1]) if found else None


def fit_predict(train: pd.DataFrame, frames: dict[str, pd.DataFrame], spec: RoundSpec) -> dict:
    """Return {"status": ..., "predictions": {frame: (n, arms) effects}} without raising."""
    if os.environ.get("UPLIFT_H2O", "1") == "0":
        return {"status": "skipped", "reason": "Disabled with UPLIFT_H2O=0."}
    home = java_home()
    try:
        import h2o
        from h2o.estimators import H2OUpliftRandomForestEstimator
    except ImportError:
        return {"status": "skipped", "reason": "The h2o package is not installed."}
    if home is None:
        return {"status": "skipped", "reason": "Java was not found (set UPLIFT_JAVA_HOME)."}
    os.environ["JAVA_HOME"] = home
    work = ROOT / "work" / "h2o"
    work.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    features = list(spec.features)
    try:
        h2o.init(nthreads=2, max_mem_size="2G", ice_root=str(work), log_dir=str(work), verbose=False,
                 port=54400 + os.getpid() % 500)
        h2o.no_progress()
        scored = {name: h2o.H2OFrame(frame[features]) for name, frame in frames.items()}
        predictions = {name: np.zeros((len(frame), len(spec.actions) - 1)) for name, frame in frames.items()}
        for arm in range(1, len(spec.actions)):
            pair = train[train["group"].isin([0, arm])]
            data = pair[features].assign(treatment=np.where(pair["group"].eq(arm), "treatment", "control"),
                                         outcome=pair["outcome"].astype(int).astype(str))
            frame = h2o.H2OFrame(data)
            frame["treatment"] = frame["treatment"].asfactor()
            frame["outcome"] = frame["outcome"].asfactor()
            model = H2OUpliftRandomForestEstimator(treatment_column="treatment", seed=spec.seed + arm, **SETTINGS)
            model.train(x=features, y="outcome", training_frame=frame)
            for name, values in scored.items():
                predictions[name][:, arm - 1] = model.predict(values).as_data_frame()[
                    "uplift_predict"].to_numpy()
        return {"status": "fitted", "version": h2o.__version__, "settings": SETTINGS,
                "seconds": round(time.perf_counter() - started, 1), "predictions": predictions,
                "java_home": home}
    except Exception as exc:  # H2O is optional; a failure must not stop the round.
        logger.warning("H2O uplift forest skipped: %s", exc)
        return {"status": "skipped", "reason": f"{type(exc).__name__}: {exc}"}
    finally:
        try:
            if h2o.connection():
                h2o.cluster().shutdown()
        except Exception:
            pass
