"""One logging setup for command-line runs and the API.

Modules get a logger with `logging.getLogger(__name__)`. Entry points call
`setup_logging()` once. When a host such as Airflow, uvicorn or pytest has
already configured logging, this keeps its handlers and only sets the level.

    UPLIFT_LOG_LEVEL=DEBUG python -m pipelines.run_pipeline ...
"""

from __future__ import annotations

import logging
import os

FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def setup_logging(level: str | None = None) -> None:
    level = (level or os.environ.get("UPLIFT_LOG_LEVEL") or "INFO").upper()
    logging.basicConfig(format=FORMAT)  # does nothing if the root logger already has a handler
    for name in ("app", "pipelines", "scripts"):
        logging.getLogger(name).setLevel(level)
