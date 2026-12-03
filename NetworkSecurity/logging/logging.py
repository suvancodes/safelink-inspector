import os
import logging
from datetime import datetime
from pathlib import Path

LOG_FILE = f"{datetime.now().strftime('%m_%d_%Y_%H_%M_%S')}.log"

LOG_FORMAT = "[%(asctime)s] %(lineno)d %(name)s - %(levelname)s - %(message)s"

if os.environ.get("VERCEL"):
    # Vercel's deployed source directory is read-only. Send logs to stdout so
    # they appear in the platform's Runtime Logs instead of creating a file.
    logging.basicConfig(format=LOG_FORMAT, level=logging.INFO)
else:
    log_dir = Path.cwd() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file_path = log_dir / LOG_FILE
    logging.basicConfig(
        filename=str(log_file_path),
        format=LOG_FORMAT,
        level=logging.INFO,
    )
