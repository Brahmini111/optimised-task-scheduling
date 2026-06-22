import os
from datetime import datetime

def get_logger(log_path):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    def log(message):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(log_path, "a") as f:
            f.write(f"[{timestamp}] {message}\n")

    return log
