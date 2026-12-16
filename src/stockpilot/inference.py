import atexit
import json
import os
import selectors
import subprocess
import sys
import threading
from pathlib import Path

from .db import HERE

_lock = threading.Lock()
_worker = None


def stop():
    global _worker
    if _worker and _worker.poll() is None:
        _worker.terminate()
        _worker.wait(timeout=10)
    _worker = None


atexit.register(stop)


def ml(action, **args):
    global _worker
    with _lock:
        if _worker is None or _worker.poll() is not None:
            python = os.getenv("ML_PYTHON") or (
                ".ml/bin/python" if Path(".ml/bin/python").exists() else sys.executable
            )
            _worker = subprocess.Popen(
                [python, str(HERE / "ml_worker.py")],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
        _worker.stdin.write(json.dumps(dict(action=action, **args)) + "\n")
        _worker.stdin.flush()
        with selectors.DefaultSelector() as poll:
            poll.register(_worker.stdout, selectors.EVENT_READ)
            if not poll.select(timeout=240):
                stop()
                raise TimeoutError("模型计算超时")
        line = _worker.stdout.readline()
        if not line:
            raise RuntimeError("PyTorch 进程退出，请检查 ML_PYTHON 和模型文件")
        result = json.loads(line)
        if "error" in result:
            raise RuntimeError(result["error"])
        return result["value"]
