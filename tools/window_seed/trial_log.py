"""本机离线联调日志。逐帧落盘，关闭时只打包本次生成的明细。"""
from contextlib import ExitStack
import csv
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import zipfile

import numpy as np


def _native(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def _clean(value):
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.generic, np.ndarray)):
        return _clean(_native(value))
    return None if isinstance(value, float) and not math.isfinite(value) else value


def encode(data):
    try:
        return json.dumps(data, default=_native, ensure_ascii=False, allow_nan=False)
    except ValueError:
        # 位姿失效仍要留下保持原因，不能因 NaN 使日志中断。
        return json.dumps(_clean(data), ensure_ascii=False, allow_nan=False)


def _sha(path):
    if not path or not Path(path).is_file():
        return None
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 256), b""):
            digest.update(chunk)
    return digest.hexdigest()


class TrialLog:
    def __init__(self, folder, settings, camera, task_id, plugin, *, dry_run=True):
        self.root = Path(folder)
        self.archive = Path(str(self.root) + ".zip")
        if self.archive.exists():
            raise FileExistsError(self.archive)
        self.root.mkdir(parents=True, exist_ok=False)
        self.files = []
        self.streams = {}
        self.stack = ExitStack()
        self.closed = False
        self.calib = hashlib.sha256(encode(camera).encode()).hexdigest()
        with ExitStack() as cleanup:
            cleanup.callback(self.stack.close)
            weight = settings.weight or os.getenv("GLASS_WEIGHT")
            meta = dict(dry_run=dry_run, task_id=task_id, camera=camera, calib_id=self.calib,
                        plugin_sha256=_sha(plugin), weight_sha256=_sha(Path(weight).expanduser() if weight else None))
            # 巡检插件的入口可能未变，线段策略在同目录的辅助文件中更新。
            if plugin and Path(plugin).is_file():
                meta["quad_extract_sha256"] = _sha(Path(plugin).with_name("quad_extract.py"))
            for filename, data in (("config.json", asdict(settings)), ("run.json", meta)):
                self._open(filename).write(encode(data) + "\n")
            for name in ("detection", "pose", "geometry", "events"):
                self.streams[name] = self._open(name + ".jsonl")
            self.timing = csv.writer(self._open("timing.csv"))
            self.timing.writerow(("seq", "t_cap", "inference_ms", "processing_ms", "injected_ms",
                                  "source_seq", "source_age_ms", "rejected_packets"))
            cleanup.pop_all()

    def _open(self, filename):
        self.files.append(filename)
        return self.stack.enter_context((self.root / filename).open("x", encoding="utf-8", newline="", buffering=1))

    def event(self, seq, stamp, name, **details):
        self.streams["events"].write(encode(dict(seq=seq, t_cap=stamp, event=name, **details)) + "\n")

    def frame(self, state, pose, detection, elapsed_ms, delay_s):
        seq, t = state["seq"], state["t"]
        info = dict(seq=seq, t_cap=t, attempt=state["attempt"])
        for name, values in (("detection", detection), ("pose", pose), ("geometry", state)):
            self.streams[name].write(encode(dict(info, **values)) + "\n")
        self.timing.writerow((seq, t, detection.get("inference_ms"), round(elapsed_ms, 4), 1000. * delay_s,
                              state["source_seq"], state["age_ms"], state["rejected"]))

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.stack.close()
        with zipfile.ZipFile(self.archive, "x", compression=zipfile.ZIP_DEFLATED) as archive:
            for filename in self.files:
                archive.write(self.root / filename, filename)
