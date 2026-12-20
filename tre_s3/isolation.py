"""Launch a single-file estimator with an explicit numeric input allowlist."""
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from .plan import sha

PUBLIC = ("t", "z", "offset", "radius", "points", "card")
TRAINING = ("fi", "force", "mi", "motion", "visible")


class Runner:
    def __init__(self, dest, cfg):
        self.cwd = dest
        self.cwd.mkdir()
        self.script = self.cwd / "candidate.py"
        with self.script.open("xb") as stream:
            stream.write(Path(__file__).with_name("candidate.py").read_bytes())
        self.digest = sha(self.script)
        self.settings = cfg["fit"]
        self.timeout = cfg["criteria"]["timeout_s"]

    def call(self, action, rows, **params):
        fields = PUBLIC + TRAINING if action == "train" else PUBLIC
        if sha(self.script) != self.digest:
            raise ValueError("Candidate changed after lock")
        header = dict(action=action, count=len(rows), fit=self.settings, **params)
        arrays = {}
        for i, row in enumerate(rows):
            if set(row) != set(fields):
                raise ValueError("Forbidden or missing candidate input")
            for k in fields:
                v = np.asarray(row[k])
                if v.dtype.kind not in "biuf":
                    raise ValueError("Only numeric arrays may cross the candidate boundary")
                arrays[f"{i}_{k}"] = v
        buf = BytesIO()
        np.savez(buf, **arrays)
        payload = json.dumps(header, allow_nan=False).encode() + b"\n" + buf.getvalue()
        env = {k: v for k, v in os.environ.items() if k.upper() in {"SYSTEMROOT", "WINDIR", "PATH"}}
        env.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
        p = subprocess.run([sys.executable, "-I", "-B", self.script.name], input=payload,
                           env=env, cwd=self.cwd, capture_output=True, timeout=self.timeout)
        if action == "guard":
            return p.returncode != 0 and b"PermissionError: Worker cannot access files" in p.stderr
        if p.returncode:
            raise RuntimeError(p.stderr.decode(errors="replace"))
        with np.load(BytesIO(p.stdout), allow_pickle=False) as f:
            if action == "train":
                return json.loads(str(f["model"]))
            return {k: f[k] for k in f.files}
