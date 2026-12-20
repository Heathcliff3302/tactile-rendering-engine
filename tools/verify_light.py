"""Test a clean source copy with only the specified external profile."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

SOURCE = Path(__file__).resolve().parents[1]
PACKAGES = ("tre_config", "world", "contact_field", "episode_contract", "benchmark", "forward_models", "synth")

# -I ignores user-site and PYTHONPATH. Refuse attempts to open other project files,
# including adjacent checkouts. Allow only this fresh copy and the Python installation.
BOOT = """
from pathlib import Path
import os, runpy, sys
root = Path.cwd().resolve()
project = Path(sys.argv[1]).resolve()
venv = Path(sys.prefix).resolve()
profile = Path(sys.argv[2]).resolve()
def audit(event, args):
    if event not in ('open', 'os.listdir', 'os.scandir') or not args or not isinstance(args[0], (str, bytes)):
        return
    p = Path(os.fsdecode(args[0])).resolve()
    if p != profile and p.is_relative_to(project) and not p.is_relative_to(root) and not p.is_relative_to(venv):
        raise PermissionError('access outside isolated copy')
sys.addaudithook(audit)
sys.path.insert(0, str(root))
sys.argv = ['benchmark.check_scene']
runpy.run_module('benchmark.check_scene',run_name='__main__')
"""


def main():
    sys.path.insert(0, str(SOURCE))
    from tre_config import profile_path
    profile = profile_path()
    parent = SOURCE / ".pytest_cache"
    parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        base = Path(tmp)
        for name in PACKAGES:
            (base / name).mkdir()
            for p in (SOURCE / name).glob("*.py"):
                shutil.copyfile(p, base / name / p.name)
        env = {k: v for k, v in os.environ.items()
               if k.upper() in {"SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATH", "HOME", "USERPROFILE"}}
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["TRE_PROFILE"] = str(profile)
        command = [sys.executable, "-I", "-B", "-c", BOOT, str(SOURCE.parent), str(profile)]
        result = subprocess.run(command, env=env, cwd=base, text=True, stdout=subprocess.PIPE, check=True)
        report = json.loads(result.stdout)
        # No cached geometry or installed project package may replace the missing profile.
        del env["TRE_PROFILE"]
        bad = subprocess.run(command, env=env, cwd=base, capture_output=True, text=True)
        if not bad.returncode or "ProfileError" not in bad.stderr or "TRE_PROFILE" not in bad.stderr:
            raise RuntimeError("missing profile was not explicitly rejected", bad.stderr)
        report["missing_profile_rejected"] = True
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
