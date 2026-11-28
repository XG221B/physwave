"""Launch the locally installed R with the project library when present."""
import os
from pathlib import Path
import shutil
import subprocess


def run_r(script, *args, single_thread=False):
    binary = os.environ.get("RSCRIPT") or shutil.which("Rscript")
    if not binary and os.name == "nt":
        import winreg
        for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            try:
                with winreg.OpenKey(hive, r"SOFTWARE\R-core\R") as key:
                    root = Path(winreg.QueryValueEx(key, "InstallPath")[0])
                binary = next(str(p) for p in (root / "bin/Rscript.exe", root / "bin/x64/Rscript.exe") if p.is_file())
                break
            except (OSError, StopIteration):
                continue
    if not binary:
        raise FileNotFoundError("Install R and add Rscript to PATH, or set RSCRIPT to its executable.")
    env = os.environ.copy()
    if single_thread:
        for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            env[name] = "1"
    lib = Path(__file__).resolve().parents[1] / ".r_lib"
    if lib.is_dir():
        env["R_LIBS"] = os.pathsep.join(filter(None, (str(lib), env.get("R_LIBS"))))
    if os.name == "nt" and env.get("LC_ALL", "") in ("C.UTF-8", "C.utf8"):
        env["LC_ALL"] = env["LANG"] = "English_United States.utf8"
    return subprocess.run([binary, "--vanilla", str(script), *map(str, args)], env=env, check=True)
