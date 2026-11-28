import subprocess
from pathlib import Path

out = Path("scratch/test_edge.png").resolve()
if out.exists():
    out.unlink()

edge_path = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
cmd = [
    edge_path,
    "--headless=new",
    f"--screenshot={str(out)}",
    "--window-size=1280,720",
    "data:text/html,<html><body style='background:red;'><h1>Edge Headless</h1></body></html>",
]
res = subprocess.run(cmd, capture_output=True, text=True)
print("Return code:", res.returncode)
print("Exists:", out.exists(), "Size:", out.stat().st_size if out.exists() else 0)
