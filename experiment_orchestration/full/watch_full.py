import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
R = Path(os.environ.get("SKILL_SP_OUTPUT_DIR", str(SRC / "outputs/qwen-qer-maintained"))).resolve()
sys.path.insert(0, str(SRC))
import full_run_audit as a

pid = a.read(R / "PROCESS.json")["pid"]
last = None
history = a.read(R / "PHASE_HISTORY.json") if (R / "PHASE_HISTORY.json").exists() else []
while True:
    try:
        s = a.read(R / "STATUS.json")
        d = a.read(R / "DETAIL_PHASE.json") if (R / "DETAIL_PHASE.json").exists() else {}
    except (FileNotFoundError, json.JSONDecodeError):
        time.sleep(10)
        continue
    try:
        alive = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        alive = False
        s = a.read(R / "STATUS.json")
    phase = d.get("phase", s["phase"])
    log = Path(s.get("log", "/nonexistent"))
    content = log.read_text(errors="replace") if log.exists() else ""
    steps = re.findall(r"\bStep (\d+)\b", content)
    source_log = str(log)
    runner_ids = re.findall(r"Runner pid=(\d+)", content)
    if runner_ids:
        for raw in Path("/tmp/ray/session_latest/logs").glob(f"worker-*-{runner_ids[-1]}.out"):
            rawcontent = raw.read_text(errors="replace")
            rawsteps = re.findall(r"\bStep (\d+)\b", rawcontent)
            if len(rawsteps) >= len(steps):
                content = rawcontent
                steps = rawsteps
                source_log = str(raw)
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader"],
        check=False,
        capture_output=True,
        text=True,
    ).stdout
    monitor = {
        "utc": a.now(),
        "phase": phase,
        "coordinator_phase": s["phase"],
        "round": s["current_round"],
        "step": int(steps[-1]) if steps else None,
        "coordinator_alive": alive,
        "gpu": gpu,
        "source_log": source_log,
        "tail": content[-1400:],
        "nonfinite_metric_detected": bool(re.search(r":\s*(?:nan|[+-]?inf)\b", content, re.IGNORECASE)),
    }
    a.write(R / "LIVE_MONITOR.json", monitor)
    if phase != last:
        history.append({"utc": a.now(), "phase": phase, "round": s["current_round"]})
        a.write(R / "PHASE_HISTORY.json", history)
        last = phase
    if s["phase"] == "finished":
        a.write(
            R / "WATCHER_COMPLETION.json",
            {"utc": a.now(), "observed_finished": True, "finalizer": a.read(R / "FINALIZE_STATUS.json")},
        )
        break
    if s["phase"] == "failed" or not alive:
        a.write(
            R / "MONITOR_ALERT.json",
            {
                "utc": a.now(),
                "phase": phase,
                "error": s.get("error", "coordinator exited before full V5"),
                "coordinator_alive": alive,
                "complete": False,
            },
        )
        break
    time.sleep(10)
