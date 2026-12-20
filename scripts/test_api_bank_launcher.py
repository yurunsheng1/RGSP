"""CPU-only regression tests for the packaged Qwen API-Bank launch path."""

import json
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import full_run_audit as audit
from skill_library.library import ensure_skill_library, load_skill_library

ROOT = Path(__file__).resolve().parents[1]


class LauncherTests(unittest.TestCase):
    def test_dry_run_from_another_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "base model"
            model.mkdir()
            (model / "config.json").write_text("{}")
            output = Path(tmp) / "new run"
            data = Path(tmp) / "custom API-Bank"
            cmd = ["bash", ROOT / "scripts/launch_qwen_api_bank_projection.sh", "--dry-run", model, output]
            env = dict(os.environ, SKILL_SP_PYTHON=sys.executable, API_BANK_DATA_DIR=str(data))
            plan = json.loads(subprocess.check_output(cmd, env=env, cwd=tmp, text=True))
            self.assertEqual(plan["env"]["API_BANK_DATA_DIR"], str(data.resolve()))
            self.assertEqual(plan["env"]["SKILL_SP_SOLVER_GRADIENT_METHOD"], "retention_projection")
            self.assertEqual(plan["env"]["SKILL_SP_RETENTION_MODE"], "qer_maintained")
            self.assertFalse(output.exists())
            output.mkdir()
            (output / "existing").touch()
            self.assertNotEqual(
                subprocess.run(cmd, env=env, cwd=tmp, capture_output=True, check=False).returncode, 0
            )

    def test_packaged_prompts_and_skills(self):
        for name in ("skill_questioner", "tool_call_solver"):
            prompt = ROOT / "examples/format_prompt" / (name + ".jinja")
            self.assertIn(name + "_format", prompt.read_text())
        with tempfile.TemporaryDirectory() as tmp:
            path = ensure_skill_library(str(Path(tmp) / "skills.json"))
            skills = load_skill_library(path)
            self.assertEqual(len(skills), 15)
            self.assertTrue(all(s["example"] for s in skills))

    def test_projection_enabled_without_a_conflict(self):
        metrics = {
            "actor/retention_projection_enabled": 1,
            "actor/retention_projection_applied": 0,
            "actor/cagrad_normalized": 0,
        }
        self.assertEqual(audit.projection_metrics(metrics)["actor/retention_projection_applied"], 0)
        with self.assertRaises(ValueError):
            audit.projection_metrics({**metrics, "actor/retention_nll_add_enabled": 1})

    def test_rank_waves(self):
        memory = runpy.run_path(str(ROOT / "verl/utils/cpu_memory.py"))
        for rank in range(5):
            events = []
            result = memory["run_in_rank_waves"](
                lambda events=events: len(events),
                rank=rank,
                world_size=5,
                barrier=lambda events=events: events.append("barrier"),
                ranks_per_batch=2,
            )
            self.assertEqual(result, rank // 2)
            self.assertEqual(len(events), 3)

    def test_monitor_terminal_states(self):
        for phase, receipt in (("finished", "WATCHER_COMPLETION.json"), ("failed", "MONITOR_ALERT.json")):
            with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, SKILL_SP_OUTPUT_DIR=tmp):
                root = Path(tmp)
                audit.write(root / "PROCESS.json", {"pid": os.getpid()})
                audit.write(root / "STATUS.json", {"phase": phase, "current_round": 5})
                if phase == "finished":
                    audit.write(root / "FINALIZE_STATUS.json", {"returncode": 0})
                with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, stdout="")):
                    runpy.run_path(str(ROOT / "experiment_orchestration/full/watch_full.py"))
                self.assertTrue((root / receipt).exists())
                self.assertEqual(audit.read(root / "LIVE_MONITOR.json")["phase"], phase)


if __name__ == "__main__":
    unittest.main()
