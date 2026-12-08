"""CPU-only lifecycle tests; no training or notification is performed."""
import importlib.util
import hashlib
import json
import os
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[2]

def coordinator(output, timeout=None):
    env = {
        "SKILL_SP_OUTPUT_DIR": str(output), "QWEN3_4B_MODEL_PATH": "/mock/model",
        "LOGICAL_SKILL_SP_ZEBRA_DATASET_PATH": "/mock/dataset",
    }
    if timeout is not None:
        env["ZEBRA_EVAL_TIMEOUT_SECONDS"] = str(timeout)
    with patch.dict(os.environ, env, clear=True):
        spec = importlib.util.spec_from_file_location("zebra_test_coordinator", ROOT / "experiment_orchestration/zebra/run_full.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module

class RecoveryTests(unittest.TestCase):
    def test_q2_postprocess_never_repeats_updates_or_overwrites_parent_request(self):
        with tempfile.TemporaryDirectory() as temp:
            module = coordinator(temp)
            module.SKIP_BASELINE_EVAL = True
            module.EVAL_ASYNC = True
            audit = Path(temp) / 'audit'; audit.mkdir()
            for role in ('q', 's'):
                (audit / f'{role}1_TRAINING_ACCEPTANCE.json').write_text(json.dumps({'model': f'/{role}1'}))
            (audit / 'S1_EVAL_ACCEPTANCE.json').write_text(json.dumps({'model': '/s1'}))
            request = {'solver_parent': '/s1', 'questioner_parent': '/q1', 'preserve': True}
            (audit / 'round2_REQUEST.json').write_text(json.dumps(request))
            stage = Path(temp) / 'Skill-SP/models/qwen3-4b-ins_skill_logical_questioner_v2'
            stage.mkdir(parents=True)
            with patch.object(sys, 'argv', ['run_full.py', '--resume-round', '2', '--resume-questioner-postprocess']), \
                 patch.object(module, 'accepted_parent', side_effect=lambda i, role: f'/{role}{i}'), \
                 patch.object(module, 'replay'), \
                 patch.object(module, 'Evaluations', return_value=MagicMock()), \
                 patch.object(module, 'acceptance', return_value='/q2') as acceptance, \
                 patch.object(module, 'execute', side_effect=[None, RuntimeError('S2 reached')]) as execute, \
                 patch.dict(os.environ, clear=False):
                with self.assertRaisesRegex(RuntimeError, 'S2 reached'):
                    module.main()
            calls = execute.call_args_list
            self.assertEqual([c.args[0] for c in calls], ['q2_postprocess', 's2'])
            self.assertIn('experiment_orchestration.zebra.questioner_finalize', calls[0].args[1])
            self.assertNotIn('skill_logical_questioner_train_penalty.sh', str(calls))
            self.assertEqual(json.loads((audit / 'round2_REQUEST.json').read_text()), request)
            acceptance.assert_called_once_with(2, 'q')

    def test_q1_recovery_resubmits_partial_async_base_without_erasing_results(self):
        with tempfile.TemporaryDirectory() as temp:
            module = coordinator(temp)
            module.EVAL_ASYNC = True
            audit = Path(temp) / 'audit'; audit.mkdir()
            (audit / 'INITIAL_SKILLS.json').write_text('{}')
            directory = Path(temp) / 'evaluations/Base'; directory.mkdir(parents=True)
            (directory / 'status.json').write_text(json.dumps({
                'phase': 'failed', 'resources_released': True, 'model': '/mock/model'}))
            partial = directory / 'saved_puzzle.json'; partial.write_text('saved')
            manager = MagicMock()
            with patch.object(sys, 'argv', ['run_full.py', '--resume-before-q1']), \
                 patch.dict(os.environ, clear=False), \
                 patch.dict(sys.modules, {'logical_reasoning.skills': MagicMock()}), \
                 patch.object(module, 'Evaluations', return_value=manager), \
                 patch.object(module, 'replay') as replay, \
                 patch.object(module, 'execute', side_effect=RuntimeError('Q1 reached')) as execute:
                with self.assertRaisesRegex(RuntimeError, 'Q1 reached'): module.main()
            manager.submit.assert_called_once_with('Base', '/mock/model')
            replay.assert_not_called()
            self.assertEqual(execute.call_args.args[0], 'q1')
            self.assertEqual(partial.read_text(), 'saved')

    def test_round_five_restores_parents_and_retries_missing_s4_eval(self):
        with tempfile.TemporaryDirectory() as temp:
            module = coordinator(temp)
            module.SKIP_BASELINE_EVAL = True
            module.EVAL_ASYNC = True
            module.E['LOGICAL_SKILL_SP_CONFIG_STATS_ENABLED'] = '0'
            audit = Path(temp) / 'audit'; audit.mkdir()
            for i in range(1, 5):
                for role in ('q', 's'):
                    (audit / f'{role}{i}_TRAINING_ACCEPTANCE.json').write_text(
                        json.dumps({'model': f'/{role}{i}'}))
                if i < 4:
                    (audit / f'S{i}_EVAL_ACCEPTANCE.json').write_text(json.dumps({'model': f'/s{i}'}))
            manager = MagicMock()
            with patch.object(sys, 'argv', ['run_full.py', '--resume-round', '5']), \
                 patch.object(module, 'accepted_parent', side_effect=lambda i, role: f'/{role}{i}') as parents, \
                 patch.object(module, 'validate_hf_checkpoint'), \
                 patch.object(module, 'replay') as replay, \
                 patch.object(module, 'Evaluations', return_value=manager), \
                 patch.object(module, 'execute', side_effect=RuntimeError('reached q5')) as execute, \
                 patch.dict(os.environ, clear=False):
                with self.assertRaisesRegex(RuntimeError, 'reached q5'): module.main()
            self.assertEqual(parents.call_count, 2)
            self.assertEqual(replay.call_count, 3)
            manager.submit.assert_called_once_with('S4', '/s4', completion=(4, '/q4'))
            self.assertEqual(execute.call_args.args[0], 'q5')
            request = json.loads((audit / 'round5_REQUEST.json').read_text())
            self.assertEqual((request['solver_parent'], request['questioner_parent']), ('/s4', '/q4'))

    def test_accepted_parent_restores_without_ray_logs(self):
        with tempfile.TemporaryDirectory() as temp:
            module = coordinator(temp)
            audit = Path(temp) / 'audit'; audit.mkdir()
            logs = Path(temp) / 'logs'; logs.mkdir()
            (logs / 's4.log').write_text('historical console without forwarded metrics')
            receipt = dict(role='s', round=4, finite_metrics=True, model='/accepted/s4',
                log_sha256=module.sha(logs / 's4.log'), model_bytes=42)
            (audit / 's4_TRAINING_ACCEPTANCE.json').write_text(json.dumps(receipt))
            with patch.object(module, 'validate_hf_checkpoint', return_value={'model_bytes': 42}):
                self.assertEqual(module.accepted_parent(4, 's'), '/accepted/s4')
                (logs / 's4.log').write_text('changed')
                with self.assertRaises(AssertionError): module.accepted_parent(4, 's')

    def test_retention_resume_reuses_pool_and_sets_reparse_only_for_s1(self):
        with tempfile.TemporaryDirectory() as temp:
            module = coordinator(temp)
            audit = Path(temp) / 'audit'
            audit.mkdir()
            raw = Path(temp) / 'base.json'
            raw.write_text('{}')
            digest = hashlib.sha256(raw.read_bytes()).hexdigest()
            (audit / 'Base_EVAL_ACCEPTANCE.json').write_text(json.dumps({
                'model': '/mock/model', 'raw_scores_replayed': True, 'path': str(raw), 'sha256': digest,
            }))
            (audit / 'S1_POOL_RECOVERY_ACCEPTANCE.json').write_text(json.dumps({
                'qer': str(Path(temp) / 'Skill-SP/models/qwen3-4b-ins_skill_logical_questioner_v1/global_step_3/actor/huggingface'),
                'solver_parent': '/mock/model', 'pool_size': 1920, 'completed_solver_updates': 0,
                'files': [{'path': str(raw), 'sha256': digest}],
            }))
            flags = ['run_full.py', '--resume-after-q1', '--reuse-prepared-s1', '--resume-retention-s1']
            with patch.object(sys, 'argv', flags), patch.dict(os.environ, clear=False), \
                 patch.dict(sys.modules, {'logical_reasoning.skills': MagicMock()}), \
                 patch.object(module, 'acceptance', return_value='/trained/q1'), \
                 patch.object(module, 'replay'), \
                 patch.object(module, 'execute', side_effect=RuntimeError('S1 reached')) as execute:
                with self.assertRaisesRegex(RuntimeError, 'S1 reached'):
                    module.main()
            self.assertEqual(execute.call_args.args[0], 's1')
            self.assertEqual(module.E['LOGICAL_SKILL_SP_REUSE_SOLVER_V1_POOL'], '1')
            self.assertEqual(module.E['LOGICAL_SKILL_SP_RESUME_RETENTION_PROPOSALS'], '1')

    def test_after_q1_resume_skips_completed_base_and_questioner(self):
        with tempfile.TemporaryDirectory() as temp:
            module = coordinator(temp)
            audit = Path(temp) / 'audit'
            audit.mkdir()
            raw = Path(temp) / 'base.json'
            raw.write_text('{}')
            (audit / 'Base_EVAL_ACCEPTANCE.json').write_text(json.dumps({
                'model': '/mock/model', 'raw_scores_replayed': True, 'path': str(raw),
                'sha256': hashlib.sha256(raw.read_bytes()).hexdigest(),
            }))
            with patch.object(sys, 'argv', ['run_full.py', '--resume-after-q1']), \
                 patch.dict(os.environ, clear=False), \
                 patch.dict(sys.modules, {'logical_reasoning.skills': MagicMock()}), \
                 patch.object(module, 'acceptance', return_value='/trained/q1') as acceptance, \
                 patch.object(module, 'replay') as replay, \
                 patch.object(module, 'execute', side_effect=RuntimeError('S1 reached')) as execute:
                with self.assertRaisesRegex(RuntimeError, 'S1 reached'):
                    module.main()
            acceptance.assert_called_once_with(1, 'q')
            replay.assert_called_once_with('Base', '/mock/model')
            self.assertEqual(execute.call_args.args[0], 's1')
            self.assertEqual(module.STATE['completed'], ['base_eval', 'q1'])
            self.assertNotIn('LOGICAL_SKILL_SP_WAIT_FOR_BASE_RESULT', module.E)
            self.assertEqual(module.E['CUDA_VISIBLE_DEVICES'], '0,1,2,3,4,5,6,7')

    def test_q1_resume_reuses_verified_base_without_generation(self):
        with tempfile.TemporaryDirectory() as temp:
            module = coordinator(temp)
            audit = Path(temp) / "audit"
            audit.mkdir()
            raw = Path(temp) / "base_results.json"
            raw.write_text('{"results": []}')
            (audit / "Base_EVAL_ACCEPTANCE.json").write_text(json.dumps({
                "model": "/mock/model", "raw_scores_replayed": True,
                "path": str(raw), "sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
            }))
            (audit / "INITIAL_SKILLS.json").write_text('{}')
            with patch.object(sys, "argv", ["run_full.py", "--resume-before-q1"]), \
                 patch.dict(os.environ, clear=False), \
                 patch.dict(sys.modules, {"logical_reasoning.skills": MagicMock()}), \
                 patch.object(module, "replay") as replay, \
                 patch.object(module, "execute", side_effect=RuntimeError("Q1 reached")) as execute:
                with self.assertRaisesRegex(RuntimeError, "Q1 reached"):
                    module.main()
            replay.assert_called_once_with("Base", "/mock/model")
            self.assertEqual(execute.call_args.args[0], "q1")
            self.assertEqual(module.STATE["completed"], ["base_eval"])
            raw.write_text('{"results": ["changed"]}')
            with patch.object(sys, "argv", ["run_full.py", "--resume-before-q1"]), \
                 patch.dict(os.environ, clear=False), \
                 patch.dict(sys.modules, {"logical_reasoning.skills": MagicMock()}), \
                 patch.object(module, "replay") as replay, \
                 patch.object(module, "execute") as execute:
                with self.assertRaisesRegex(AssertionError, "Base result checksum changed"):
                    module.main()
            replay.assert_not_called()
            execute.assert_not_called()

    def test_default_limit_and_protocol_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            module = coordinator(temp)
            self.assertEqual(module.EVAL_TIMEOUT_SECONDS, 43200)
            self.assertEqual(module.E["LOGICAL_SKILL_SP_BENCHMARK_NUM_SAMPLES"], "8")
            self.assertEqual(module.E["LOGICAL_SKILL_SP_BENCHMARK_TEMPERATURE"], "1")
            self.assertEqual(module.E["LOGICAL_SKILL_SP_BENCHMARK_MAX_TOKENS"], "12288")
            self.assertEqual(module.E["LOGICAL_SKILL_SP_SOLVER_GRADIENT_METHOD"], "retention_projection")

    def test_timeout_is_configurable_and_positive(self):
        with tempfile.TemporaryDirectory() as temp:
            self.assertEqual(coordinator(temp, 14400).EVAL_TIMEOUT_SECONDS, 14400)
            for value in (0, -1):
                with self.assertRaises(ValueError):
                    coordinator(temp, value)

    def test_timeout_waits_for_terminated_child(self):
        with tempfile.TemporaryDirectory() as temp:
            module = coordinator(temp)
            (Path(temp) / "logs").mkdir()
            child = MagicMock(pid=12345)
            child.poll.return_value = None
            with patch.object(module.subprocess, "Popen", return_value=child), patch.object(module.time, "monotonic", side_effect=[0, 4, 4]), patch.object(module.os, "killpg") as kill:
                with self.assertRaisesRegex(RuntimeError, "base_eval timeout after 3 seconds"):
                    module.execute("base_eval", ["mock"], timeout=3)
            kill.assert_called_once_with(12345, module.signal.SIGTERM)
            child.wait.assert_called_once_with(timeout=30)

if __name__ == "__main__":
    unittest.main()
