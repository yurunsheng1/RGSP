"""CPU regression gates for the S infra/finite-pool experiment."""
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


def main():
    patterns=['test_single_pass*.py','test_induction_resume.py','test_dynamic_solver_pool.py',
        'test_logical*.py','test_zebra_parallel_eval.py','test_solver_cagrad.py',
        'test_retention_projection.py','test_questioner_gpu_sharing.py','test_solver_dynamic_dispatch.py',
        'test_rollout_only.py','test_s_infra_monitor.py','test_parallel_retention.py',
        'test_engine_pool_rendezvous.py','test_zebra_run_configuration.py','test_zebra_launch_scripts.py',
        'test_solver_finalization.py']
    loader=unittest.TestLoader()
    suite=unittest.TestSuite(loader.discover(str(ROOT/'tests'),pattern=p) for p in patterns)
    result=unittest.TextTestRunner(verbosity=1).run(suite)
    report={'tests':result.testsRun,'errors':len(result.errors),'failures':len(result.failures),
        'passed':result.wasSuccessful(),'patterns':patterns,
        'excluded_existing_failures':'test_forgetting_retention.py is outside this configuration'}
    (Path(sys.argv[1])/'unit_tests.json').write_text(json.dumps(report,indent=2)+'\n')
    if not result.wasSuccessful():raise SystemExit(1)


if __name__=='__main__':main()
