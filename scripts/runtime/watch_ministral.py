#!/usr/bin/env python3
"""Persistent local watcher for the allocated node and minimal round messages."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ACTIVE = ROOT / '.runtime/ministral_active_run.json'


def main():
    active = json.loads(ACTIVE.read_text())
    run = Path(active['run_dir'])
    (run / 'watcher.pid').write_text(str(os.getpid()) + '\n')
    last_size = -1
    last_progress = time.monotonic()
    last_alert = 0.0
    while True:
        log = run / 'train.log'
        size = log.stat().st_size if log.exists() else 0
        if size != last_size:
            last_size = size
            last_progress = time.monotonic()
        notifications = set(run.glob('round_*_complete.json')) | set(run.glob('round_*_notification_pending.json'))
        attempted_rounds = set()
        for stamp in sorted(notifications):
            if not stamp.exists():
                continue
            try:
                record = json.loads(stamp.read_text())
            except (OSError, json.JSONDecodeError):
                continue  # Shared filesystem may expose a partially written record.
            if not record.get('notified') and record['round'] not in attempted_rounds:
                attempted_rounds.add(record['round'])
                subprocess.run([sys.executable, str(ROOT / 'scripts/runtime/notify_round.py'),
                                '--round', str(record['round']), '--model', record['model']],
                               env={**os.environ, 'STORAGE_PATH': str(run / 'Skill-SP')}, check=False)
        status = {'run_dir': str(run), 'log_bytes': size, 'last_check_epoch': time.time(),
                  'seconds_without_log_progress': int(time.monotonic() - last_progress),
                  'completed_rounds': len(list(run.glob('round_*_complete.json')))}
        (run / 'monitor.json').write_text(json.dumps(status, indent=2) + '\n')
        if (run / 'exit_code').exists():
            status['exit_code'] = int((run / 'exit_code').read_text().strip())
            (run / 'monitor.json').write_text(json.dumps(status, indent=2) + '\n')
            if (not list(run.glob('round_*_notification_pending.json'))
                    and all(json.loads(p.read_text()).get('notified') for p in run.glob('round_*_complete.json'))):
                return
        if time.monotonic() - last_progress > 1800 and time.monotonic() - last_alert > 1800:
            subprocess.run([sys.executable, str(ROOT / 'scripts/runtime/notify_feishu.py'),
                            'Ministral-3-8B 日志已 30 分钟无更新，需要检查训练状态。'], check=False)
            last_alert = time.monotonic()
        time.sleep(30)


if __name__ == '__main__':
    main()
