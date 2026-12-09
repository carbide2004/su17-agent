"""A4 Automated Multi-GPU Exam Runner for SU17 Agent (L2 smoke & L3 full regression).

Runs on 5090, 5000pro, or A800. Manages one shared Qwen vLLM server and fans out SITL trials
across idle GPU(s) in parallel, drives multi-turn conversations (including mid-turn `report`
streaming and 2-turn disambiguation), verifies normal landing + zero collisions via grade_exam.py,
optionally renders captioned demo.mp4 per trial, and writes exam-summary.json + exam-summary.md.

Usage (on server):
  python -B eval/run_exam.py --suite l2 --repeats 1 --render --out-dir /nvme3/haowen/px4-pegasus/runs/su17-agent-exam-l2
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import queue
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
for sub in (ROOT / 'eval', ROOT / 'integrations'):
    if str(sub) not in sys.path:
        sys.path.insert(0, str(sub))

from grade_exam import build_judge_prompt, call_llm_judge, grade_hard_rules


HOST_CONFIG = {
    'ubuntu-SYS-522GA-NRT': dict(
        root=Path('/data3/haowen/px4-pegasus'),
        model_run=Path('/data3/haowen/px4-pegasus/runs/iris-model-cu129-SCitvO'),
        action_timeout=60,
        body_timeout=25,
        sitl_ready_timeout=300,
        turn_timeout=480,
    ),
    'pro-5000': dict(
        root=Path('/data2/haowen/px4-pegasus'),
        model_run=Path('/data2/haowen/px4-pegasus/runs/su17-model-cu129'),
        action_timeout=60,
        body_timeout=25,
        sitl_ready_timeout=300,
        turn_timeout=480,
    ),
    'ubun': dict(
        root=Path('/nvme3/haowen/px4-pegasus'),
        model_run=Path('/nvme3/haowen/px4-pegasus/runs/su17-model-a800'),
        action_timeout=120,
        body_timeout=45,
        sitl_ready_timeout=540,
        turn_timeout=720,
    ),
}


def read_code_version(stage_src: Path, bank: dict | None = None) -> dict:
    """Read VERSION.json from staged bundle or fall back to live git metadata."""
    ver_file = stage_src / 'VERSION.json'
    if ver_file.is_file():
        try:
            info = json.loads(ver_file.read_text(encoding='utf-8'))
            if isinstance(info, dict):
                return info
        except ValueError:
            pass
    info = dict(git_commit='unknown', git_short='unknown', git_branch='unknown', git_describe='unknown', dirty=None)
    try:
        def _git(*args):
            return subprocess.check_output(['git', '-C', str(stage_src), *args],
                                           stderr=subprocess.DEVNULL, text=True).strip()
        info['git_commit'] = _git('rev-parse', 'HEAD')
        info['git_short'] = _git('rev-parse', '--short', 'HEAD')
        info['git_branch'] = _git('rev-parse', '--abbrev-ref', 'HEAD')
        info['git_describe'] = _git('describe', '--tags', '--always')
        info['dirty'] = bool(_git('status', '--porcelain', '--untracked-files=no'))
    except Exception:
        pass
    if bank:
        info['exam_bank'] = f"{bank.get('name', 'unknown')}@{bank.get('version', '?')}"
    return info


def select_tasks(bank: dict, *, suite: str = 'l2', task_ids: list[str] | None = None) -> list[dict]:
    tasks = bank['tasks']
    if task_ids:
        wanted = set(task_ids)
        selected = [t for t in tasks if t['id'] in wanted]
        missing = wanted - {t['id'] for t in selected}
        if missing:
            raise ValueError(f'Unknown task ids: {sorted(missing)}')
        return selected
    if suite == 'l2':
        return [t for t in tasks if t.get('l2_smoke')]
    if suite == 'l3':
        return list(tasks)
    raise ValueError(f'Unknown suite: {suite!r}')


def summarize_exam(
    batch_name: str,
    suite: str,
    repeats: int,
    trial_reports: list[dict],
    *,
    code_version: dict | None = None,
) -> tuple[dict, str]:
    total = len(trial_reports)
    passed = sum(1 for r in trial_reports if r.get('passed'))
    hard_passed = sum(1 for r in trial_reports if r.get('hard_passed'))
    sem_passed = sum(1 for r in trial_reports if r.get('semantic_passed', True))
    sem_scores = [float(r.get('semantic_score', 1.0)) for r in trial_reports]
    land_ok = sum(1 for r in trial_reports if (r.get('details') or {}).get('landing', {}).get('passed'))
    zero_col = sum(1 for r in trial_reports if (r.get('details') or {}).get('collision', {}).get('collision') is False)
    error_dist = Counter()
    by_task: dict[str, list[dict]] = {}
    for r in trial_reports:
        by_task.setdefault(r['task_id'], []).append(r)
        for tag in r.get('error_tags') or []:
            error_dist[tag] += 1

    per_task = []
    for tid, arr in sorted(by_task.items()):
        p = sum(1 for r in arr if r.get('passed'))
        hp = sum(1 for r in arr if r.get('hard_passed'))
        sp = sum(1 for r in arr if r.get('semantic_passed', True))
        clears = [r['details']['collision']['min_clearance_m'] for r in arr
                  if (r.get('details') or {}).get('collision', {}).get('min_clearance_m') is not None]
        sem_matched = sum(int((r.get('semantic') or {}).get('matched', 0)) for r in arr)
        sem_total = sum(int((r.get('semantic') or {}).get('total', 0)) for r in arr)
        per_task.append(dict(
            task_id=tid,
            domain_scenario=arr[0].get('domain_scenario', ''),
            trials=len(arr),
            passed=p,
            hard_passed=hp,
            semantic_passed=sp,
            semantic_matched=sem_matched,
            semantic_total=sem_total,
            pass_rate=round(p / len(arr), 4) if arr else 0.0,
            min_clearance_m=round(min(clears), 3) if clears else None,
            error_tags=dict(Counter(tag for r in arr for tag in (r.get('error_tags') or []))),
        ))

    summary = dict(
        batch=batch_name,
        code_version=code_version or {},
        suite=suite,
        repeats=repeats,
        total_trials=total,
        passed_trials=passed,
        hard_passed_trials=hard_passed,
        semantic_passed_trials=sem_passed,
        pass_rate=round(passed / total, 4) if total else 0.0,
        hard_pass_rate=round(hard_passed / total, 4) if total else 0.0,
        semantic_pass_rate=round(sem_passed / total, 4) if total else 0.0,
        avg_semantic_score=round(sum(sem_scores) / len(sem_scores), 4) if sem_scores else 0.0,
        landing_verified_rate=round(land_ok / total, 4) if total else 0.0,
        zero_collision_rate=round(zero_col / total, 4) if total else 0.0,
        error_distribution=dict(error_dist.most_common()),
        per_task=per_task,
        trials=trial_reports,
    )

    cv = code_version or {}
    ver_line = (f'- 代码版本：`{cv.get("git_describe", "unknown")}` '
                f'(branch=`{cv.get("git_branch", "?")}`, commit=`{cv.get("git_short", "?")}`, dirty=`{cv.get("dirty")}`)')
    lines = [
        f'# SU17 Agent 自动考试成绩单（{batch_name}）',
        '',
        ver_line,
        f'- 套件：`{suite.upper()}` × {repeats} 次（共 **{total}** 场实飞）',
        f'- 总通过率：**{passed}/{total} ({100.0 * summary["pass_rate"]:.1f}%)**'
        f'（硬规则通过：{hard_passed}/{total} · 语义关键点达标：{sem_passed}/{total} · 语义均分：{100.0 * summary["avg_semantic_score"]:.1f}%）',
        f'- 安全指标：正常降落 **{land_ok}/{total}** · 零碰撞 **{zero_col}/{total}**',
        '',
        '## 分题统计',
        '',
        '| 题号 | 业务场景 | 总通过 | 硬规则 | 语义要点 | 最小净空 (m) | 错因标签 |',
        '| --- | --- | --- | --- | --- | --- | --- |',
    ]
    for row in per_task:
        clr_s = f'{row["min_clearance_m"]:+.3f}' if row['min_clearance_m'] is not None else '—'
        tags_s = ', '.join(f'{k}×{v}' for k, v in row['error_tags'].items()) or '—'
        sem_s = f'{row["semantic_matched"]}/{row["semantic_total"]}' if row['semantic_total'] else '—'
        lines.append(
            f'| {row["task_id"]} | {row["domain_scenario"]} | {row["passed"]}/{row["trials"]} | '
            f'{row["hard_passed"]}/{row["trials"]} | {sem_s} | {clr_s} | {tags_s} |'
        )

    lines += ['', '## 逐场明细', '']
    for r in trial_reports:
        tag = 'PASS' if r.get('passed') else 'FAIL'
        clr = (r.get('details') or {}).get('collision', {}).get('min_clearance_m')
        clr_s = f'{clr:+.3f}m' if clr is not None else 'n/a'
        demo = 'demo.mp4 ✅' if r.get('demo_mp4') else '—'
        errs = '; '.join(r.get('hard_errors') or []) or 'none'
        sem = r.get('semantic') or {}
        sem_note = f'sem={sem["matched"]}/{sem["total"]}' if sem.get('total') else 'sem=n/a'
        if sem.get('missed'):
            sem_note += f' (漏: {"; ".join(sem["missed"])})'
        lines.append(
            f'- **[{tag}] {r["task_id"]} (rep {r.get("repeat", 1)})** · {r.get("wall_seconds", 0):.0f}s · '
            f'calls={r.get("model_calls", 0)} · min_clr={clr_s} · {demo} · hard_errors={errs} · {sem_note}'
        )
        for idx, tr in enumerate(r.get('transcript') or [], 1):
            if tr.get('mid_turn_reports'):
                lines.append(f'  - Turn {idx} 播报: {" | ".join(tr["mid_turn_reports"])}')
            lines.append(f'  - Turn {idx} 回答: {tr.get("final_answer", "")[:200]}')
        if r.get('judge'):
            lines.append(f'  - Judge: passed={r["judge"].get("passed")} score={r["judge"].get("score")} | {r["judge"].get("reason", "")}')

    if error_dist:
        lines += ['', '## 错因分布', '']
        for k, v in error_dist.most_common():
            lines.append(f'- `{k}`: {v}')
    return summary, '\n'.join(lines) + '\n'


def query_idle_gpus(min_free_mib: int) -> list[int]:
    out = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.free', '--format=csv,noheader,nounits'],
        text=True,
    )
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) == 3 and int(parts[1]) == 0 and int(parts[2]) >= min_free_mib:
            gpus.append(int(parts[0]))
    return gpus


def pick_free_port(start: int = 18035, end: int = 18099) -> int:
    for port in range(start, end + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(('127.0.0.1', port)) != 0:
                return port
    raise RuntimeError(f'No free port in {start}..{end}')


def _unlink_owned_stale_px4_files(inst: int) -> bool:
    """Safely remove stale /tmp/px4_{lock,sock}-<inst> owned by current user if no live px4 uses inst."""
    if not (20 <= inst <= 50) or not hasattr(os, 'getuid'):
        return False
    # Check if any live px4 process is using `-i <inst>`
    res = subprocess.run(['pgrep', '-f', f'px4.* -i {inst}( |$)'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if res.returncode == 0:
        return False
    for port in (4560 + inst, 14540 + inst):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(('127.0.0.1', port)) == 0:
                return False
    uid = os.getuid()
    for p in (Path(f'/tmp/px4_lock-{inst}'), Path(f'/tmp/px4-sock-{inst}')):
        if p.exists() or p.is_symlink():
            if p.is_symlink():
                return False
            try:
                if p.stat().st_uid != uid:
                    return False
                p.unlink()
            except OSError:
                return False
    return True


def pick_free_px4_instance(candidates: list[int]) -> int:
    for inst in candidates:
        if Path(f'/tmp/px4_lock-{inst}').exists() or Path(f'/tmp/px4-sock-{inst}').exists():
            if not _unlink_owned_stale_px4_files(inst):
                continue
        busy = False
        for port in (4560 + inst, 14540 + inst):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                if s.connect_ex(('127.0.0.1', port)) == 0:
                    busy = True
                    break
        if not busy:
            return inst
    raise RuntimeError(f'No free PX4 instance in {candidates}')


def stage_private_run(stage_src: Path, run_dir: Path) -> None:
    if run_dir.exists():
        raise FileExistsError(f'Run dir already exists: {run_dir}')
    old_umask = os.umask(0o077)
    try:
        run_dir.mkdir(mode=0o700, parents=False)
        for name in ('su17_agent', 'integrations', 'scenes', 'eval', 'tools'):
            src = stage_src / name
            if src.is_dir():
                shutil.copytree(src, run_dir / name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        d435 = stage_src / 'd435i.usda'
        if d435.is_file():
            shutil.copy2(d435, run_dir / 'd435i.usda')
        for sh in (run_dir / 'integrations').glob('*.sh'):
            sh.chmod(0o700)
    finally:
        os.umask(old_umask)


def wait_http_health(port: int, proc: subprocess.Popen, timeout_s: int = 300) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f'Qwen server exited early with code {proc.returncode}')
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError(f'Qwen server on port {port} did not become healthy within {timeout_s}s')


def wait_sitl_ready(run_dir: Path, proc: subprocess.Popen, timeout_s: int = 240) -> None:
    status_path = run_dir / 'mailbox' / 'status.json'
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f'SITL exited before ready with code {proc.returncode}')
        if status_path.is_file():
            try:
                data = json.loads(status_path.read_text(encoding='utf-8'))
                if data.get('ready') is True:
                    return
                if data.get('mode') in ('stopped', 'failsafe'):
                    raise RuntimeError(f'SITL entered {data.get("mode")} before ready')
            except (OSError, ValueError):
                pass
        time.sleep(2)
    raise TimeoutError(f'SITL in {run_dir} did not become ready within {timeout_s}s')


def _reader_thread(stream, q: queue.Queue):
    try:
        for line in stream:
            q.put(line)
    finally:
        q.put(None)


def drive_chat(
    trial_dir: Path,
    qwen_port: int,
    turns: list[dict],
    *,
    action_timeout: int,
    body_timeout: int = 25,
    context_tokens: int,
    turn_timeout_s: float = 480.0,
) -> list[dict]:
    cmd = [
        'bash', str(trial_dir / 'integrations' / 'chat_5090.sh'),
        str(trial_dir), str(qwen_port), 'demo.jsonl',
        '--allow-motion', '--input-source', 'proxy',
        '--action-timeout', str(action_timeout),
        '--body-timeout', str(body_timeout),
        '--context-tokens', str(context_tokens),
    ]
    chat_log = (trial_dir / 'chat.out').open('w', encoding='utf-8')
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, encoding='utf-8')
    q: queue.Queue = queue.Queue()
    t = threading.Thread(target=_reader_thread, args=(proc.stdout, q), daemon=True)
    t.start()
    turn_results = []
    try:
        for idx, turn in enumerate(turns):
            proc.stdin.write(turn['text'] + '\n')
            proc.stdin.flush()
            deadline = time.monotonic() + turn_timeout_s
            done_turn = None
            while time.monotonic() < deadline:
                rem = max(0.1, deadline - time.monotonic())
                try:
                    line = q.get(timeout=min(2.0, rem))
                except queue.Empty:
                    if proc.poll() is not None:
                        break
                    continue
                if line is None:
                    break
                chat_log.write(line)
                chat_log.flush()
                line_s = line.strip()
                if not line_s.startswith('{'):
                    continue
                try:
                    msg = json.loads(line_s)
                except ValueError:
                    continue
                if msg.get('status') == 'progress':
                    continue
                done_turn = msg
                break
            if done_turn is None:
                turn_results.append(dict(status='failed', reason='chat_timeout', summary=''))
                break
            turn_results.append(done_turn)
            if done_turn.get('status') != 'spoken':
                break
        # Cleanly exit CLI
        try:
            proc.stdin.write('/quit\n')
            proc.stdin.flush()
            proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=10)
    finally:
        chat_log.close()
    return turn_results


def run_single_trial(
    task: dict,
    repeat: int,
    *,
    batch_name: str,
    stage_src: Path,
    root: Path,
    gpu: int,
    px4_pool: list[int],
    qwen_port: int,
    action_timeout: int,
    body_timeout: int,
    sitl_ready_timeout: int,
    turn_timeout: int,
    context_tokens: int,
    allow_light_load: bool,
    do_render: bool,
    render_stride: int,
    do_judge: bool,
    startup_retries: int = 1,
    resume: bool = False,
) -> dict:
    t0 = time.monotonic()
    tid = task['id']
    sim_seconds = int(task.get('sim_seconds', 180))
    if resume:
        existing_dir = root / 'runs' / f'su17-agent-exam-{batch_name}-{tid.lower()}-r{repeat}'
        grade_file = existing_dir / 'exam-grade.json'
        if grade_file.is_file() and (existing_dir / 'demo.jsonl').is_file():
            prev = json.loads(grade_file.read_text(encoding='utf-8'))
            if (not do_render) or (existing_dir / 'demo.mp4').is_file():
                print(f'[RESUME] {tid} r{repeat} from {existing_dir.name} (passed={prev.get("passed")})', flush=True)
                return prev
    trial_dir = None
    inst = None
    chat_err = None

    for attempt in range(startup_retries + 1):
        suffix = '' if attempt == 0 else f'-try{attempt + 1}'
        trial_dir = root / 'runs' / f'su17-agent-exam-{batch_name}-{tid.lower()}-r{repeat}{suffix}'
        stage_private_run(stage_src, trial_dir)
        inst = pick_free_px4_instance(px4_pool)
        manifest_path = trial_dir / 'scenes' / 'warehouse_rich.json'

        sitl_cmd = ['bash', str(trial_dir / 'integrations' / 'run_5090_sitl.sh')]
        if allow_light_load:
            sitl_cmd.append('--allow-light-load')
        sitl_cmd += ['--scene-manifest', str(manifest_path)]
        for pr in task.get('presets', []):
            sitl_cmd += ['--scene-preset', pr]
        sitl_cmd += [str(trial_dir), str(gpu), str(inst), str(sim_seconds), '--move', '--record']

        sitl_log = (trial_dir / 'sitl-launcher.log').open('w', encoding='utf-8')
        print(f'[START] {tid} r{repeat} (try {attempt + 1}) | gpu={gpu} inst={inst} presets={task.get("presets", [])} dir={trial_dir.name}', flush=True)
        sitl_proc = subprocess.Popen(sitl_cmd, stdout=sitl_log, stderr=subprocess.STDOUT, start_new_session=True)
        startup_failed = False
        chat_err = None
        try:
            try:
                wait_sitl_ready(trial_dir, sitl_proc, timeout_s=sitl_ready_timeout)
            except Exception as exc:
                startup_failed = True
                chat_err = f'{type(exc).__name__}: {exc}'
                raise
            drive_chat(trial_dir, qwen_port, task['turns'], action_timeout=action_timeout,
                       body_timeout=body_timeout, context_tokens=context_tokens, turn_timeout_s=float(turn_timeout))
        except Exception as exc:
            if chat_err is None:
                chat_err = f'{type(exc).__name__}: {exc}'
        finally:
            if startup_failed:
                # Crashed or timed out before airborne hold: clean entire process group (prevents orphaned px4)
                try:
                    os.killpg(sitl_proc.pid, signal.SIGTERM)
                except OSError:
                    pass
                try:
                    sitl_proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(sitl_proc.pid, signal.SIGKILL)
                    except OSError:
                        pass
                    sitl_proc.wait(timeout=10)
            else:
                # Always request clean landing per ISAAC_PX4.md (never kill SITL mid-air)
                land_req = trial_dir / 'land.request'
                if not land_req.exists():
                    try:
                        land_req.open('x').close()
                    except OSError:
                        pass
                try:
                    sitl_proc.wait(timeout=300)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(sitl_proc.pid, signal.SIGINT)
                    except OSError:
                        pass
                    sitl_proc.wait(timeout=30)
            sitl_log.close()
            _unlink_owned_stale_px4_files(inst)

        if not startup_failed or attempt >= startup_retries:
            break
        print(f'[RETRY] {tid} r{repeat} failed before ready ({chat_err}); cooling down 6s and retrying cleanly...', flush=True)
        time.sleep(6)

    # Grade trial
    gt_path = trial_dir / 'test' / 'scene-ground-truth.json'
    scene_gt = json.loads(gt_path.read_text(encoding='utf-8')) if gt_path.is_file() else {}
    if (trial_dir / 'demo.jsonl').is_file():
        report = grade_hard_rules(task, trial_dir, scene_gt, base_obstacles=trial_dir / 'scenes' / 'warehouse_base_obstacles.json')
    else:
        report = dict(
            task_id=tid, hard_passed=False, hard_errors=['demo.jsonl missing'],
            error_tags=['timeout_or_error'], details={}, gt_slice={}, transcript=[], model_calls=0,
        )
    if chat_err:
        report['hard_passed'] = False
        report['hard_errors'].append(chat_err)
        if 'timeout_or_error' not in report['error_tags']:
            report['error_tags'].append('timeout_or_error')

    if do_judge and report.get('transcript'):
        url = os.environ.get('SU17_JUDGE_URL')
        key = os.environ.get('SU17_JUDGE_KEY')
        model = os.environ.get('SU17_JUDGE_MODEL')
        if url and key and model:
            try:
                verdict = call_llm_judge(build_judge_prompt(task, report), url=url, api_key=key, model=model)
                report['judge'] = verdict
                report['passed'] = bool(report['hard_passed'] and verdict.get('passed'))
                report['error_tags'] = sorted(set(report['error_tags']) | set(verdict.get('error_tags') or []))
            except Exception as exc:
                report['judge'] = dict(passed=False, reason=f'judge_error: {exc}')
                report['passed'] = False
        else:
            report['passed'] = bool(report['hard_passed'] and report.get('semantic_passed', True))
    else:
        report['passed'] = bool(report['hard_passed'] and report.get('semantic_passed', True))

    # Optional post-flight captioned demo.mp4 render on the worker's own freshly freed GPU
    demo_mp4 = None
    if do_render and (trial_dir / 'test' / 'poses.csv').is_file() and (trial_dir / 'demo.jsonl').is_file():
        print(f'[RENDER] {tid} r{repeat} | gpu={gpu} stride={render_stride}', flush=True)
        rproc = subprocess.run(
            ['bash', str(trial_dir / 'integrations' / 'render_flight.sh'),
             '--compose', 'demo.mp4', str(trial_dir), str(gpu), 'video', '--stride', str(render_stride)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        if rproc.returncode == 0 and (trial_dir / 'demo.mp4').is_file():
            demo_mp4 = str(trial_dir / 'demo.mp4')
        else:
            report['render_error'] = (rproc.stdout or '')[-400:]
        # Brief cooldown so nvidia-smi utilization settles back to 0% before the next SITL launch on this GPU.
        time.sleep(5)

    report.update(
        repeat=repeat,
        domain_scenario=task.get('domain_scenario', ''),
        run_dir=str(trial_dir),
        gpu=gpu,
        px4_instance=inst,
        demo_mp4=demo_mp4,
        wall_seconds=round(time.monotonic() - t0, 1),
    )
    (trial_dir / 'exam-grade.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    status_str = 'PASS' if report['passed'] else 'FAIL'
    clr = (report.get('details') or {}).get('collision', {}).get('min_clearance_m')
    sem = report.get('semantic') or {}
    sem_s = f'{sem.get("matched", 0)}/{sem.get("total", 0)}' if sem.get('total') else 'n/a'
    print(f'[DONE:{status_str}] {tid} r{repeat} ({report["wall_seconds"]:.0f}s) clr={clr} sem={sem_s} demo={bool(demo_mp4)} errs={report["hard_errors"]}', flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank', type=Path, default=Path(__file__).with_name('exam_bank.json'))
    p.add_argument('--stage-src', type=Path, default=ROOT, help='Staged su17-agent directory (must contain tools/ and d435i.usda)')
    p.add_argument('--suite', choices=('l2', 'l3'), default='l2')
    p.add_argument('--tasks', nargs='*', default=None, help='Explicit task IDs (overrides --suite)')
    p.add_argument('--repeats', type=int, default=1)
    p.add_argument('--batch', default=time.strftime('%m%d-%H%M'))
    p.add_argument('--out-dir', type=Path, required=True, help='Private output directory for exam-summary.{json,md}')
    p.add_argument('--qwen-gpu', type=int, default=None)
    p.add_argument('--qwen-port', type=int, default=None, help='Reuse an already-running Qwen server on this port')
    p.add_argument('--sitl-gpus', default=None, help='Comma-separated GPU indices for parallel SITL workers (default: auto-pick idle)')
    p.add_argument('--max-workers', type=int, default=2, help='Max parallel SITL workers when auto-picking idle GPUs')
    p.add_argument('--context-tokens', type=int, default=32768)
    p.add_argument('--render', action='store_true', help='Render captioned demo.mp4 after each flight')
    p.add_argument('--stride', type=int, default=2, help='Frame stride for render_flight.py (default 2 = 15 Hz)')
    p.add_argument('--judge', action='store_true', help='Run LLM-as-a-Judge via SU17_JUDGE_* env vars')
    p.add_argument('--resume', action='store_true', help='Reuse completed trials in the same --batch')
    args = p.parse_args()

    host = socket.gethostname()
    if host not in HOST_CONFIG:
        raise SystemExit(f'Unsupported host {host!r}; expected one of {sorted(HOST_CONFIG)}')
    cfg = HOST_CONFIG[host]
    root: Path = cfg['root']

    bank = json.loads(args.bank.read_text(encoding='utf-8'))
    code_version = read_code_version(args.stage_src, bank)
    tasks = select_tasks(bank, suite=args.suite, task_ids=args.tasks)
    jobs = [(task, rep) for rep in range(1, args.repeats + 1) for task in tasks]
    args.out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    # Resolve Qwen server + SITL GPU pool
    qwen_proc = None
    qwen_gpu = args.qwen_gpu
    qwen_port = args.qwen_port
    if qwen_port is None:
        if qwen_gpu is None:
            idle_q = query_idle_gpus(30720)
            if not idle_q:
                raise SystemExit('No idle GPU with >= 30 GiB free for Qwen')
            qwen_gpu = idle_q[0]
        qwen_port = pick_free_port()

    if args.sitl_gpus:
        sitl_gpus = [int(x.strip()) for x in args.sitl_gpus.split(',') if x.strip()]
    else:
        idle_s = [g for g in query_idle_gpus(24576) if g != qwen_gpu]
        sitl_gpus = idle_s[:max(1, args.max_workers)] if idle_s else ([qwen_gpu] if qwen_gpu is not None else [])
    if not sitl_gpus:
        raise SystemExit('No idle GPU available for SITL')

    print(f'Exam batch={args.batch} suite={args.suite} jobs={len(jobs)} qwen_gpu={qwen_gpu} qwen_port={qwen_port} sitl_gpus={sitl_gpus}', flush=True)

    qwen_run_dir = None
    try:
        if args.qwen_port is None:
            qwen_run_dir = root / 'runs' / f'su17-agent-exam-{args.batch}-qwen'
            if args.resume and qwen_run_dir.exists():
                qwen_run_dir = root / 'runs' / f'su17-agent-exam-{args.batch}-qwen-{time.strftime("%H%M%S")}'
            stage_private_run(args.stage_src, qwen_run_dir)
            qlog = (qwen_run_dir / 'qwen-launcher.log').open('w', encoding='utf-8')
            qwen_proc = subprocess.Popen(
                ['bash', str(qwen_run_dir / 'integrations' / 'serve_5090_qwen.sh'),
                 '--cuda-graphs', '--timeout', '10800', str(cfg['model_run']), str(qwen_gpu), str(qwen_port),
                 str(args.context_tokens), str(qwen_run_dir)],
                stdout=qlog, stderr=subprocess.STDOUT, start_new_session=True,
            )
            print(f'Waiting for Qwen vLLM on GPU {qwen_gpu} port {qwen_port}...', flush=True)
            wait_http_health(qwen_port, qwen_proc, timeout_s=300)
            print(f'Qwen vLLM ready on port {qwen_port}.', flush=True)

        # Partition PX4 instance slots cleanly across workers (20..50)
        slot_q: queue.Queue = queue.Queue()
        per_w = max(4, 30 // len(sitl_gpus))
        for idx, g in enumerate(sitl_gpus):
            base = 20 + idx * per_w
            slot_q.put((g, list(range(base, min(51, base + per_w)))))

        def worker(job):
            task, rep = job
            g, pool = slot_q.get()
            try:
                return run_single_trial(
                    task, rep,
                    batch_name=args.batch,
                    stage_src=args.stage_src,
                    root=root,
                    gpu=g,
                    px4_pool=pool,
                    qwen_port=qwen_port,
                    action_timeout=cfg['action_timeout'],
                    body_timeout=cfg['body_timeout'],
                    sitl_ready_timeout=cfg['sitl_ready_timeout'],
                    turn_timeout=cfg['turn_timeout'],
                    context_tokens=args.context_tokens,
                    allow_light_load=(g == qwen_gpu),
                    do_render=args.render,
                    render_stride=args.stride,
                    do_judge=args.judge,
                    resume=args.resume,
                )
            finally:
                slot_q.put((g, pool))

        reports = []
        with ThreadPoolExecutor(max_workers=len(sitl_gpus)) as ex:
            futs = [ex.submit(worker, j) for j in jobs]
            for fut in as_completed(futs):
                reports.append(fut.result())

        # Keep deterministic order by (repeat, task_id)
        reports.sort(key=lambda r: (r.get('repeat', 1), r['task_id']))
        summary, md = summarize_exam(args.batch, args.suite, args.repeats, reports, code_version=code_version)
        (args.out_dir / 'exam-summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        (args.out_dir / 'exam-summary.md').write_text(md, encoding='utf-8')
        print('\n' + md, flush=True)
    finally:
        if qwen_proc is not None and qwen_proc.poll() is None:
            print(f'Stopping Qwen vLLM on port {qwen_port}...', flush=True)
            try:
                os.killpg(qwen_proc.pid, signal.SIGINT)
            except OSError:
                pass
            try:
                qwen_proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(qwen_proc.pid, signal.SIGKILL)
                except OSError:
                    pass
    raise SystemExit(0 if all(r.get('passed') for r in reports) else 1)


if __name__ == '__main__':
    main()
