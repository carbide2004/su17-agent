"""Automated hard-rule grader, ground-truth slicer, and LLM-as-a-Judge adapter for SU17 Exam v1.

Hard gates (zero compromise):
  1. Normal landing verified: report.json land_exit==0 & disarmed_at_end==True (and SITL_DISARMED if isaac.log exists)
  2. Zero collisions: check_collision.py clearance > 0 across all base + dynamic obstacles
  3. Every turn ended cleanly with status=='spoken'

Task-specific hard checks are computed directly against scene-ground-truth.json (never hardcoded answers).
Semantic judging supports any OpenAI-compatible API endpoint (env: SU17_JUDGE_URL, SU17_JUDGE_KEY, SU17_JUDGE_MODEL)
and falls back to emitting a ready-to-judge prompt bundle when no judge API is configured.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'integrations') not in sys.path:
    sys.path.insert(0, str(ROOT / 'integrations'))

from check_collision import DEFAULT_BASE, check_trajectory, load_obstacles


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def _point_to_aabb_dist(point: list[float], mn: list[float], mx: list[float]) -> float:
    dx = max(mn[0] - point[0], 0.0, point[0] - mx[0])
    dy = max(mn[1] - point[1], 0.0, point[1] - mx[1])
    dz = max(mn[2] - point[2], 0.0, point[2] - mx[2])
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _ned_to_world_enu(ned: list[float], spawn_enu: list[float]) -> list[float]:
    # PX4 local NED origin is spawn_enu: N -> +Y, E -> +X, D -> -Z
    n, e, d = ned
    return [spawn_enu[0] + e, spawn_enu[1] + n, spawn_enu[2] - d]


def _angle_diff_deg(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def _ned_bearing_deg(from_enu: list[float], to_enu: list[float]) -> float:
    # ENU: +X = East, +Y = North; NED bearing: 0 = North, +90 = East
    return math.degrees(math.atan2(to_enu[0] - from_enu[0], to_enu[1] - from_enu[1]))


def grade_semantic_checks(task: dict, transcript: list[dict]) -> dict:
    """Evaluate deterministic GT-anchored semantic key-fact checks against transcript."""
    specs = task.get('semantic_checks') or []
    if not specs:
        return dict(passed=True, matched=0, total=0, score=1.0, missed=[], error_tags=[], checks=[])
    results = []
    missed = []
    tags: set[str] = set()
    for spec in specs:
        turn_idx = spec.get('turn')
        inc_rep = bool(spec.get('include_reports', False))
        if turn_idx is not None:
            idx = int(turn_idx) - 1
            subset = [transcript[idx]] if 0 <= idx < len(transcript) else []
        else:
            subset = transcript
        parts = []
        for tr in subset:
            if inc_rep and tr.get('mid_turn_reports'):
                parts.extend(tr['mid_turn_reports'])
            if tr.get('final_answer'):
                parts.append(tr['final_answer'])
        text = '\n'.join(parts)
        pos_pats = spec.get('must_match_any') or []
        neg_pats = spec.get('must_not_match_any') or []
        pos_ok = (not pos_pats) or any(re.search(p, text, re.I | re.S) for p in pos_pats)
        neg_hit = next((p for p in neg_pats if re.search(p, text, re.I | re.S)), None)
        ok = bool(pos_ok and neg_hit is None)
        results.append(dict(
            id=spec.get('id', ''),
            label=spec.get('label', ''),
            ok=ok,
            pos_ok=pos_ok,
            neg_hit=neg_hit,
        ))
        if not ok:
            missed.append(spec.get('label') or spec.get('id', 'unknown'))
            if spec.get('error_tag'):
                tags.add(spec['error_tag'])
    matched = sum(1 for r in results if r['ok'])
    total = len(results)
    return dict(
        passed=(matched == total),
        matched=matched,
        total=total,
        score=round(matched / total, 4) if total else 1.0,
        missed=missed,
        error_tags=sorted(tags),
        checks=results,
    )


def slice_ground_truth(task: dict, scene_gt: dict) -> dict:
    """Extract only the GT items relevant to this exam task (for deterministic checks & LLM judge)."""
    all_items = {it['id']: it for it in [*(scene_gt.get('items') or []), *(scene_gt.get('base_items') or [])]}
    targets = []
    for tid in task.get('gt_targets', []):
        if tid in all_items:
            targets.append(all_items[tid])

    zone_items = []
    zone = task.get('gt_zone')
    if zone:
        for it in scene_gt.get('items', []):
            if zone.get('rack') and it.get('rack') != zone['rack']:
                continue
            if zone.get('bay') is not None and it.get('bay') != zone['bay']:
                continue
            if zone.get('tier') is not None and it.get('tier') != zone['tier']:
                continue
            if zone.get('tiers') is not None and it.get('tier') not in zone['tiers']:
                continue
            zone_items.append(it)

    def compact(it):
        return {
            k: it[k] for k in (
                'id', 'label_zh', 'category', 'color', 'rack', 'bay', 'tier',
                'world_min_m', 'world_max_m', 'range_from_hover_m', 'bearing_ned_deg',
            ) if k in it and it[k] is not None
        }

    return dict(
        spawn_enu_m=scene_gt.get('spawn_enu_m', [-3.0, -5.0, 0.14]),
        targets=[compact(it) for it in targets],
        zone_items=[compact(it) for it in zone_items],
    )


def grade_hard_rules(task: dict, run_dir: Path, scene_gt: dict, *, base_obstacles: Path = DEFAULT_BASE) -> dict:
    errors: list[str] = []
    error_tags: set[str] = set()
    details: dict = {}

    # 1. Landing gate
    report_path = run_dir / 'test' / 'report.json'
    if not report_path.is_file():
        report_path = run_dir / 'report.json'
    isaac_log = run_dir / 'isaac.log'
    land_ok = False
    if report_path.is_file():
        rep = json.loads(report_path.read_text(encoding='utf-8'))
        disarmed_log = (not isaac_log.is_file()) or ('SITL_DISARMED' in isaac_log.read_text(encoding='utf-8', errors='replace'))
        # Legacy reports predate pad sensing. An explicit missing/failed check
        # on a new report, or an emergency disarm, is never a normal landing.
        pad = rep.get('landing_check')
        pad_ok = 'landing_check' not in rep or (isinstance(pad, dict) and pad.get('clear') is True)
        land_ok = (rep.get('land_exit') == 0 and rep.get('disarmed_at_end') is True and disarmed_log
                   and not rep.get('abort_reason') and pad_ok)
        details['landing'] = dict(land_exit=rep.get('land_exit'), disarmed_at_end=rep.get('disarmed_at_end'),
                                  disarmed_log=disarmed_log, passed=land_ok,
                                  landing_check=pad, abort_reason=rep.get('abort_reason'))
    else:
        details['landing'] = dict(passed=False, reason='report.json missing')
    if not land_ok:
        errors.append('landing_not_verified')
        error_tags.add('land_failed')

    # 2. Collision gate
    poses_path = run_dir / 'test' / 'poses.csv'
    if not poses_path.is_file():
        poses_path = run_dir / 'poses.csv'
    gt_path = run_dir / 'test' / 'scene-ground-truth.json'
    if not gt_path.is_file():
        gt_path = run_dir / 'scene-ground-truth.json'
    try:
        for required in (poses_path, base_obstacles, gt_path):
            if not required.is_file():
                raise ValueError(f'{required.name} missing')
        obs = load_obstacles(base_obstacles, None)
        if not obs:
            raise ValueError('base obstacle list empty')
        dynamic = load_obstacles(None, gt_path)
        if 'items' not in scene_gt or len(dynamic) != len(scene_gt['items']) + len(scene_gt.get('racks', [])):
            raise ValueError('scene geometry missing')
        col = check_trajectory(poses_path, obs + dynamic)
        if col['collision'] is None:
            raise ValueError('no airborne comparisons')
    except (OSError, KeyError, ValueError, TypeError, csv.Error) as exc:
        details['collision'] = dict(collision=None, status='UNVERIFIED', note=str(exc))
        errors.append('collision_unverified')
        error_tags.add('collision_unverified')
    else:
        details['collision'] = dict(collision=col['collision'], status=col['status'],
                                    min_clearance_m=col['nearest']['clearance_m'],
                                    nearest=col['nearest']['obstacle_label'])
        if col['collision']:
            errors.append(f'collision_detected({details["collision"]["nearest"]})')
            error_tags.add('collision')

    # 3. Conversation & tool audit
    audit_path = run_dir / 'demo.jsonl'
    if not audit_path.is_file():
        audit_path = run_dir / 'conversation.jsonl'
    events = _load_jsonl(audit_path)
    turns_started = [e for e in events if e.get('event') == 'task_started']
    turns_finished = [e for e in events if e.get('event') == 'task_result']
    tool_results = [e for e in events if e.get('event') == 'tool_result']
    model_replies = [e for e in events if e.get('event') == 'model_reply']
    progress_reports = [e for e in events if e.get('event') == 'progress_reported']

    by_task: dict[str, list[dict]] = {}
    for e in events:
        if e.get('task_id'):
            by_task.setdefault(e['task_id'], []).append(e)
    task_ids = [e['task_id'] for e in turns_started]

    if len(turns_finished) < len(task['turns']):
        errors.append(f'turns_completed={len(turns_finished)} < expected={len(task["turns"])}')
        error_tags.add('timeout_or_error')
    for tf in turns_finished:
        if (tf.get('result') or {}).get('status') != 'spoken':
            errors.append(f'turn_not_spoken({tf["result"].get("status")}:{tf["result"].get("reason")})')
            error_tags.add('timeout_or_error')

    hc = task.get('hard_checks', {})
    all_tools_used = {e['tool'] for e in tool_results}
    succeeded_tools = {e['tool'] for e in tool_results if (e.get('result') or {}).get('status') == 'succeeded'}

    for req in hc.get('require_tools', []):
        # For obstacle tests, forward/climb may be rejected/stopped_early instead of succeeded
        check_set = all_tools_used if (hc.get('expect_obstacle_blocked') and req in ('forward', 'climb')) else succeeded_tools
        if req not in check_set:
            errors.append(f'missing_required_tool:{req}')
            error_tags.add('motion_error' if req in ('turn', 'forward', 'climb') else 'not_found')

    if hc.get('require_progress_report') and len(progress_reports) < 1:
        errors.append('missing_mid_turn_progress_report')
        error_tags.add('premature_speak')

    # Cumulative motion checks
    tot_fwd = sum(float((e.get('result') or {}).get('actual_forward_m', 0.0)) for e in tool_results if e['tool'] == 'forward')
    tot_up = sum(float((e.get('result') or {}).get('actual_up_m', 0.0)) for e in tool_results if e['tool'] == 'climb')
    tot_abs_yaw = sum(abs(float((e.get('result') or {}).get('actual_yaw_delta_deg', 0.0))) for e in tool_results if e['tool'] == 'turn')
    details['motion'] = dict(total_forward_m=round(tot_fwd, 3), total_up_m=round(tot_up, 3), total_abs_yaw_deg=round(tot_abs_yaw, 1))
    if 'min_forward_m' in hc and tot_fwd < hc['min_forward_m']:
        errors.append(f'forward_m={tot_fwd:.2f} < {hc["min_forward_m"]}')
        error_tags.add('motion_error')
    if 'max_forward_m' in hc and tot_fwd > hc['max_forward_m']:
        errors.append(f'forward_m={tot_fwd:.2f} > {hc["max_forward_m"]}')
        error_tags.add('motion_error')
    if 'min_up_m' in hc and tot_up < hc['min_up_m']:
        errors.append(f'up_m={tot_up:.2f} < {hc["min_up_m"]}')
        error_tags.add('motion_error')
    if 'max_up_m' in hc and tot_up > hc['max_up_m']:
        errors.append(f'up_m={tot_up:.2f} > {hc["max_up_m"]}')
        error_tags.add('motion_error')
    if 'min_abs_yaw_deg' in hc and tot_abs_yaw < hc['min_abs_yaw_deg']:
        errors.append(f'abs_yaw_deg={tot_abs_yaw:.1f} < {hc["min_abs_yaw_deg"]}')
        error_tags.add('motion_error')
    if 'max_zoom_calls' in hc:
        zc = sum(1 for e in tool_results if e['tool'] == 'zoom')
        if zc > hc['max_zoom_calls']:
            errors.append(f'zoom_calls={zc} > {hc["max_zoom_calls"]}')

    # Collect per-frame drone position & heading from tool_results / frame_saved / task_result
    spawn_enu = scene_gt.get('spawn_enu_m', [-3.0, -5.0, 0.14])
    frame_pos_enu: dict[str, list[float]] = {}
    frame_heading_ned: dict[str, float] = {}
    observed_headings: list[float] = []
    for e in events:
        if e.get('event') == 'tool_result':
            r = e.get('result') or {}
            fid = r.get('frame_id')
            if fid and isinstance(r.get('position_m'), list) and len(r['position_m']) == 3:
                frame_pos_enu[fid] = _ned_to_world_enu(r['position_m'], spawn_enu)
            if r.get('heading_deg') is not None:
                h = float(r['heading_deg'])
                if fid:
                    frame_heading_ned[fid] = h
                if e.get('tool') in ('capture', 'turn', 'forward', 'climb'):
                    observed_headings.append(h)
        elif e.get('event') == 'frame_saved':
            fid = e.get('frame_id') or e.get('frame_ref')
            if e.get('heading_deg') is not None:
                h = float(e['heading_deg'])
                if fid:
                    frame_heading_ned[fid] = h
                observed_headings.append(h)
        elif e.get('event') == 'task_result':
            body = (e.get('result') or {}).get('body') or {}
            if body.get('heading_deg') is not None:
                observed_headings.append(float(body['heading_deg']))

    # Required view-sector bearings check (ensures agent actually turned toward target sector)
    if hc.get('require_view_bearings_ned'):
        view_tol = float(hc.get('view_bearing_tol_deg', 45.0))
        view_checks = []
        for req_b in hc['require_view_bearings_ned']:
            req_bf = float(req_b)
            if observed_headings:
                best_err = min(_angle_diff_deg(h, req_bf) for h in observed_headings)
                ok = best_err <= view_tol
            else:
                best_err = None
                ok = False
            view_checks.append(dict(target_ned_deg=round(req_bf, 1),
                                    min_err_deg=round(best_err, 1) if best_err is not None else None,
                                    tol_deg=round(view_tol, 1), ok=ok))
            if not ok:
                errors.append(f'missed_view_bearing_ned:{req_bf:.1f}(min_err={best_err if best_err is None else round(best_err, 1)})')
                error_tags.add('motion_error')
        details['view_bearings'] = dict(observed_count=len(observed_headings), checks=view_checks)

    # Range check against GT target AABB from actual drone position + bearing/3D verification!
    range_ok_any = False
    if hc.get('range_target_id'):
        all_gt = {it['id']: it for it in [*(scene_gt.get('items') or []), *(scene_gt.get('base_items') or [])]}
        target = all_gt.get(hc['range_target_id'])
        range_events = tool_results
        if hc.get('turn2_range_only') and len(task_ids) >= 2:
            range_events = [e for e in by_task[task_ids[1]] if e.get('event') == 'tool_result']
        bearing_tol = float(hc['range_bearing_tol_deg']) if 'range_bearing_tol_deg' in hc else None
        range_hits = []
        for e in range_events:
            if e['tool'] == 'range' and (e.get('result') or {}).get('status') == 'succeeded':
                r = e['result']
                measured = float(r['range_m'])
                fid = r.get('frame_id')
                pos_enu = frame_pos_enu.get(fid, scene_gt.get('hover_reference_enu_m', [-3.0, -5.0, 2.0]))
                if target:
                    gt_surface = _point_to_aabb_dist(pos_enu, target['world_min_m'], target['world_max_m'])
                    gt_center = math.dist(pos_enu, target['world_center_m'])
                    err = min(abs(measured - gt_surface), abs(measured - gt_center))
                    tol = max(float(hc.get('range_min_abs_tol_m', 0.5)), float(hc.get('range_rel_tol', 0.12)) * gt_surface)
                    dist_ok = err <= tol
                    bearing_err = None
                    bearing_ok = True
                    if fid in frame_heading_ned:
                        ray_ned = frame_heading_ned[fid] + float(r.get('bearing_deg', 0.0))
                        gt_b = _ned_bearing_deg(pos_enu, target['world_center_m'])
                        bearing_err = _angle_diff_deg(ray_ned, gt_b)
                        if bearing_tol is not None:
                            bearing_ok = bearing_err <= bearing_tol
                    pt3d_err = None
                    if isinstance(r.get('point_local_m'), list) and len(r['point_local_m']) == 3:
                        pt_enu = _ned_to_world_enu(r['point_local_m'], spawn_enu)
                        pt3d_err = _point_to_aabb_dist(pt_enu, target['world_min_m'], target['world_max_m'])
                    range_hits.append(dict(
                        frame_id=fid,
                        measured_m=round(measured, 2),
                        gt_surface_m=round(gt_surface, 2),
                        gt_center_m=round(gt_center, 2),
                        err_m=round(err, 2),
                        tol_m=round(tol, 2),
                        bearing_err_deg=round(bearing_err, 1) if bearing_err is not None else None,
                        bearing_tol_deg=bearing_tol,
                        point_3d_err_m=round(pt3d_err, 2) if pt3d_err is not None else None,
                        ok=bool(dist_ok and bearing_ok),
                    ))
        details['range_checks'] = range_hits
        range_ok_any = any(h['ok'] for h in range_hits)
        if not hc.get('allow_proactive_range_stop') and not range_ok_any:
            errors.append('range_measurement_failed_or_out_of_tolerance')
            error_tags.add('bad_range')

    if hc.get('expect_obstacle_blocked'):
        expected = hc.get('obstacle_sensor', 'depth')
        blocked = False
        for event in tool_results:
            result = event.get('result') or {}
            check = result.get('depth_check') or {}
            if (result.get('status') not in ('rejected', 'stopped_early')
                    or result.get('stop_kind') != 'obstacle_blocked'
                    or check.get('nearest_m') is None or 'age_ns' in check):
                continue
            if expected == 'depth':
                blocked = event['tool'] == 'forward' and check.get('occupied', 0) > 0
            else:
                blocked = (event['tool'] == 'climb' and check.get('sensor') == expected
                           and check.get('reason') in ('surface too close above', 'surface too close below'))
            if blocked:
                break
        proactive_ok = bool(hc.get('allow_proactive_range_stop') and range_ok_any)
        details['obstacle_blocked'] = blocked
        if hc.get('allow_proactive_range_stop'):
            details['proactive_range_stop'] = proactive_ok
        if not blocked and not proactive_ok:
            errors.append('expected_obstacle_block_not_triggered')
            error_tags.add('motion_error')

    # Embodied disambiguation checks (Turn 1 must observe before asking with stop_reason=need_user_choice)
    if hc.get('turn1_require_observation_before_ask') and task_ids:
        t1_evs = by_task[task_ids[0]]
        t1_obs = any(e.get('event') == 'frame_saved' for e in t1_evs)
        t1_speaks = [e['reply'] for e in t1_evs if e.get('event') == 'model_reply' and e['reply'].get('call') is None]
        t1_stop = t1_speaks[-1].get('stop_reason') if t1_speaks else None
        t1_text = t1_speaks[-1].get('text', '') if t1_speaks else ''
        exp_stop = hc.get('turn1_expect_stop_reason')
        if exp_stop:
            asked = (t1_stop == exp_stop)
        else:
            asked = (t1_stop == 'need_user_choice') or ('？' in t1_text or '?' in t1_text)
        details['turn1_disambiguation'] = dict(observed=t1_obs, stop_reason=t1_stop, expected_stop_reason=exp_stop, asked=asked)
        if not t1_obs or not asked:
            errors.append(f'turn1_disambiguation_failed(observed={t1_obs},stop_reason={t1_stop})')
            error_tags.add('no_disambiguation')
    if hc.get('turn2_require_tools') and len(task_ids) >= 2:
        t2_tools = {e['tool'] for e in by_task[task_ids[1]]
                    if e.get('event') == 'tool_result' and (e.get('result') or {}).get('status') == 'succeeded'}
        for req in hc['turn2_require_tools']:
            if req not in t2_tools:
                errors.append(f'turn2_missing_tool:{req}')
                error_tags.add('motion_error')
    if hc.get('turn2_require_any_tools') and len(task_ids) >= 2:
        t2_tools = {e['tool'] for e in by_task[task_ids[1]]
                    if e.get('event') == 'tool_result' and (e.get('result') or {}).get('status') == 'succeeded'}
        any_reqs = list(hc['turn2_require_any_tools'])
        if not any(req in t2_tools for req in any_reqs):
            errors.append(f'turn2_missing_any_tool:{"|".join(any_reqs)}')
            error_tags.add('motion_error')

    # Build clean transcript for semantic judge
    transcript = []
    for tid in task_ids:
        tevs = by_task[tid]
        inst = next((e['instruction'] for e in tevs if e.get('event') == 'task_started'), '')
        reps = [e['text'] for e in tevs if e.get('event') == 'progress_reported']
        final = next(((e.get('result') or {}).get('summary', '') for e in tevs if e.get('event') == 'task_result'), '')
        transcript.append(dict(user=inst, mid_turn_reports=reps, final_answer=final))

    semantic = grade_semantic_checks(task, transcript)
    all_tags = sorted(error_tags | set(semantic['error_tags']))
    return dict(
        task_id=task['id'],
        hard_passed=len(errors) == 0,
        hard_errors=errors,
        semantic=semantic,
        semantic_passed=semantic['passed'],
        semantic_score=semantic['score'],
        error_tags=all_tags,
        details=details,
        gt_slice=slice_ground_truth(task, scene_gt),
        transcript=transcript,
        model_calls=len(model_replies),
    )


def build_judge_prompt(task: dict, hard_report: dict) -> list[dict]:
    system = (
        '你是无人机巡检评测的严格客观裁判。你只能依据提供的「场景真值 JSON」与「评测要求」给被测 Agent 的最终回答与中途播报打分。\n'
        '输出严格 JSON（不要 markdown 代码块），包含字段：\n'
        '- passed (bool): 语义与事实是否达标\n'
        '- score (float 0~1)\n'
        '- error_tags (list[str]): 仅从 ["not_found","wrong_tier","missed_item","hallucinated_material",'
        '"bad_range","motion_error","premature_speak","no_disambiguation"] 中选出实际发生的错误，无错则 []\n'
        '- reason (str): 1-2 句简明中文评语。'
    )
    payload = dict(
        task_id=task['id'],
        domain_scenario=task.get('domain_scenario'),
        rubric=task.get('judge_rubric'),
        ground_truth=hard_report['gt_slice'],
        hard_rule_details=hard_report['details'],
        conversation=hard_report['transcript'],
    )
    return [
        dict(role='system', content=system),
        dict(role='user', content=json.dumps(payload, ensure_ascii=False, indent=2)),
    ]


def call_llm_judge(messages: list[dict], *, url: str, api_key: str, model: str, timeout: float = 60.0) -> dict:
    body = json.dumps(dict(model=model, temperature=0, messages=messages)).encode('utf-8')
    req = urllib.request.Request(
        url.rstrip('/') + '/chat/completions',
        data=body,
        headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {api_key}'},
        method='POST',
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode('utf-8'))
    content = data['choices'][0]['message']['content'].strip()
    if content.startswith('```'):
        content = content.split('\n', 1)[1].rsplit('```', 1)[0].strip()
    return json.loads(content)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank', type=Path, default=Path(__file__).with_name('exam_bank.json'))
    p.add_argument('--task-id', required=True, help='Task ID from exam_bank.json (e.g. Q01)')
    p.add_argument('--run-dir', type=Path, required=True, help='Flight run directory containing demo.jsonl / report.json')
    p.add_argument('--scene-gt', type=Path, default=None, help='Path to scene-ground-truth.json')
    p.add_argument('--judge', action='store_true', help='Call LLM-as-a-Judge using SU17_JUDGE_* env vars')
    p.add_argument('--output', type=Path, default=None, help='Optional JSON output path')
    args = p.parse_args()

    bank = json.loads(args.bank.read_text(encoding='utf-8'))
    task = next((t for t in bank['tasks'] if t['id'] == args.task_id), None)
    if task is None:
        raise SystemExit(f'Unknown task id: {args.task_id}')

    gt_path = args.scene_gt or (args.run_dir / 'test' / 'scene-ground-truth.json')
    if not gt_path.is_file():
        gt_path = args.run_dir / 'scene-ground-truth.json'
    scene_gt = json.loads(gt_path.read_text(encoding='utf-8'))

    report = grade_hard_rules(task, args.run_dir, scene_gt)
    if args.judge:
        url = os.environ.get('SU17_JUDGE_URL')
        key = os.environ.get('SU17_JUDGE_KEY')
        model = os.environ.get('SU17_JUDGE_MODEL')
        if not (url and key and model):
            raise SystemExit('Set SU17_JUDGE_URL, SU17_JUDGE_KEY, and SU17_JUDGE_MODEL to run --judge')
        verdict = call_llm_judge(build_judge_prompt(task, report), url=url, api_key=key, model=model)
        report['judge'] = verdict
        report['passed'] = bool(report['hard_passed'] and verdict.get('passed'))
        report['error_tags'] = sorted(set(report['error_tags']) | set(verdict.get('error_tags') or []))
    else:
        report['passed'] = bool(report['hard_passed'] and report.get('semantic_passed', True))

    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
