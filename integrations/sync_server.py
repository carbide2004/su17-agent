"""Reproducibly package a clean Git HEAD snapshot of su17-agent (+ tools/ + d435i.usda + VERSION.json)
and sync it atomically to a GPU server (A800 / 5000pro / 5090) via SSH.

Usage (from Windows PowerShell or Linux inside workspace):
  python -B integrations/sync_server.py --host A800
  python -B integrations/sync_server.py --host 5000pro --name su17-agent-stage-v030
  python -B integrations/sync_server.py --dry-run
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent

REMOTE_ROOTS = {
    'A800': '/nvme3/haowen/px4-pegasus/runs',
    '5000pro': '/data2/haowen/px4-pegasus/runs',
    '5090': '/data3/haowen/px4-pegasus/runs',
}


def _git(*args: str) -> str:
    return subprocess.check_output(['git', '-C', str(REPO_ROOT), *args], text=True, stderr=subprocess.PIPE).strip()


def build_version_info() -> dict:
    dirty = bool(_git('status', '--porcelain', '--untracked-files=no'))
    scene_name = 'unknown'
    rich_path = REPO_ROOT / 'scenes' / 'warehouse_rich.json'
    if rich_path.is_file():
        scene_name = json.loads(rich_path.read_text(encoding='utf-8')).get('name', 'unknown')
    return {
        'git_commit': _git('rev-parse', 'HEAD'),
        'git_short': _git('rev-parse', '--short', 'HEAD'),
        'git_branch': _git('rev-parse', '--abbrev-ref', 'HEAD'),
        'git_describe': _git('describe', '--tags', '--always'),
        'dirty': dirty,
        'scene_name': scene_name,
        'synced_at_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
    }


def build_tar_gz(version_info: dict) -> bytes:
    """Create an in-memory .tar.gz containing clean `git archive HEAD` + tools/ + d435i.usda + VERSION.json."""
    archive_raw = subprocess.check_output(['git', '-C', str(REPO_ROOT), 'archive', '--format=tar', 'HEAD'])
    out_buf = io.BytesIO()
    with tarfile.open(fileobj=io.BytesIO(archive_raw), mode='r:') as src_tar, \
            tarfile.open(fileobj=out_buf, mode='w:gz') as dst_tar:
        for member in src_tar.getmembers():
            # Only bundle runtime/eval/scene/integrations assets (skip large docs/demo videos)
            top = member.name.split('/', 1)[0]
            if top not in ('su17_agent', 'integrations', 'scenes', 'eval', 'pyproject.toml'):
                continue
            fobj = src_tar.extractfile(member) if member.isfile() else None
            dst_tar.addfile(member, fobj)

        # Add tools/ (VIO + SITL runtime dependency)
        tools_dir = WORKSPACE_ROOT / 'tools'
        if tools_dir.is_dir():
            for p in sorted(tools_dir.rglob('*')):
                if '__pycache__' in p.parts or p.suffix == '.pyc':
                    continue
                rel = Path('tools') / p.relative_to(tools_dir)
                dst_tar.add(p, arcname=rel.as_posix())

        # Add D435i USD asset
        d435 = WORKSPACE_ROOT / 'isaac-models' / 'assets' / 'sensors' / 'd435i' / 'd435i.usda'
        if d435.is_file():
            dst_tar.add(d435, arcname='d435i.usda')

        # Add VERSION.json
        ver_bytes = (json.dumps(version_info, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
        ti = tarfile.TarInfo('VERSION.json')
        ti.size = len(ver_bytes)
        ti.mode = 0o600
        dst_tar.addfile(ti, io.BytesIO(ver_bytes))
    return out_buf.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host', choices=sorted(REMOTE_ROOTS), default='A800')
    p.add_argument('--name', default=None, help='Remote stage dir name under runs/ (default: su17-agent-stage-<short>)')
    p.add_argument('--allow-dirty', action='store_true', help='Allow syncing when tracked files have uncommitted edits')
    p.add_argument('--dry-run', action='store_true', help='Build tarball locally and print VERSION.json without SSH')
    args = p.parse_args()

    info = build_version_info()
    if info['dirty'] and not args.allow_dirty:
        raise SystemExit('Refusing to sync with uncommitted tracked changes. Commit first or pass --allow-dirty.')
    payload = build_tar_gz(info)
    stage_name = args.name or f'su17-agent-stage-{info["git_short"]}'
    if not stage_name.startswith('su17-agent-'):
        raise SystemExit('Stage dir name must start with su17-agent-')

    if args.dry_run:
        print(json.dumps(info, ensure_ascii=False, indent=2))
        print(f'DRY_RUN_OK tarball={len(payload)/1024:.1f} KiB target={args.host}:{REMOTE_ROOTS[args.host]}/{stage_name}')
        return 0

    remote_dir = f'{REMOTE_ROOTS[args.host]}/{stage_name}'
    remote_cmd = (
        f'set -euo pipefail; umask 077; '
        f'rm -rf "{remote_dir}.tmp" && mkdir -p "{remote_dir}.tmp" && '
        f'tar -xzf - -C "{remote_dir}.tmp" && '
        f'chmod -R go-rwx "{remote_dir}.tmp" && '
        f'chmod +x "{remote_dir}.tmp"/integrations/*.sh && '
        f'rm -rf "{remote_dir}" && mv "{remote_dir}.tmp" "{remote_dir}" && '
        f'cat "{remote_dir}/VERSION.json"'
    )
    proc = subprocess.run(['ssh', '-o', 'BatchMode=yes', args.host, remote_cmd], input=payload)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)
    print(f'SYNCED {len(payload)/1024:.1f} KiB -> {args.host}:{remote_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
