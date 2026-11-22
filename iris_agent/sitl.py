"""Local file transport between the task runtime and the simulated body."""
from __future__ import annotations

from array import array
import asyncio
import json
import math
import os
from pathlib import Path
import stat
import sys
import time
from uuid import uuid4

from .observation import Frame
from .runtime import ActionReceipt, BodyState, Rejected


class SitlBody:
    def __init__(self, exchange: Path, *, poll_seconds=.035, stale_seconds=3.):
        self.root = Path(exchange).absolute()
        if self.root.resolve(strict=True) != self.root:
            raise ValueError('use an absolute exchange directory without symbolic links')
        info = self.root.stat()
        if (not stat.S_ISDIR(info.st_mode)
                or (hasattr(os, 'getuid') and (info.st_uid != os.getuid() or info.st_mode & 0o077))):
            raise ValueError('exchange must be a private directory owned by the current user')
        if not 0 < poll_seconds <= stale_seconds <= 60:
            raise ValueError('invalid polling or freshness interval')
        self.poll, self.stale = poll_seconds, stale_seconds
        self._serial = asyncio.Lock()

    async def wait_ready(self, timeout):
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            data = self._status()
            if data is not None:
                if data.get('ready') is True:
                    return self._decode(data)
                if data.get('mode') in ('stopped', 'failsafe'):
                    raise Rejected('SITL stopped before it was ready')
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError('SITL did not become ready')
            await asyncio.sleep(self.poll)

    def _read(self, path, limit):
        if path.resolve(strict=True) != path:
            raise Rejected('symbolic links are not allowed in the exchange')
        meta = path.stat()
        if not stat.S_ISREG(meta.st_mode) or meta.st_size > limit:
            raise Rejected('invalid exchange file')
        with path.open('rb') as f:
            data = f.read(limit + 1)
        if len(data) > limit:
            raise Rejected('oversized exchange file')
        return data

    def _status(self):
        path = self.root / 'status.json'
        try:
            # If a snapshot is stale, retain no flight authority from it.
            if not 0 <= time.time() - path.stat().st_mtime <= self.stale:
                return None
            result = json.loads(self._read(path, 65536))
            if isinstance(result, dict):
                return result
        except FileNotFoundError:
            return None
        except (ValueError, RecursionError):
            raise Rejected('invalid SITL status') from None
        raise Rejected('invalid SITL status')

    @staticmethod
    def _decode(data):
        if data is None:
            return BodyState('unavailable', False, 'unknown', 0)
        try:
            stamp, epoch = data['stamp_ns'], data['pose_epoch']
            mode = data['mode']
            heading = data['yaw_deg']
            pos = data['position_m']
            if (type(stamp) is not int or stamp < 0 or not isinstance(epoch, str) or not epoch
                    or not isinstance(mode, str) or not mode or len(mode) > 96):
                raise ValueError
            if heading is not None and (type(heading) not in (float, int) or not math.isfinite(heading)):
                raise ValueError
            if pos is not None and (not isinstance(pos, list) or len(pos) != 3 or any(
                    type(axis) not in (float, int) or not math.isfinite(axis) for axis in pos)):
                raise ValueError
        except (KeyError, TypeError, ValueError, OverflowError):
            raise Rejected('invalid SITL state fields') from None
        ready = data.get('ready') is True
        valid = data.get('pose_valid') is True
        return BodyState(mode, valid, epoch, stamp, heading, tuple(pos) if pos is not None else None,
                         valid and data.get('position_hold_confirmed') is True,
                         ready and data.get('action_authorized') is True, simulation=True)

    async def state(self):
        return self._decode(self._status())

    def _send(self, operation, **arguments):
        identifier = uuid4().hex
        payload = json.dumps(dict(id=identifier, op=operation, **arguments), allow_nan=False)
        pending = self.root / f'.request-{identifier}.tmp'
        with pending.open('x', encoding='utf-8') as f:
            f.write(payload)
        os.replace(pending, self.root / 'request.json')
        return identifier

    async def _exchange(self, operation, **arguments):
        async with self._serial:
            data = self._status()
            if data is None or (not data.get('ready') and operation != 'hold'):
                raise Rejected('SITL is not ready')
            identifier = self._send(operation, **arguments)
            while True:
                data = self._status()
                if data is None:
                    raise Rejected('SITL status expired')
                if data.get('request_id') == identifier:
                    result = data.get('state')
                    if result == 'ok':
                        return identifier, data
                    if result == 'error':
                        reason = data.get('error')
                        raise Rejected(reason[:240] if isinstance(reason, str) else 'SITL rejected the request')
                await asyncio.sleep(self.poll)

    async def observe(self, *, after_ns, pose_epoch):
        identifier, response = await self._exchange('capture', after_ns=after_ns, pose_epoch=pose_epoch)
        try:
            meta = response['frame']
            w, h = meta['width'], meta['height']
            if (meta['id'] != identifier or type(w) is not int or type(h) is not int
                    or not (0 < w <= 4096 and 0 < h <= 4096 and w*h <= 1920*1080)):
                raise ValueError
            path = self.root / 'frames' / identifier
            depth = array('f')
            if depth.itemsize != 4:
                raise RuntimeError('float32 is not available')
            depth.frombytes(self._read(path / 'depth.f32le', w*h*4))
            if sys.byteorder != 'little':
                depth.byteswap()
            image = self._read(path / 'rgb.jpg', 16*1024*1024)
            if not image.startswith(b'\xff\xd8\xff') or not image.endswith(b'\xff\xd9'):
                raise ValueError
            transform = tuple(tuple(row) for row in meta['camera_to_local'])
            return Frame(identifier, meta['stamp_ns'], meta['pose_epoch'], w, h, image,
                         tuple(depth), meta['fx'], meta['fy'], meta['cx'], meta['cy'], transform)
        except (KeyError, FileNotFoundError, ValueError, TypeError):
            raise Rejected('incomplete or invalid capture') from None

    async def look(self, *, action_id, yaw_delta_deg):
        current = await self.state()
        if not (current.action_authorized and current.pose_valid and current.position_hold_confirmed
                and current.mode == 'airborne_hold' and current.heading_deg is not None):
            raise Rejected('SITL position hold is not confirmed')
        _, data = await self._exchange('yaw', yaw_deg=(current.heading_deg + yaw_delta_deg + 180.) % 360. - 180.)
        state = self._decode(data)
        stamp = data.get('finished_ns')
        if type(stamp) is not int or state.heading_deg is None:
            raise Rejected('SITL has not confirmed turn completion')
        return ActionReceipt(action_id, stamp, state.heading_deg, state.position_hold_confirmed)

    async def hold(self):
        _, data = await self._exchange('hold')
        return self._decode(data)
