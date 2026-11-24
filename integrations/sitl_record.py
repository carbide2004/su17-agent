"""Log simulated poses for rendering a demo after the flight. Nothing here reaches the Agent or PX4.

Extra cameras during the flight coincided with Basalt drift, so footage is never rendered in flight.
"""
from __future__ import annotations

import csv
from time import monotonic_ns


class PoseLog:
    def __init__(self, directory, cleanup):
        self.rows = csv.writer(cleanup.enter_context(
            (directory / 'poses.csv').open('x', newline='', encoding='utf-8', buffering=1)))
        self.rows.writerow(['stamp_ns', 'sim_s', 'wall_monotonic_ns', 'x_m', 'y_m', 'z_m', 'qx', 'qy', 'qz', 'qw',
                            'armed', 'mode'])

    def save(self, stamp_ns, sim_s, state, armed, mode):
        self.rows.writerow([stamp_ns, f'{sim_s:.3f}', monotonic_ns(),
                            *(f'{v:.5f}' for v in (*state.position, *state.attitude)), int(armed), mode])
