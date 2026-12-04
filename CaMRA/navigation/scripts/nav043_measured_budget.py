"""NAV-043 physical navigation with measured mechanical-work feedback."""
import math

import numpy as np

from camra_navigation.envs.nominal import LABELS
from camra_navigation.envs.physical_v2 import DT
from camra_navigation.maps import geometry as G
from nav043_timeout import TimeoutNavigation


class MeasuredNavigation(TimeoutNavigation):
    """Reuse the frozen observation with the balance from the energy recorder."""

    def __init__(self, spec, geometry, cost_model, initial, budget, prereg, read_work):
        super().__init__(spec, geometry, cost_model, [initial], [budget], prereg)
        self.read_work = read_work

    def set_commands(self, commands):
        command = np.asarray(commands, dtype=float)
        if command.shape != (1, 3) or not np.isfinite(command).all():
            raise ValueError('invalid applied command')
        self.commands[0] = tuple(command[0])

    def advance(self, states, *, physics_tick):
        if not self.active[0] or physics_tick != self.tick + 1 or len(states) != 1:
            raise ValueError('missing, repeated or inactive physical step')
        old, new = self.states[0], states[0]
        new.validate()
        work = self.read_work(physics_tick)
        self.budgets[0].charge(work)
        self.states[0] = new
        self.tick = physics_tick
        t = self.times[0] + DT
        self.times[0] = t

        p0, p1 = (old.x, old.y), (new.x, new.y)
        collision = any(G.physical_collision_during_step(p0, old.yaw, p1, new.yaw,
                                                          polygon, self.geom)
                        for polygon in self._raw)
        boundary = min(G.boundary_margin(p, self.spec.extent, self.geom) for p in (p0, p1))
        danger = boundary <= 0 or any(G.segment_intersects_polygon(p0, p1, polygon)
                                     for polygon in self._inflated)
        if danger:
            margin = min([boundary] + [G.nominal_margin(p1, polygon, self.geom)
                                      for polygon in self._obstacles])
            safety = self.prereg['safety_continuity']
            severity = G.safety_severity_from_depth(-min(0., margin),
                floor=safety['severity_floor'], ref_depth_m=safety['severity_ref_depth_m']) if safety['enabled'] else 1.
            self.y[0] = max(self.y[0], severity)
        vertices = G.footprint_at(self.geom, p1, new.yaw).vertices
        x0, x1, y0, y1 = self.spec.extent
        outside = bool(np.any(vertices[:, 0] < x0) or np.any(vertices[:, 0] > x1)
                       or np.any(vertices[:, 1] < y0) or np.any(vertices[:, 1] > y1))
        history = self.history[0]
        history.append((t, new.x, new.y))
        stag = self.prereg['stagnation']
        while len(history) > 1 and history[1][0] <= t - stag['window_s'] + 1e-9:
            history.pop(0)
        distance = math.hypot(new.x - self.spec.goal[0], new.y - self.spec.goal[1])
        events = {'fall': new.height < .15 or new.tilt_deg > 60.,
                  'collision': collision, 'out_of_bounds': outside,
                  'goal_reached': distance <= self.goal_radius,
                  'stagnation': t >= stag['window_s'] - 1e-9 and
                      math.hypot(new.x - history[0][1], new.y - history[0][2]) < stag['min_displacement_m'],
                  'timeout': t >= self.horizon - 1e-9}
        label = next((key for key in LABELS if events[key]), None)
        row = {'physics_tick': physics_tick, 'env_id': 0, 't_s': t,
               'state': [new.x, new.y, new.yaw, new.vx, new.vy, new.wz, new.height, *new.quat],
               'applied': list(self.commands[0]), 'danger': bool(danger), 'safety_y': self.y[0],
               'events': events, 'label': label, 'z_J': self.budgets[0].z_J,
               'measured_step_J': work, 'goal_distance_m': distance}
        self.rows.append(row)
        if label:
            self.active[0] = False
            self.labels[0] = label
            self.terminal[0] = row
        return {'active_before': [True], 'ended': [0] if label else [],
                'active_after': list(self.active)}


def recorder_work(recorder, tick):
    if recorder.k != tick:
        raise ValueError('energy and physical step are out of sync')
    return recorder.energy_step[tick - 1, 0].item()
