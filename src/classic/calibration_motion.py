"""Play and check joint-space moves for simulated calibration."""

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .motion import INTERVAL, joint_targets
from .sim import Sim


MIN_TABLE_CLEARANCE = .02
WRIST_LIFT = .02


class CalibrationMotion:
    def __init__(self, station: Sim) -> None:
        self.station = station
        model = station.model
        self.probe = mujoco.MjData(model)
        base = model.body("base").id
        shoulder = model.body("shoulder").id
        hand = model.body("gripper").id
        wrist = model.body("wrist").id
        housing = model.geom("wrist_camera_housing").id
        bracket = model.geom("wrist_camera_mount").id
        wrist_pitch = model.mesh("wrist_roll_pitch_so101_v2").id
        colliders = [i for i in range(model.ngeom) if model.geom_contype[i]]
        base_geoms = [i for i in range(model.ngeom) if model.geom_bodyid[i] == base]
        moving_arm = [
            i for i in colliders if model.body_rootid[model.geom_bodyid[i]] == base
            and model.geom_bodyid[i] not in (base, shoulder)
        ]
        self.table = model.geom("table").id
        self.clearance_geoms = [*moving_arm, housing, bracket]
        pairs = []
        for camera_geom in (housing, bracket):
            for other in colliders + base_geoms:
                if camera_geom == bracket and model.geom_bodyid[other] == hand:
                    continue
                # The convex bracket fills the recess at its connection to the wrist pitch shell.
                if (camera_geom == bracket and model.geom_bodyid[other] == wrist
                        and model.geom_dataid[other] == wrist_pitch):
                    continue
                pairs.append((camera_geom, other))
        # The fixed base has only visual meshes. Check it against non-adjacent arm links.
        pairs.extend((geom, other) for geom in base_geoms for other in moving_arm)
        self.first, self.second = np.array(pairs).T
        # Use bounding spheres to avoid mesh distance queries for distant pairs.
        radii = model.geom_rbound.copy()
        radii[model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE] = np.inf
        self.radius_squared = (radii[self.first] + radii[self.second] + .001) ** 2

    def table_clearance(self, target: np.ndarray) -> float:
        model = self.station.model
        self.probe.qpos[:] = target
        mujoco.mj_kinematics(model, self.probe)
        return min(
            mujoco.mj_geomDistance(model, self.probe, self.table, geom, 1., None)
            for geom in self.clearance_geoms
        )

    def raise_wrist(self, target: np.ndarray, label: str) -> np.ndarray | None:
        clearance = self.table_clearance(target)
        if clearance >= MIN_TABLE_CLEARANCE:
            return target

        model = self.station.model
        camera = self.probe.body("wrist_camera_module")
        lift = max(WRIST_LIFT, MIN_TABLE_CLEARANCE - clearance + .001)
        position = camera.xpos + [0, 0, lift]
        axes = camera.xmat.reshape(3, 3).copy()
        lo, hi = model.actuator_ctrlrange[:5].T

        def residual(q: np.ndarray) -> np.ndarray:
            self.probe.qpos[:5] = q
            mujoco.mj_kinematics(model, self.probe)
            angle = Rotation.from_matrix(axes.T @ camera.xmat.reshape(3, 3)).as_rotvec()
            return np.r_[camera.xpos - position, .08 * angle]

        fit = least_squares(residual, target[:5], bounds=(lo, hi))
        raised = np.r_[fit.x, target[5]]
        new_clearance = self.table_clearance(raised)
        if (new_clearance < MIN_TABLE_CLEARANCE or np.linalg.norm(fit.fun[:3]) > .002
                or np.linalg.norm(fit.fun[3:]) > .08 * np.deg2rad(2)):
            print(f"Skipped {label}: cannot raise the wrist from {clearance * 1000:.1f} mm clearance.")
            return None

        print(f"Raised {label}: table clearance {clearance * 1000:.1f} → {new_clearance * 1000:.1f} mm.")
        return raised

    def collision(self, data: mujoco.MjData) -> str | None:
        model = self.station.model
        for contact in data.contact:
            if contact.dist < 0:
                return self.describe(contact.geom1, contact.geom2)
        offset = data.geom_xpos[self.first] - data.geom_xpos[self.second]
        nearby = np.einsum("ij,ij->i", offset, offset) <= self.radius_squared
        for first, second in zip(self.first[nearby], self.second[nearby]):
            if mujoco.mj_geomDistance(model, data, first, second, .001, None) < 0:
                return self.describe(first, second)
        return None

    def describe(self, first: int, second: int) -> str:
        model = self.station.model
        labels = []
        for index in (first, second):
            geom = model.geom(index)
            if geom.name:
                labels.append(geom.name)
            else:
                body = model.body(model.geom_bodyid[index]).name
                labels.append(f"{body}/{model.mesh(model.geom_dataid[index]).name}")
        return " / ".join(labels)

    def move(self, target: np.ndarray, label: str, *, required: bool = False) -> bool:
        station = self.station
        model = station.model
        start = station.joints()
        if collision := self.collision(station.data):
            raise RuntimeError(f"Cannot start {label}. Collision at current pose: {collision}.")
        # The eased commands follow the same line in joint space. Check it before playback.
        delta = target - start
        steps = max(1, int(np.ceil(np.max(np.abs(delta)) / .01)))
        for fraction in np.linspace(0, 1, steps + 1):
            self.probe.qpos[:] = start + delta * fraction
            mujoco.mj_forward(model, self.probe)
            if collision := self.collision(self.probe):
                message = f"{label}: {collision} at {fraction:.0%} of the joint path."
                if required:
                    raise RuntimeError(f"Collision on {message}")
                print(f"Skipped {message}")
                return False

        def check() -> None:
            if collision := self.collision(station.data):
                raise RuntimeError(f"Collision during {label}: {collision}.")

        try:
            for q in joint_targets(start, target, station.cfg.speed_rad_s):
                station.command(q, INTERVAL, check=check)
            station.command(target, .2, check=check)
            mujoco.mj_forward(model, station.data)
            check()
        except RuntimeError as exc:
            if station.viewer and station.viewer.is_running():
                station.viewer.sync()
                print(exc)
                input("Inspect the stopped move in the viewer. Press Enter to exit. ")
            raise
        return True
