"""Run the station with the Isaac Sim 6.2 pip packages and PhysX."""

import cv2
import numpy as np
import omni.physics.tensors as tensors
import omni.replicator.core as rep
import omni.timeline
import omni.usd
import torch
from isaacsim.sensors.experimental.rtx import TiledCameraSensor
from isaacsim.core.simulation_manager import SimulationManager
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade

from actuator_profile import joint_overrides
from asset_paths import HDRI_DIR, SCENE_ASSETS, STATION_ARM_USD
from layout import layout
from lighting import Lighting
from camera_randomization import sensor_rgb
from gripper_wrench import GripperWrenches, PROFILE_LINK, pulse_schedule
from planner import HOME
from so101_joints import JOINT_NAMES, normalized
from station_geometry import StationGeometry, tape_strips
from station_pool import ObjectPool, spawn_pool
from station_surface import TABLE_RGB, contact_material, station_materials, table_finish, table_smudges


def box(stage, path, center, size, color):
    shape = UsdGeom.Cube.Define(stage, path)
    shape.CreateSizeAttr(1)
    shape.AddTranslateOp().Set(Gf.Vec3d(*center))
    shape.AddScaleOp().Set(Gf.Vec3d(*size))
    shape.CreateDisplayColorAttr([color])
    return shape.GetPrim()


def table(stage, path, origin, bounds, material=None):
    surface = box(
        stage,
        path + "/Table",
        origin + [0.15, 0, -0.02],
        (1.1, 1.1, 0.04),
        TABLE_RGB,
    )
    if material is not None:
        UsdShade.MaterialBindingAPI.Apply(surface).Bind(material, materialPurpose="physics")
    UsdPhysics.CollisionAPI.Apply(surface)
    contact = PhysxSchema.PhysxCollisionAPI.Apply(surface)
    contact.CreateContactOffsetAttr(0.001)
    contact.CreateRestOffsetAttr(0)
    UsdGeom.Xform.Define(stage, path + "/Tape")
    for i, (x, y, w, h) in enumerate(tape_strips(bounds)):
        box(
            stage,
            path + f"/Tape/edge{i}",
            origin + [x, y, 0.0002 + i * 0.00002],
            (w, h, 0.0004),
            (0.018,) * 3,
        )


def pose_wxyz(transform, origin):
    # PhysX tensors store quaternion components in x, y, z, w order.
    result = transform.cpu().numpy()[[0, 1, 2, 6, 3, 4, 5]].copy()
    result[:3] -= origin
    return result


class Station(StationGeometry):
    def __init__(self, args):
        self.n, self.fps = args.envs, args.fps
        self.physics_hz = args.physics_hz
        self.frame_index = self.elapsed_ticks = 0
        self.device = args.device
        self._prepare_cameras(args)
        self.stage = stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.Xform.Define(stage, "/World")
        scene = UsdPhysics.Scene.Define(stage, "/World/Physics")
        scene.CreateGravityDirectionAttr((0, 0, -1))
        scene.CreateGravityMagnitudeAttr(9.81)
        px = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
        px.CreateSolverTypeAttr("TGS")
        SimulationManager.setup_simulation(dt=1 / args.physics_hz, device=args.device)
        # Isaac Sim converts the step duration to an integer rate. Restore the exact rate.
        px.CreateTimeStepsPerSecondAttr().Set(args.physics_hz)
        SimulationManager.enable_fabric(True)
        self.origins = np.zeros((self.n, 3))
        self.origins[:, 1] = 3 * np.arange(self.n)
        lighting = Lighting(args.lighting, HDRI_DIR, args.seed)
        sky = lighting.spawn_global(stage)
        material = contact_material(stage, "/World/PlasticContact", 1.2, 1.0)
        self.surface_settings = []
        self.layouts = []
        self.camera_paths = {}
        for i, origin in enumerate(self.origins):
            info = layout(
                args.seed + i,
                SCENE_ASSETS,
                args.shape,
                args.brick_color,
                args.plate_color,
            )
            self.layouts.append(info)
            path = f"/World/env_{i:06d}"
            UsdGeom.Xform.Define(stage, path)
            robot = UsdGeom.Xform.Define(stage, path + "/Robot")
            robot.GetPrim().GetReferences().AddReference(str(STATION_ARM_USD))
            robot.GetPrim().GetAttribute("xformOp:translate").Set(Gf.Vec3d(*origin))
            anchor = UsdPhysics.FixedJoint.Get(stage, path + "/Robot/root_joint")
            anchor.CreateLocalPos0Attr().Set(Gf.Vec3f(*origin))
            base = stage.GetPrimAtPath(path + "/Robot/base")
            # The articulation root must contain both the base link and the world joint.
            base.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            base.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
            UsdPhysics.ArticulationRootAPI.Apply(robot.GetPrim())
            articulation = PhysxSchema.PhysxArticulationAPI.Apply(robot.GetPrim())
            articulation.CreateEnabledSelfCollisionsAttr(False)
            articulation.CreateSolverPositionIterationCountAttr(32)
            articulation.CreateSolverVelocityIterationCountAttr(1)
            for link in robot.GetPrim().GetChildren():
                if link.HasAPI(UsdPhysics.RigidBodyAPI):
                    PhysxSchema.PhysxRigidBodyAPI.Apply(
                        link
                    ).CreateMaxDepenetrationVelocityAttr(5.0)
            table_material = None
            if args.domain_randomization:
                materials, settings = station_materials(stage, path, info["seed"])
                material = materials["Plastic"]
                table_material = materials["Table"]
                self.surface_settings.append(settings)
            table(stage, path, origin, info["tape_bounds"], table_material)
            spawn_pool(stage, path, origin, info["plates"], material, args.shape,
                       smudges=args.domain_randomization)
            self._configure_station(args, info, path, origin, lighting, sky)

        self.sensors = {}
        self.camera_indices = {}
        # A tiled render product shares its projection. Batch each view across stations.
        for name, size in self.camera_render_sizes.items():
            paths = [path for path, view in self.camera_paths.items() if view == name]
            sensor = TiledCameraSensor(paths, resolution=size[::-1], annotators=["rgb"])
            self.sensors[name] = sensor
            for index, path in enumerate(sensor.camera.paths):
                self.camera_indices[path] = index

        omni.timeline.get_timeline_interface().play()
        SimulationManager.initialize_physics()
        if not np.isclose(SimulationManager.get_physics_dt(), 1 / args.physics_hz):
            raise RuntimeError("The physics step does not match the capture settings.")
        self.sim_view = tensors.create_simulation_view(
            "torch", stage_id=omni.usd.get_context().get_stage_id()
        )
        self.sim_view.set_subspace_roots("/")
        self.arm = self.sim_view.create_articulation_view("/World/env_*/Robot")
        self.pool = ObjectPool(self.sim_view, stage, self.origins)
        if self.arm.count != self.n:
            raise RuntimeError("PhysX did not load each arm.")
        self.rows = torch.arange(self.n, device=self.device, dtype=torch.int32)
        meta = self.arm.shared_metatype
        if not meta.fixed_base:
            raise RuntimeError("PhysX must load the station arm with a fixed base.")
        self.ids = [meta.dof_names.index(name) for name in JOINT_NAMES]
        self.hand = meta.link_names.index("gripper")
        np.testing.assert_allclose(
            self.arm.get_root_transforms()[:, :3].cpu().numpy(), self.origins, atol=1e-4
        )
        self._configure_drives(args.actuator_profile)
        self._settle(args)

    def plan_gripper_wrench(self, i, frames):
        layout = self.layouts[i]
        plan = pulse_schedule(layout["seed"], frames, self.fps, self.physics_hz, self.wrench_profile)
        self.gripper_wrenches.schedule(i, plan)
        layout["gripper_wrench"] = plan

    def _settle(self, args):
        self.gripper_wrenches = None
        if getattr(args, "gripper_wrench", False):
            self.wrench_profile = getattr(args, "wrench_profile", "wrist")
            link_index = self.arm.shared_metatype.link_names.index(PROFILE_LINK[self.wrench_profile])
            self.gripper_wrenches = GripperWrenches(self.arm, link_index, self.rows)
        if args.domain_randomization:
            self._randomize_station()
        self.pool.reset(self.layouts)
        q = self.arm.get_dof_positions().clone()
        q[:, self.ids] = torch.as_tensor(HOME, device=self.device, dtype=q.dtype)
        self.arm.set_dof_positions(q, self.rows)
        self.arm.set_dof_velocities(torch.zeros_like(q), self.rows)
        self.arm.set_dof_position_targets(q, self.rows)
        # Start the render products before PhysX publishes the final gripper pose.
        if not hasattr(self, "frames"):
            for _ in range(30):
                self.render()
                if all(frame is not None for frame in self.frames.values()):
                    break
            else:
                raise RuntimeError("The station cameras did not return pixels.")
        SimulationManager.step(steps=2 * self.physics_hz, update_fabric=True)
        self.render()
        self._record_settled_poses(args)
        self.frame_index = self.elapsed_ticks = 0

    def _configure_drives(self, profile):
        stiffnesses = (55.0, 30.0, 25.0, 12.0, 7.0, 4.0)
        dampings = (0.7, 0.8, 0.7, 0.5, 0.5, 0.3)
        overrides = {}
        fields = {
            "stiffness": "stiffnesses",
            "damping": "dampings",
            "effort_limit_sim": "max_forces",
            "velocity_limit_sim": "max_velocities",
        }
        self.gain_baselines = {}
        for field, attr in fields.items():
            getter = getattr(self.arm, "get_dof_" + attr)
            values = getter().clone()
            for j, (name, col) in enumerate(zip(JOINT_NAMES, self.ids, strict=True)):
                settings = joint_overrides(name, stiffnesses[j], profile)
                if settings:
                    overrides[name] = settings
                baseline = {
                    "stiffness": stiffnesses[j],
                    "damping": dampings[j],
                    "effort_limit_sim": 30.0,
                }
                if field in settings or field in baseline:
                    values[:, col] = (
                        settings[field] if field in settings else baseline[field]
                    )
            getattr(self.arm, "set_dof_" + attr)(values, self.rows.to(values.device))
            torch.testing.assert_close(getter(), values)
            if field in ("stiffness", "damping"):
                self.gain_baselines[attr] = values
        self.actuator_profile = {**profile, "actuators": overrides}

    def _randomize_station(self):
        scales = []
        for i, (origin, info) in enumerate(zip(self.origins, self.layouts, strict=True)):
            seed = info["seed"]
            rng = np.random.default_rng([seed, 603])
            scales.append(rng.uniform(0.92, 1.08, (2, len(self.ids))))
            settings = info.setdefault("domain_randomization", {})
            settings["contact"] = self.surface_settings[i]
            path = f"/World/env_{i:06d}"
            settings["table_smudges"] = table_smudges(self.stage, path, origin, seed)
            settings["table_finish"] = table_finish(self.stage, path, seed)
            settings["drives"] = {name: {} for name in JOINT_NAMES}

        scales = np.asarray(scales)
        for axis, (field, attr) in enumerate([("stiffness", "stiffnesses"), ("damping", "dampings")]):
            values = self.gain_baselines[attr].clone()
            factors = torch.as_tensor(scales[:, axis], device=values.device, dtype=values.dtype)
            values[:, self.ids] *= factors
            getattr(self.arm, "set_dof_" + attr)(values, self.rows.to(values.device))
            actual = getattr(self.arm, "get_dof_" + attr)()
            torch.testing.assert_close(actual, values)
            for info, row in zip(self.layouts, actual[:, self.ids].cpu().tolist(), strict=True):
                for name, value in zip(JOINT_NAMES, row, strict=True):
                    info["domain_randomization"]["drives"][name][field] = value

    def _create_camera(self, path, location, quat, aperture, vertical_aperture, focal):
        name = path.rsplit("/", 1)[1]
        width, height = self.camera_render_sizes[name]
        cam = UsdGeom.Camera.Define(self.stage, path)
        cam.AddTranslateOp().Set(Gf.Vec3d(*location))
        cam.AddOrientOp().Set(Gf.Quatf(*quat))
        cam.CreateHorizontalApertureAttr(aperture)
        cam.CreateVerticalApertureAttr(vertical_aperture or aperture * height / width)
        cam.CreateFocalLengthAttr(float(focal))
        cam.CreateClippingRangeAttr((0.015, 2.0))
        self.camera_paths[path] = name

    def render(self):
        rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=False)
        self.frames = {}
        for name, sensor in self.sensors.items():
            batch, _ = sensor.get_data("rgb")
            self.frames[name] = None if batch is None else batch.numpy()

    def joints(self):
        return self.arm.get_dof_positions()[:, self.ids].cpu().numpy().copy()

    def truth(self, i):
        origin = self.origins[i]
        plate = self.layouts[i]["plates"][0]
        poses = self.pool.poses(i)
        others = poses[1:]
        return {
            "brick_xyz_wxyz": poses[0],
            "other_bricks_xyz_wxyz": others,
            **({"other_brick_xyz_wxyz": others[0]} if len(others) else {}),
            "gripper_xyz_wxyz": pose_wxyz(
                self.arm.get_link_transforms()[i, self.hand], origin
            ),
            "plate_xyz_yaw": np.array(
                [*plate["xy"], 0.0, plate["yaw"]], dtype=np.float32
            ),
        }

    def step(self, targets):
        q = self.arm.get_dof_positions().clone()
        q[:, self.ids] = torch.as_tensor(targets, device=self.device, dtype=q.dtype)
        self.arm.set_dof_position_targets(q, self.rows)
        first_tick = self.elapsed_ticks
        steps = self.next_physics_steps()
        if self.gripper_wrenches is None:
            SimulationManager.step(steps=steps, update_fabric=True)
        else:
            for tick in range(first_tick, self.elapsed_ticks):
                self.gripper_wrenches.apply_tick(tick)
                SimulationManager.step(steps=1, update_fabric=True)
        self.render()

    def read(self, i=0):
        images = {}
        for name in self.camera_render_sizes:
            parent = "/Robot/gripper" if name == "wrist" else ""
            path = f"/World/env_{i:06d}{parent}/{name}"
            index = self.camera_indices[path]
            pixels = self.frames[name][index]
            if path in self.camera_transforms:
                pixels = sensor_rgb(pixels, self.camera_transforms[path], self.frame_index)
            elif name in self.camera_maps:
                pixels = cv2.remap(pixels, self.camera_maps[name], None, cv2.INTER_LINEAR)
            images[name + "_rgb"] = np.ascontiguousarray(pixels)
        return normalized(self.joints()[i]), images, self.truth(i)
