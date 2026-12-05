"""Build the workshop arm, contact objects, and cameras in Isaac Lab."""

import isaaclab.sim as lab
import numpy as np
import torch
from actuator_profile import configure_actuators, verify_actuators
from asset_paths import HDRI_DIR, SCENE_ASSETS, STATION_ARM_USD
from isaaclab.assets import Articulation
from isaaclab.sensors import TiledCamera, TiledCameraCfg
from isaaclab.sim import SimulationContext
from isaacsim.core.utils.semantics import add_labels
from isaacsim.core.utils.stage import get_current_stage
from layout import layout
from lighting import Lighting
from planner import HOME
from pxr import UsdGeom, UsdShade
from record import MASK_IDS
from so101 import SO101_CFG
from so101_joints import JOINT_NAMES, normalized
from station_geometry import StationGeometry
from station_pool import ObjectPool, spawn_pool

def spawn_tape(stage, path, origin, bounds):
    root = UsdGeom.Xform.Define(stage, path)
    add_labels(root.GetPrim(), ["table"])
    (x0, y0), (x1, y1) = bounds
    width = 0.016
    strip = lab.CuboidCfg(
        size=(1, 1, 0.0004),
        visual_material=lab.PreviewSurfaceCfg(diffuse_color=(0.018, 0.017, 0.017)),
    )
    edges = (
        (((x0 + x1) / 2, y0 - width / 2), (x1 - x0 + 2 * width, width)),
        (((x0 + x1) / 2, y1 + width / 2), (x1 - x0 + 2 * width, width)),
        ((x0 - width / 2, (y0 + y1) / 2), (width, y1 - y0)),
        ((x1 + width / 2, (y0 + y1) / 2), (width, y1 - y0)),
    )
    for index, (xy, size) in enumerate(edges):
        edge = strip.replace(size=(*size, strip.size[2]))
        edge.func(
            f"{path}/edge{index}", edge, translation=tuple(origin + [*xy, 0.0002])
        )


class Station(StationGeometry):
    def __init__(self, args):
        self.physics_hz = args.physics_hz
        self.frame_index = self.elapsed_ticks = 0
        self.fps = args.fps
        self.n = args.envs
        self.device = args.device
        self._prepare_cameras(args)
        self.physics = SimulationContext(
            lab.SimulationCfg(
                # Isaac Sim truncates the reciprocal to get an integer rate.
                dt=float(np.nextafter(1 / args.physics_hz, 0.0)),
                device=args.device,
                render_interval=args.physics_hz // args.fps,
            )
        )
        self.physics.set_camera_view([0.62, -0.52, 0.40], [0.20, 0, 0.07])
        self.stage = stage = get_current_stage()
        lighting = Lighting(args.lighting, HDRI_DIR, args.seed)
        sky = lighting.spawn_global(stage)
        # Give each task object one label across all its meshes and all camera views.
        mask_colors = {
            f"class:{label}": (pixel, 0, 0, 255)
            for label, pixel in MASK_IDS.items()
            if pixel
        }
        mask_colors.update(
            {"class:UNLABELLED": (0, 0, 0, 255), "class:BACKGROUND": (0, 0, 0, 255)}
        )
        self.layouts = []
        self.origins = np.zeros((self.n, 3))
        self.origins[:, 1] = 3.0 * np.arange(self.n)
        cfg = SO101_CFG.copy()
        cfg.spawn.usd_path = str(STATION_ARM_USD)
        overrides = configure_actuators(cfg, args.actuator_profile)
        self.actuator_profile = {**args.actuator_profile, "actuators": overrides}
        # Spawn each scene once. All arms and cameras use batched tensor views.
        friction = lab.RigidBodyMaterialCfg(
            static_friction=1.2, dynamic_friction=1.0, restitution=0.0
        )
        friction.func("/World/PlasticContact", friction)
        material = UsdShade.Material.Get(stage, "/World/PlasticContact")
        for i, origin in enumerate(self.origins):
            info = layout(
                args.seed + i, SCENE_ASSETS, args.shape, args.brick_color, args.plate_color
            )
            self.layouts.append(info)
            path = f"/World/env_{i:06d}"
            UsdGeom.Xform.Define(stage, path)
            cfg.spawn.func(path + "/Robot", cfg.spawn, translation=tuple(origin))
            surface = lab.CuboidCfg(
                size=(1.1, 1.1, 0.04),
                collision_props=lab.CollisionPropertiesCfg(
                    contact_offset=0.001, rest_offset=0
                ),
                visual_material=lab.PreviewSurfaceCfg(diffuse_color=(0.66, 0.63, 0.57)),
            )
            surface.func(
                path + "/Table", surface, translation=tuple(origin + [0.15, 0, -0.02])
            )
            spawn_tape(stage, path + "/Tape", origin, info["tape_bounds"])
            spawn_pool(stage, path, origin, info["plates"], material, add_labels)
            for name in ("Robot", "Table"):
                add_labels(stage.GetPrimAtPath(f"{path}/{name}"), [name.lower()])
            self._configure_station(args, info, path, origin, lighting, sky)

        env = "/World/env_.*"
        cfg.prim_path, cfg.spawn = env + "/Robot", None
        self.robot = Articulation(cfg)
        self.cams = {}
        for name, (width, height) in self.camera_render_sizes.items():
            parent = "/Robot/gripper" if name == "wrist" else ""
            streams = ["rgb", "semantic_segmentation"]
            if name != "wrist":
                streams.append("distance_to_image_plane")
            self.cams[name] = TiledCamera(
                TiledCameraCfg(
                    prim_path=f"{env}{parent}/{name}",
                    width=width,
                    height=height,
                    spawn=None,
                    data_types=streams,
                    colorize_semantic_segmentation=True,
                    semantic_segmentation_mapping=mask_colors,
                    depth_clipping_behavior="zero",
                )
            )
        self.physics.reset()
        if not np.isclose(self.physics.get_physics_dt(), 1 / args.physics_hz):
            raise RuntimeError("The physics step does not match the capture settings.")
        self.ids = self.robot.find_joints(list(JOINT_NAMES), preserve_order=True)[0]
        verify_actuators(self.robot, self.ids, JOINT_NAMES, overrides)
        self.hand = self.robot.find_bodies("gripper")[0][0]
        self.pool = ObjectPool(self.physics.physics_sim_view, stage, self.origins)
        self._settle(args)

    def _settle(self, args):
        self.pool.reset(self.layouts)
        self.robot.reset()
        q = self.robot.data.default_joint_pos.clone()
        q[:, self.ids] = torch.as_tensor(HOME, device=self.device, dtype=q.dtype)
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        self.robot.set_joint_position_target(q)
        self.robot.write_data_to_sim()
        # Keep the arm at home while gravity and contact determine the initial poses.
        self._advance_physics(2 * self.physics_hz)
        self._record_settled_poses(args)
        self.frame_index = self.elapsed_ticks = 0
        for _ in range(4):
            self.physics.render()
        for camera in self.cams.values():
            camera.update(1 / self.fps, force_recompute=True)

    def _create_camera(self, path, location, quat, aperture, vertical_aperture, focal):
        cam = lab.PinholeCameraCfg(
            horizontal_aperture=aperture,
            vertical_aperture=vertical_aperture,
            focal_length=float(focal),
            clipping_range=(0.015, 2.0),
        )
        cam.func(
            path,
            cam,
            translation=tuple(location),
            orientation=tuple(quat),
        )

    def joints(self):
        return self.robot.data.joint_pos[:, self.ids].detach().cpu().numpy().copy()

    def truth(self, i):
        local = self.origins[i]
        poses = self.pool.poses(i)
        pose, others = poses[0], poses[1:]
        hand = self.robot.data.body_state_w[i, self.hand, :7].cpu().numpy().copy()
        hand[:3] -= local
        plate = self.layouts[i]["plates"][0]
        return {
            "brick_xyz_wxyz": pose,
            "other_bricks_xyz_wxyz": others,
            **({"other_brick_xyz_wxyz": others[0]} if len(others) else {}),
            "gripper_xyz_wxyz": hand,
            "plate_xyz_yaw": np.array(
                [*plate["xy"], 0.0, plate["yaw"]], dtype="float32"
            ),
        }

    def read(self, i=0):
        images = {}
        for name, camera in self.cams.items():
            output = camera.data.output
            images[name + "_rgb"] = (
                output["rgb"][i, :, :, :3].contiguous().cpu().numpy()
            )
            images[name + "_mask"] = (
                output["semantic_segmentation"][i, :, :, 0].contiguous().cpu().numpy()
            )
            if name != "wrist":
                images[name + "_depth"] = (
                    output["distance_to_image_plane"][i, :, :, 0]
                    .contiguous()
                    .cpu()
                    .numpy()
                )
            if name in self.camera_maps:
                import cv2

                pixel_map = self.camera_maps[name]
                for stream in ("rgb", "mask", "depth"):
                    key = f"{name}_{stream}"
                    if key in images:
                        interpolation = cv2.INTER_LINEAR if stream == "rgb" else cv2.INTER_NEAREST
                        images[key] = cv2.remap(images[key], pixel_map, None, interpolation)
        return normalized(self.joints()[i]), images, self.truth(i)

    def step(self, targets):
        q = torch.as_tensor(
            np.asarray(targets), dtype=torch.float32, device=self.device
        )
        self.robot.set_joint_position_target(q, joint_ids=self.ids)
        # Select the physics tick nearest to the next policy update.
        steps = self.next_physics_steps()
        self._advance_physics(steps)
        self.physics.render()
        for camera in self.cams.values():
            camera.update(steps / self.physics_hz)

    def _advance_physics(self, steps):
        dt = self.physics.get_physics_dt()
        for _ in range(steps):
            self.robot.write_data_to_sim()
            self.physics.step(render=False)
            self.robot.update(dt)
