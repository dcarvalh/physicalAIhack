"""Build the workshop arm, contact objects, and cameras in Isaac Lab."""

import isaaclab.sim as lab
import numpy as np
import torch
from asset_paths import HDRI_DIR, SCENE_ASSETS
from camera_calibration import CLASSIC_NAMES, render_projection, scale_intrinsics
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
from isaaclab.sensors import TiledCamera, TiledCameraCfg
from isaaclab.sim import SimulationContext
from isaacsim.core.utils.semantics import add_labels
from isaacsim.core.utils.stage import get_current_stage
from layout import layout
from lighting import Lighting
from planner import HOME
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade
from record import MASK_IDS
from scipy.spatial.transform import Rotation
from so101 import SO101_CFG
from so101_joints import JOINT_NAMES, LIMITS

# This is the joint mapping in the workshop's LeRobotSO101Interface.
LOW, HIGH = LIMITS.T


def normalized(q):
    u = np.clip((q - LOW) / (HIGH - LOW), 0, 1)
    return (u * [200, 200, 200, 200, 200, 100] - [100, 100, 100, 100, 100, 0]).astype(
        "float32"
    )


def camera_rot(eye, target, up):
    back = np.subtract(eye, target, dtype=float)
    back /= np.linalg.norm(back)
    right = np.cross(up, back)
    right /= np.linalg.norm(right)
    return Rotation.from_matrix(np.column_stack([right, np.cross(back, right), back]))


def object_prim(stage, path, item, origin, dynamic, material):
    body = UsdGeom.Xform.Define(stage, path)
    center = np.array(item["center"])
    size = item["size"]
    z = size[2] / 2 + 0.001 if dynamic else 0
    body.AddTranslateOp().Set(Gf.Vec3d(*(origin + [*item["xy"], z])))
    body.AddRotateZOp().Set(float(np.rad2deg(item["yaw"])))
    model = UsdGeom.Xform.Define(stage, path + "/Model")
    p = model.GetPrim()
    p.GetReferences().AddReference(str(SCENE_ASSETS / item["file"]))
    p.GetVariantSet("color").SetVariantSelection(item["color"])
    if dynamic:
        model.AddTranslateOp().Set(Gf.Vec3d(*(-center)))
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(0.018)
    model.AddScaleOp().Set(Gf.Vec3f(*([item["unit"]] * 3)))
    mesh = stage.GetPrimAtPath(path + "/Model/Mesh")
    UsdPhysics.CollisionAPI.Apply(mesh)
    UsdPhysics.MeshCollisionAPI.Apply(mesh).CreateApproximationAttr(
        "convexHull" if dynamic else "none"
    )
    contact = PhysxSchema.PhysxCollisionAPI.Apply(mesh)
    contact.CreateContactOffsetAttr(0.001)
    contact.CreateRestOffsetAttr(0.0)
    UsdShade.MaterialBindingAPI.Apply(mesh).Bind(material, materialPurpose="physics")


class Station:
    def __init__(self, args):
        self.fps = args.fps
        self.n = args.envs
        self.device = args.device
        self.calibrated_optics = {}
        self.camera_maps = {}
        self.camera_render_sizes = args.camera_sizes.copy()
        for name, entry in args.camera_calibration.items():
            width, height = args.camera_sizes[name]
            intrinsics = scale_intrinsics(entry["intrinsics"], entry["size"], (width, height))
            focal, pixel_map = render_projection(intrinsics, entry["distortion"], width, height)
            self.calibrated_optics[name] = (intrinsics, focal)
            if pixel_map is not None:
                self.camera_maps[name] = pixel_map
            self.camera_render_sizes[name] = max(2, width), max(2, height)
        self.physics = SimulationContext(
            lab.SimulationCfg(
                dt=1 / 120, device=args.device, render_interval=120 // args.fps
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
        self.inspection = np.array(args.inspection)
        cfg = SO101_CFG.copy()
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
                visual_material=lab.PreviewSurfaceCfg(diffuse_color=(0.29, 0.29, 0.29)),
            )
            surface.func(
                path + "/Table", surface, translation=tuple(origin + [0.15, 0, -0.02])
            )
            for kind in ("bricks", "plates"):
                for j, item in enumerate(info[kind]):
                    object_prim(
                        stage,
                        f"{path}/{kind}{j}",
                        item,
                        origin,
                        kind == "bricks",
                        material,
                    )
            for prim_name in (
                "Robot",
                "Table",
                "bricks0",
                "bricks1",
                "plates0",
                "plates1",
            ):
                add_labels(
                    stage.GetPrimAtPath(f"{path}/{prim_name}"), [prim_name.lower()]
                )
            info["lighting"] = {
                "global": sky,
                "station": lighting.spawn_station(stage, path, origin, args.seed + i),
            }
            self._spawn_cameras(args, info, path, origin)
        env = "/World/env_.*"
        cfg.prim_path, cfg.spawn = env + "/Robot", None
        self.robot = Articulation(cfg)
        self.bricks = [
            RigidObject(RigidObjectCfg(prim_path=f"{env}/bricks{j}", spawn=None))
            for j in (0, 1)
        ]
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
        self.ids = self.robot.find_joints(list(JOINT_NAMES), preserve_order=True)[0]
        self.hand = self.robot.find_bodies("gripper")[0][0]
        q = self.robot.data.default_joint_pos.clone()
        q[:, self.ids] = torch.as_tensor(HOME, device=self.device, dtype=q.dtype)
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        self.robot.set_joint_position_target(q)
        self.robot.write_data_to_sim()
        for _ in range(5):
            self.step(self.joints())
        for _ in range(4):
            self.physics.render()
        print(
            "Robot base pose:",
            self.robot.data.root_state_w[0, :7].cpu().tolist(),
            flush=True,
        )

    def _spawn_cameras(self, args, info, path, origin):
        # The two fixed poses use the table frame. The wrist pose uses the gripper frame.
        for name, pos, target, up, vfov in [
            ("side", [0.65, -0.08, 0.12], self.inspection, [0, 0, 1], args.d415_vfov),
            (
                "overhead",
                [0.63, 0.025, 0.30],
                [0.20, 0, 0.02],
                [0, 0, 1],
                args.d415_vfov,
            ),
            ("wrist", info["wrist_xyz"], None, [0, 1, 0], args.wrist_vfov),
        ]:
            wrist = name == "wrist"
            width, height = args.camera_sizes[name]
            aperture = 20.955
            vertical_aperture = None
            entry = args.camera_calibration.get(name)
            if entry is not None:
                pos, quat = entry["pos"], entry["quat_wxyz"]
                intrinsics, focal_px = self.calibrated_optics[name]
                _, fy, _, cy = intrinsics
                top = np.arctan((cy + 0.5) / fy)
                bottom = np.arctan((height - cy - 0.5) / fy)
                vfov = float(np.rad2deg(top + bottom))
                render_width, render_height = self.camera_render_sizes[name]
                focal = aperture * focal_px / render_width
                vertical_aperture = aperture * render_height / render_width
            else:
                # Apply mount jitter to a fixed nominal optical axis.
                if wrist:
                    rot = Rotation.from_euler("x", -45, degrees=True)
                    rot *= Rotation.from_euler("xyz", info["wrist_rpy_deg"], degrees=True)
                else:
                    rot = camera_rot(pos, target, up)
                quat = rot.as_quat()[[3, 0, 1, 2]].tolist()
                focal = aperture * height / width / (2 * np.tan(np.deg2rad(vfov) / 2))
            location = pos if wrist else origin + pos
            parent = path + ("/Robot/gripper" if wrist else "")
            cam = lab.PinholeCameraCfg(
                horizontal_aperture=aperture,
                vertical_aperture=vertical_aperture,
                focal_length=float(focal),
                clipping_range=(0.015, 2.0),
            )
            cam.func(
                f"{parent}/{name}",
                cam,
                translation=tuple(location),
                orientation=tuple(quat),
            )
            settings = {
                "pos": list(pos),
                "quat_wxyz": quat,
                "vfov_deg": vfov,
                "width": width,
                "height": height,
                "parent": "gripper" if wrist else "table",
            }
            if entry is not None:
                settings.update(
                    classic_camera=CLASSIC_NAMES[name],
                    intrinsics=intrinsics,
                    distortion=entry["distortion"],
                )
            info.setdefault("cameras", {})[name] = settings
        if args.camera_calibration:
            del info["wrist_xyz"], info["wrist_rpy_deg"]

    def joints(self):
        return self.robot.data.joint_pos[:, self.ids].detach().cpu().numpy().copy()

    def truth(self, i):
        local = self.origins[i]
        pose = self.bricks[0].data.root_state_w[i, :7].cpu().numpy().copy()
        pose[:3] -= local
        distractor = self.bricks[1].data.root_state_w[i, :7].cpu().numpy().copy()
        distractor[:3] -= local
        hand = self.robot.data.body_state_w[i, self.hand, :7].cpu().numpy().copy()
        hand[:3] -= local
        plate = self.layouts[i]["plates"][0]
        return {
            "brick_xyz_wxyz": pose,
            "other_brick_xyz_wxyz": distractor,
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

    def step_normalized(self, action):
        unit = (np.array(action) + [100, 100, 100, 100, 100, 0]) / [
            200,
            200,
            200,
            200,
            200,
            100,
        ]
        self.step((LOW + np.clip(unit, 0, 1) * (HIGH - LOW))[None, :])

    def step(self, targets):
        q = torch.as_tensor(
            np.asarray(targets), dtype=torch.float32, device=self.device
        )
        self.robot.set_joint_position_target(q, joint_ids=self.ids)
        dt = self.physics.get_physics_dt()
        for _ in range(round(1 / (dt * self.fps))):
            self.robot.write_data_to_sim()
            self.physics.step(render=False)
            self.robot.update(dt)
            for brick in self.bricks:
                brick.update(dt)
        self.physics.render()
        for camera in self.cams.values():
            camera.update(1 / self.fps)
