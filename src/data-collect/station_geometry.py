"""Scene geometry and optical settings shared by the Isaac Sim collectors."""

import numpy as np
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation

from layout import PALETTE, layout
from lighting import Lighting
from asset_paths import SCENE_ASSETS, HDRI_DIR
from camera_calibration import CLASSIC_NAMES, inspection_point, render_projection, scale_intrinsics
from camera_randomization import sample_camera
from so101_joints import LOW, HIGH


def tape_strips(bounds):
    """Black tape around the arena with cross-strips near the plates and camera."""
    (x0, y0), (x1, y1) = bounds
    width = 0.018
    middle = (x0 + x1) / 2
    length = x1 - x0 + 2 * width
    return [
        (x0 - width / 2, (y0 + y1) / 2, width, y1 - y0 + 0.045),
        (x1 + width / 2, (y0 + y1) / 2, width, y1 - y0 + 0.030),
        (middle, y0 - width / 2, length + 0.018, width),
        (middle, y1 + width / 2, length + 0.012, width),
        (middle, y0 + 0.031, length, width * 0.75),
        (middle, y1 - 0.041, length, width * 0.85),
    ]


def camera_rot(eye, target, up):
    back = np.subtract(eye, target, dtype=float)
    back /= np.linalg.norm(back)
    right = np.cross(up, back)
    right /= np.linalg.norm(right)
    return Rotation.from_matrix(np.column_stack([right, np.cross(back, right), back]))


def object_prim(stage, path, item, origin, dynamic, material):
    body = UsdGeom.Xform.Define(stage, path)
    center = np.array(item["center"])
    z = item["spawn_z"] if dynamic else 0
    body.AddTranslateOp().Set(Gf.Vec3d(*(origin + [*item["xy"], z])))
    if dynamic:
        body.AddOrientOp().Set(Gf.Quatf(*item["spawn_quat_wxyz"]))
    else:
        body.AddRotateZOp().Set(float(np.rad2deg(item["yaw"])))
    model = UsdGeom.Xform.Define(stage, path + "/Model")
    p = model.GetPrim()
    p.GetReferences().AddReference(str(SCENE_ASSETS / item["file"]))
    p.GetVariantSet("color").SetVariantSelection(item["color"])
    if item["color"] in PALETTE:
        shader = UsdShade.Shader.Get(stage, path + "/Model/Plastic/Surface")
        shader.GetInput("diffuseColor").Set(Gf.Vec3f(*PALETTE[item["color"]]))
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


class StationGeometry:
    def reset(self, args):
        lighting = Lighting(args.lighting, HDRI_DIR, args.seed)
        sky = lighting.spawn_global(self.stage)
        for i, origin in enumerate(self.origins):
            seed = args.seed + i
            path = f"/World/env_{i:06d}"
            info = layout(seed, SCENE_ASSETS, args.shape, args.brick_color, args.plate_color)
            self._configure_station(args, info, path, origin, lighting, sky, update=True)
            self.layouts[i] = info
        self._settle(args)

    def _configure_station(self, args, info, path, origin, lighting, sky, update=False):
        info["lighting"] = {
            "global": sky,
            "station": lighting.spawn_station(self.stage, path, origin, info["seed"]),
        }
        self._spawn_cameras(args, info, path, origin, update)
        camera = info["cameras"][args.inspection_camera]
        info["inspection_xyz"] = args.inspection or inspection_point(
            info["seed"], camera["pos"], camera["quat_wxyz"], camera
        ).tolist()

    def brick_speed(self, i):
        return self.pool.velocities(i)[0, :3].norm().item()

    def _brick_velocities(self, i):
        return self.pool.velocities(i)

    def _record_settled_poses(self, args):
        for i, info in enumerate(self.layouts):
            truth = self.truth(i)
            poses = [truth["brick_xyz_wxyz"], *truth["other_bricks_xyz_wxyz"]]
            items = info["bricks"] + info["plate_bricks"]
            info["settle_seconds"] = 2.0
            info["settled"] = True
            for item, pose, velocity in zip(items, poses, self._brick_velocities(i), strict=True):
                item["settled_xyz_wxyz"] = pose.tolist()
                if not (velocity[:3].norm().item() < 0.005 and velocity[3:].norm().item() < 0.1):
                    info["settled"] = False
                if "plate_color" in item:
                    plate = next(p for p in info["plates"] if p["color"] == item["plate_color"])
                    if np.linalg.norm(pose[:2] - plate["xy"]) > min(plate["size"][:2]) / 2:
                        info["settled"] = False
                else:
                    lower, upper = info["tape_bounds"]
                    if np.any(pose[:2] < lower) or np.any(pose[:2] > upper):
                        info["settled"] = False
        if args.mode == "sim-teleop" and not self.layouts[0]["settled"]:
            raise RuntimeError("The bricks did not settle in their starting areas.")

    def next_physics_steps(self):
        self.frame_index += 1
        next_tick = (self.frame_index * self.physics_hz + self.fps // 2) // self.fps
        steps = next_tick - self.elapsed_ticks
        self.elapsed_ticks = next_tick
        return steps

    def _prepare_cameras(self, args):
        self.calibrated_optics = {}
        self.camera_maps = {}
        self.camera_render_sizes = args.camera_sizes.copy()
        self.camera_transforms = {}
        for name, (width, height) in args.camera_sizes.items():
            entry = args.camera_calibration.get(name)
            if entry is not None:
                intrinsics = scale_intrinsics(entry["intrinsics"], entry["size"], (width, height))
                distortion = entry["distortion"]
            elif args.domain_randomization:
                vfov = args.wrist_vfov if name == "wrist" else args.d415_vfov
                fy = height / (2 * np.tan(np.deg2rad(vfov) / 2))
                intrinsics = [fy, fy, (width - 1) / 2, (height - 1) / 2]
                distortion = [0.0] * 5
            else:
                continue
            focal, pixel_map = render_projection(intrinsics, distortion, width, height)
            # Leave a margin for small changes to the output intrinsics.
            if args.domain_randomization:
                focal *= 0.96
            elif pixel_map is not None:
                self.camera_maps[name] = pixel_map
            self.calibrated_optics[name] = (intrinsics, focal)
            self.camera_render_sizes[name] = max(2, width), max(2, height)

    def _spawn_cameras(self, args, info, path, origin, update=False):
        # The two fixed poses use the table frame. The wrist pose uses the gripper frame.
        for name, pos, target, up, vfov in [
            (
                "side",
                [0.264, 0.299, 0.136],
                [0.276, 0.200, 0.133],
                [0, 0, 1],
                args.d415_vfov,
            ),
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
            entry = args.camera_calibration.get(name)
            active = name in self.camera_render_sizes
            width, height = args.camera_sizes.get(name, entry["size"] if entry else (640, 360))
            aperture = 20.955
            vertical_aperture = None
            if entry:
                pos, quat = entry["pos"], entry["quat_wxyz"]
            else:
                if wrist:
                    rot = Rotation.from_euler("x", -45, degrees=True)
                    if args.domain_randomization:
                        pos = [-0.005, 0.060, -0.062]
                    else:
                        rot *= Rotation.from_euler("xyz", info["wrist_rpy_deg"], degrees=True)
                else:
                    rot = camera_rot(pos, target, up)
                quat = rot.as_quat()[[3, 0, 1, 2]].tolist()

            parent = path + ("/Robot/gripper" if wrist else "")
            camera_path = f"{parent}/{name}"
            sensor = None
            intrinsics = None
            if name in self.calibrated_optics:
                intrinsics, focal_px = self.calibrated_optics[name]
                distortion = entry["distortion"] if entry else [0.0] * 5
                if args.domain_randomization:
                    pos, quat, intrinsics, sensor, transform = sample_camera(
                        info["seed"], name, pos, quat, intrinsics, distortion,
                        (width, height), focal_px
                    )
                    self.camera_transforms[camera_path] = transform
                render_width, render_height = self.camera_render_sizes[name]
                focal = aperture * focal_px / render_width
                vertical_aperture = aperture * render_height / render_width
            else:
                focal = aperture * height / width / (2 * np.tan(np.deg2rad(vfov) / 2))
                if entry:
                    intrinsics = entry["intrinsics"]
            if intrinsics is not None:
                _, fy, _, cy = intrinsics
                top = np.arctan((cy + 0.5) / fy)
                bottom = np.arctan((height - cy - 0.5) / fy)
                vfov = float(np.rad2deg(top + bottom))
            location = pos if wrist else origin + pos
            if active and not update:
                self._create_camera(camera_path, location, quat, aperture, vertical_aperture, focal)
            elif active and (args.domain_randomization or (wrist and entry is None)):
                prim = self.stage.GetPrimAtPath(camera_path)
                prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*location))
                prim.GetAttribute("xformOp:orient").Set(Gf.Quatf(*quat))
            settings = {
                "pos": list(pos),
                "quat_wxyz": quat,
                "vfov_deg": vfov,
                "width": width,
                "height": height,
                "parent": "gripper" if wrist else "table",
            }
            if entry is not None:
                settings["classic_camera"] = CLASSIC_NAMES[name]
            if intrinsics is not None:
                settings["intrinsics"] = intrinsics
                settings["distortion"] = entry["distortion"] if entry else [0.0] * 5
            if sensor:
                settings["sensor"] = sensor
            if not active:
                settings["rendered"] = False
            info.setdefault("cameras", {})[name] = settings
        if args.camera_calibration:
            del info["wrist_xyz"], info["wrist_rpy_deg"]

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
