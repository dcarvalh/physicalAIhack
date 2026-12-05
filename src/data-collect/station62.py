"""Run the station with the Isaac Sim 6.2 pip packages and PhysX."""

import cv2
import numpy as np
import omni.physics.tensors as tensors
import omni.replicator.core as rep
import omni.timeline
import omni.usd
import torch
from isaacsim.core.experimental.utils.semantics import add_labels
from isaacsim.core.simulation_manager import SimulationManager
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade

from actuator_profile import joint_overrides
from asset_paths import HDRI_DIR, SCENE_ASSETS, STATION_ARM_USD
from camera_calibration import inspection_point
from layout import layout
from lighting import Lighting
from planner import HOME
from record import MASK_IDS
from so101_joints import JOINT_NAMES, normalized
from station_geometry import StationGeometry, object_prim


def box(stage, path, center, size, color):
    shape = UsdGeom.Cube.Define(stage, path)
    shape.CreateSizeAttr(1)
    shape.AddTranslateOp().Set(Gf.Vec3d(*center))
    shape.AddScaleOp().Set(Gf.Vec3d(*size))
    shape.CreateDisplayColorAttr([color])
    return shape.GetPrim()


def table(stage, path, origin, bounds):
    surface = box(
        stage,
        path + "/Table",
        origin + [0.15, 0, -0.02],
        (1.1, 1.1, 0.04),
        (0.66, 0.63, 0.57),
    )
    UsdPhysics.CollisionAPI.Apply(surface)
    contact = PhysxSchema.PhysxCollisionAPI.Apply(surface)
    contact.CreateContactOffsetAttr(0.001)
    contact.CreateRestOffsetAttr(0)
    (x0, y0), (x1, y1) = bounds
    width = 0.016
    tape = UsdGeom.Xform.Define(stage, path + "/Tape")
    add_labels(tape.GetPrim(), labels=["table"])
    for i, (x, y, w, h) in enumerate(
        (
            ((x0 + x1) / 2, y0 - width / 2, x1 - x0 + 2 * width, width),
            ((x0 + x1) / 2, y1 + width / 2, x1 - x0 + 2 * width, width),
            (x0 - width / 2, (y0 + y1) / 2, width, y1 - y0),
            (x1 + width / 2, (y0 + y1) / 2, width, y1 - y0),
        )
    ):
        box(
            stage,
            path + f"/Tape/edge{i}",
            origin + [x, y, 0.0002],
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
        px.CreateTimeStepsPerSecondAttr(args.physics_hz)
        px.CreateSolverTypeAttr("TGS")
        SimulationManager.setup_simulation(dt=1 / args.physics_hz, device=args.device)
        SimulationManager.enable_fabric(True)
        self.origins = np.zeros((self.n, 3))
        self.origins[:, 1] = 3 * np.arange(self.n)
        lighting = Lighting(args.lighting, HDRI_DIR, args.seed)
        sky = lighting.spawn_global(stage)
        material = UsdShade.Material.Define(stage, "/World/PlasticContact")
        friction = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        friction.CreateStaticFrictionAttr(1.2)
        friction.CreateDynamicFrictionAttr(1.0)
        friction.CreateRestitutionAttr(0.0)
        self.layouts, self.cameras = [], []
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
            table(stage, path, origin, info["tape_bounds"])
            objects = {
                "bricks": info["bricks"] + info["plate_bricks"],
                "plates": info["plates"],
            }
            for kind, items in objects.items():
                for j, item in enumerate(items):
                    object_prim(
                        stage,
                        f"{path}/{kind}{j}",
                        item,
                        origin,
                        kind == "bricks",
                        material,
                    )
                    add_labels(
                        stage.GetPrimAtPath(f"{path}/{kind}{j}"), labels=[f"{kind}{j}"]
                    )
            for key in ("Robot", "Table"):
                add_labels(stage.GetPrimAtPath(path + "/" + key), labels=[key.lower()])
            info["lighting"] = {
                "global": sky,
                "station": lighting.spawn_station(stage, path, origin, args.seed + i),
            }
            self.cameras.append({})
            self._spawn_cameras(args, info, path, origin)
            view = info["cameras"][args.inspection_camera]
            info["inspection_xyz"] = (
                args.inspection
                or inspection_point(
                    info["seed"], view["pos"], view["quat_wxyz"]
                ).tolist()
            )

        omni.timeline.get_timeline_interface().play()
        SimulationManager.initialize_physics()
        if not np.isclose(SimulationManager.get_physics_dt(), 1 / args.physics_hz):
            raise RuntimeError("The physics step does not match the capture settings.")
        self.sim_view = tensors.create_simulation_view(
            "torch", stage_id=omni.usd.get_context().get_stage_id()
        )
        self.sim_view.set_subspace_roots("/")
        self.arm = self.sim_view.create_articulation_view("/World/env_*/Robot")
        self.target_bricks = self.sim_view.create_rigid_body_view(
            "/World/env_*/bricks0"
        )
        self.distractors = [
            [
                self.sim_view.create_rigid_body_view(f"/World/env_{i:06d}/bricks{j}")
                for j in range(1, len(info["bricks"]) + len(info["plate_bricks"]))
            ]
            for i, info in enumerate(self.layouts)
        ]
        if (
            self.arm.count != self.n
            or self.target_bricks.count != self.n
            or any(body.count != 1 for group in self.distractors for body in group)
        ):
            raise RuntimeError("PhysX did not load each arm and brick.")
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
        q = self.arm.get_dof_positions().clone()
        q[:, self.ids] = torch.as_tensor(HOME, device=self.device, dtype=q.dtype)
        self.arm.set_dof_positions(q, self.rows)
        self.arm.set_dof_velocities(torch.zeros_like(q), self.rows)
        self.arm.set_dof_position_targets(q, self.rows)
        SimulationManager.step(steps=2 * self.physics_hz, update_fabric=True)
        self._record_settled_poses(args)
        self.frame_index = self.elapsed_ticks = 0
        for _ in range(30):
            self.render()
            if all(
                a["rgb"].get_data().size
                for cameras in self.cameras
                for _, a in cameras.values()
            ):
                break
        else:
            raise RuntimeError("The station cameras did not return pixels.")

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
        self.actuator_profile = {**profile, "actuators": overrides}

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
        product = rep.create.render_product(path, (width, height))
        streams = ["rgb", "semantic_segmentation"]
        if name != "wrist":
            streams.append("distance_to_image_plane")
        annotators = {}
        for stream in streams:
            ann = rep.AnnotatorRegistry.get_annotator(stream)
            ann.attach(product)
            annotators[stream] = ann
        self.cameras[-1][name] = product, annotators

    def render(self):
        rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=False)

    def joints(self):
        return self.arm.get_dof_positions()[:, self.ids].cpu().numpy().copy()

    def truth(self, i):
        origin = self.origins[i]
        plate = self.layouts[i]["plates"][0]
        others = np.asarray(
            [
                pose_wxyz(body.get_transforms()[0], origin)
                for body in self.distractors[i]
            ],
            dtype=np.float32,
        ).reshape(-1, 7)
        return {
            "brick_xyz_wxyz": pose_wxyz(self.target_bricks.get_transforms()[i], origin),
            "other_bricks_xyz_wxyz": others,
            **({"other_brick_xyz_wxyz": others[0]} if len(others) else {}),
            "gripper_xyz_wxyz": pose_wxyz(
                self.arm.get_link_transforms()[i, self.hand], origin
            ),
            "plate_xyz_yaw": np.array(
                [*plate["xy"], 0.0, plate["yaw"]], dtype=np.float32
            ),
        }

    def _brick_velocities(self, i):
        return [self.target_bricks.get_velocities()[i],
                *(body.get_velocities()[0] for body in self.distractors[i])]

    def release_scene(self):
        for cameras in self.cameras:
            for product, annotators in cameras.values():
                for annotator in annotators.values():
                    annotator.detach(product)
                product.destroy()
        self.cameras.clear()
        omni.timeline.get_timeline_interface().stop()

    def brick_speed(self, i):
        return self.target_bricks.get_velocities()[i, :3].norm().item()

    def step(self, targets):
        q = self.arm.get_dof_positions().clone()
        q[:, self.ids] = torch.as_tensor(targets, device=self.device, dtype=q.dtype)
        self.arm.set_dof_position_targets(q, self.rows)
        SimulationManager.step(steps=self.next_physics_steps(), update_fabric=True)
        self.render()

    def read(self, i=0):
        images = {}
        for name, (_, ann) in self.cameras[i].items():
            seg = ann["semantic_segmentation"].get_data()
            ids = seg["data"].reshape(self.camera_render_sizes[name][::-1])
            mask = np.zeros(ids.shape, np.uint8)
            for raw_id, labels in seg["info"]["idToLabels"].items():
                label = labels.get("class", "")
                if label in MASK_IDS:
                    mask[ids == int(raw_id)] = MASK_IDS[label]
            streams = {"rgb": ann["rgb"].get_data()[:, :, :3], "mask": mask}
            if name != "wrist":
                depth = ann["distance_to_image_plane"].get_data().copy()
                depth[~np.isfinite(depth) | (depth > 2.0)] = 0.0
                streams["depth"] = depth
            for key, pixels in streams.items():
                if name in self.camera_maps:
                    method = cv2.INTER_LINEAR if key == "rgb" else cv2.INTER_NEAREST
                    pixels = cv2.remap(pixels, self.camera_maps[name], None, method)
                images[name + "_" + key] = np.ascontiguousarray(pixels)
        return normalized(self.joints()[i]), images, self.truth(i)
