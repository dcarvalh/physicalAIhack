"""Build the robot and worktable from the station file."""

import xml.etree.ElementTree as ET
from collections.abc import Iterable
from functools import cache
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .config import Camera, Config

ASSETS = Path(__file__).resolve().parent / "assets"
ROBOT = ASSETS / "so101"
HOME = np.array([0.0, -0.15, 0.15, 0.50, 0.0, 0.50])
JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
JAW_BODIES = ("gripper", "moving_jaw_so101_v1")


def numbers(values: Iterable[float]) -> str:
    return " ".join(str(float(v)) for v in values)


def quat(rpy: list[float]) -> str:
    q = Rotation.from_euler("xyz", rpy, degrees=True).as_quat()
    return numbers(q[[3, 0, 1, 2]])


@cache
def duplo_stl() -> bytes:
    """Convert the supplied ASCII STL to the binary STL format that MuJoCo reads."""
    path = ASSETS / "duplo-brick-2-2-2.stl"
    lines = path.read_text().splitlines()
    vertices = np.array(
        [line.split()[1:] for line in lines if line.lstrip().startswith("vertex ")],
        dtype=np.float32,
    )
    vertices -= (vertices.max(axis=0) + vertices.min(axis=0)) / 2
    triangles = vertices.reshape(-1, 3, 3) * 0.001
    faces = np.zeros(
        len(triangles),
        dtype=[
            ("normal", "<f4", 3),
            ("vertices", "<f4", (3, 3)),
            ("attributes", "<u2"),
        ],
    )
    faces["normal"] = [
        line.split()[2:] for line in lines if line.lstrip().startswith("facet normal ")
    ]
    faces["vertices"] = triangles
    return bytes(80) + len(faces).to_bytes(4, "little") + faces.tobytes()


def tripod(world: ET.Element, name: str, cam: Camera) -> None:
    axes = cam.optical_axes()
    back = np.array(cam.xyz) - axes[:, 2] * 0.015
    color = ".15 .16 .17 1"
    ET.SubElement(
        world,
        "geom",
        name=f"{name}_housing",
        type="box",
        pos=numbers(back),
        size=".047 .012 .012",
        xyaxes=numbers(axes[:, :2].T.flatten()),
        rgba=color,
    )
    if cam.stand_xy is None:
        return
    top = np.array([*cam.stand_xy, back[2]])
    hub = np.array([*cam.stand_xy, back[2] * 0.4])
    beams = [("mast", hub, top), ("boom", top, back)]
    for i in range(3):
        angle = 2 * np.pi * i / 3
        foot = [hub[0] + 0.085 * np.cos(angle), hub[1] + 0.085 * np.sin(angle), 0.004]
        beams.append((f"leg{i}", hub, foot))
    for label, start, end in beams:
        if np.linalg.norm(np.subtract(start, end)) > 0.001:
            ET.SubElement(
                world,
                "geom",
                name=f"{name}_{label}",
                type="capsule",
                size=".004",
                fromto=numbers([*start, *end]),
                rgba=color,
            )


def wrist_camera(asset: ET.Element, hand: ET.Element, cam: Camera) -> None:
    # The optical center is at the front of the lens. Local +Z runs back into the mount.
    axes = cam.optical_axes()
    module = ET.SubElement(
        hand, "body", name="wrist_camera_module", pos=numbers(cam.xyz),
        xyaxes=numbers(np.r_[axes[:, 0], -axes[:, 1]]),
    )
    # TheRobotStudio/SO-ARM100, Simulation/SO101/so101_new_calib_camera.urdf.
    # The bracket STL uses millimetres and the camera STL uses metres.
    ET.SubElement(asset, "mesh", file=str(ROBOT / "wrist_camera_mount_so101_v1.stl"),
                  scale=".001 .001 .001")
    ET.SubElement(asset, "mesh", file=str(ROBOT / "wrist_camera_so101_v1.stl"))
    mount_rotation = Rotation.from_euler("xyz", [-1.5708, -.0008, -1.5708])
    ET.SubElement(hand, "geom", {"class": "visual"}, name="wrist_camera_mount",
                  mesh="wrist_camera_mount_so101_v1", material="wrist_roll_follower_so101_v1_material",
                  pos="-.015 .024 -.0315", quat=numbers(mount_rotation.as_quat()[[3, 0, 1, 2]]))
    # The mesh looks along +Z, with its lens front 26.3 mm from the PCB origin.
    ET.SubElement(module, "geom", {"class": "visual"}, name="wrist_camera_housing",
                  mesh="wrist_camera_so101_v1", pos="0 0 .0263", quat="0 1 0 0",
                  rgba=".13 .14 .15 1")
    ET.SubElement(module, "camera", name="wrist", fovy=str(cam.fovy))


def depth_camera_name(name: str) -> str:
    return f"__realsense_depth_{name}"


def build(cfg: Config, board_png: bytes | None = None, *, simulate_depth: bool = False) -> mujoco.MjModel:
    root = ET.parse(ROBOT / "so101_new_calib.xml").getroot()
    root.find("compiler").set("meshdir", str(ROBOT / "assets"))
    ET.SubElement(
        root, "option", timestep=".002", integrator="implicitfast", cone="elliptic"
    )
    world = root.find("worldbody")
    base = world.find("body[@name='base']")
    base.attrib.update(pos=numbers(cfg.robot_xyz), quat=quat(cfg.robot_rpy))
    ET.SubElement(
        world, "light", pos=".35 0 1", directional="true", ambient=".45 .45 .45", specular="0 0 0"
    )
    ET.SubElement(
        world,
        "geom",
        name="table",
        type="plane",
        size=".8 .8 .01",
        rgba=".45 .45 .45 1",
    )
    hand = world.find(".//body[@name='gripper']")
    tip = hand.find("site[@name='gripperframe']")
    ET.SubElement(
        hand, "site", name="tool", pos=tip.get("pos"), quat="0 0 1 0", group="3"
    )
    # Use the split jaw hulls from the practice model. Each hull has one contact surface.
    for body, mesh in zip(
        JAW_BODIES, ("wrist_roll_follower_so101_v1", "moving_jaw_so101_v1")
    ):
        link = world.find(f".//body[@name='{body}']")
        geom = link.find(f"geom[@class='collision'][@mesh='{mesh}']")
        link.remove(geom)
        for i in range(4):
            part = f"{mesh}_collision_{i}"
            ET.SubElement(root.find("asset"), "mesh", file=f"{part}.stl")
            ET.SubElement(
                link,
                "geom",
                dict(
                    geom.attrib,
                    name=part,
                    mesh=part,
                    friction="1 .003 .0001",
                    solref=".006 1",
                    solimp=".96 .995 .001",
                ),
            )
    root.find("actuator/position[@name='gripper']").set("forcerange", "-.28 .28")
    assets: dict[str, bytes] = {}
    if board_png is not None:
        assets["board.png"] = board_png
        asset = root.find("asset")
        ET.SubElement(asset, "texture", name="board", type="2d", file="board.png")
        ET.SubElement(asset, "material", name="board", texture="board", emission=".4")
        ET.SubElement(world, "geom", name="board", type="box", material="board",
                      size=".125 .0875 .0005", pos=".22 0 .0005", euler="0 0 .12")
    if any(item.shape == "duplo_2x2x2" for item in cfg.items):
        filename = "duplo_2x2x2.stl"
        assets[filename] = duplo_stl()
        ET.SubElement(root.find("asset"), "mesh", name="duplo_2x2x2", file=filename)
    for item in cfg.items:
        body = ET.SubElement(
            world, "body", name=item.name, pos=numbers(item.xyz), quat=quat(item.rpy)
        )
        if item.kind == "brick":
            ET.SubElement(body, "freejoint")
        shape = (
            {"type": "mesh", "mesh": item.shape}
            if item.shape == "duplo_2x2x2"
            else {"type": "box", "size": numbers(np.array(item.size) / 2)}
        )
        ET.SubElement(
            body,
            "geom",
            name=item.name,
            **shape,
            rgba=numbers([*item.rgb, 1]),
            mass=".018",
            friction="1 .003 .0001",
            solref=".006 1",
            solimp=".96 .995 .001",
        )
    for name, cam in cfg.cameras.items():
        if name == "wrist":
            wrist_camera(root.find("asset"), hand, cam)
            continue
        axes = cam.optical_axes()
        tripod(world, name, cam)
        ET.SubElement(
            world,
            "camera",
            name=name,
            pos=numbers(cam.xyz),
            xyaxes=numbers(np.r_[axes[:, 0], -axes[:, 1]]),
            fovy=str(cam.fovy),
        )
        if simulate_depth and (streams := cfg.calibration.get(name, {}).get("realsense")):
            color_from_depth = np.asarray(streams["color_from_depth"])
            depth_axes = axes @ color_from_depth[:3, :3]
            depth_xyz = cam.xyz + axes @ color_from_depth[:3, 3]
            ET.SubElement(world, "camera", name=depth_camera_name(name), pos=numbers(depth_xyz),
                          xyaxes=numbers(np.r_[depth_axes[:, 0], -depth_axes[:, 1]]))
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets)
