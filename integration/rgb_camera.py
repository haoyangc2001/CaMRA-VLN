"""Sample Isaac RGB at explicit physics ticks for the NaVILA input window."""

from collections import deque
from dataclasses import asdict, dataclass
import time

import numpy as np

from nav067_runtime import persist


WIDTH = HEIGHT = 512
WINDOW_SIZE = 8
SAMPLE_TICKS = 100
MOUNT_XYZ_M = (0.30, 0.0, 0.18)
LANDMARKS = (
    ("red", (-4.8, 0.45, 0.55), (1.0, 0.02, 0.02)),
    ("green", (-4.8, -0.45, 0.55), (0.02, 1.0, 0.02)),
)


@dataclass(frozen=True)
class RGBFrame:
    frame_id: int
    sim_tick: int
    captured_monotonic_s: float
    rgb: np.ndarray


class RGBHistory:
    def __init__(self):
        self.frames = deque(maxlen=WINDOW_SIZE)

    def append(self, frame: RGBFrame):
        if self.frames:
            previous = self.frames[-1]
            if (frame.frame_id <= previous.frame_id or frame.sim_tick <= previous.sim_tick
                    or frame.captured_monotonic_s <= previous.captured_monotonic_s):
                raise ValueError("RGB frame identity and clocks must increase")
        self.frames.append(frame)

    def model_frames(self) -> tuple[np.ndarray, ...]:
        """Return seven historical inputs and the current RGB, oldest first."""
        if not self.frames:
            raise ValueError("no RGB frame has been captured")
        padding = tuple(np.zeros_like(self.frames[-1].rgb) for _ in range(WINDOW_SIZE - len(self.frames)))
        return padding + tuple(frame.rgb for frame in self.frames)


def attach_camera(cfg, *, landmarks: bool, red_marker_world_xyz=None, depth=False):
    from isaaclab import sim as sim_utils
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.sensors import CameraCfg

    # A 24 mm aperture with a 12 mm focal length gives a 90 degree HFOV.
    cfg.scene.navigation_rgb = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base/NavigationRGB",
        offset=CameraCfg.OffsetCfg(pos=MOUNT_XYZ_M, convention="world"),
        update_period=0.0, width=WIDTH, height=HEIGHT,
        data_types=["rgb", "distance_to_image_plane"] if depth else ["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=12.0, horizontal_aperture=24.0, clipping_range=(0.05, 50.0),
        ),
    )
    if landmarks:
        for name, position, color in LANDMARKS:
            if name == "red" and red_marker_world_xyz is not None:
                position = red_marker_world_xyz
            setattr(cfg.scene, f"camera_marker_{name}", AssetBaseCfg(
                prim_path=f"{{ENV_REGEX_NS}}/CameraMarker_{name}",
                init_state=AssetBaseCfg.InitialStateCfg(pos=position),
                spawn=sim_utils.CuboidCfg(
                    size=(0.25, 0.25, 0.45),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
                ),
            ))


class IsaacRGB:
    def __init__(self, low, trial):
        self.low = low
        self.trial = trial
        self.camera = low.u.scene["navigation_rgb"]
        self.history = RGBHistory()
        self.records = []
        (trial / "rgb").mkdir()
        persist(trial / "camera.json", {
            "mount_xyz_m": MOUNT_XYZ_M, "mount_quat_wxyz": [1, 0, 0, 0],
            "mount_frame": "Robot/base (+X forward, +Y left, +Z up)",
            "width": WIDTH, "height": HEIGHT, "horizontal_fov_deg": 90,
            "clipping_m": [0.05, 50.0], "sample_ticks": SAMPLE_TICKS, "window_size": WINDOW_SIZE,
            "prim_path": self.camera.cfg.prim_path, "physics_dt_s": low.sim.get_physics_dt(),
            "attachment": "IsaacLab CameraCfg world convention",
        })

    def capture(self, monitor):
        from isaaclab.utils.math import quat_apply
        from PIL import Image

        tick = monitor.tick
        if tick % SAMPLE_TICKS:
            return
        begin = time.monotonic()
        sim_time = self.low.sim.current_time
        adapter_tick = self.low.tick
        robot = self.low.robot.data
        orientation = robot.root_link_quat_w
        offset = orientation.new_tensor(MOUNT_XYZ_M).expand(orientation.shape[0], -1)
        # The USD pose query can be stale when physics transforms live in Fabric.
        position = robot.root_link_pos_w + quat_apply(orientation, offset)
        self.low.sim.render()
        self.camera.update(0.0, force_recompute=True)
        data = self.camera.data
        rgb = data.output["rgb"][0].detach().cpu().numpy().copy()
        captured = time.monotonic()
        if rgb.shape != (HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8:
            raise ValueError("expected 512x512 uint8 RGB from Isaac")
        if self.low.tick != adapter_tick or self.low.sim.current_time != sim_time:
            raise RuntimeError("render advanced the physics clock")
        frame_id = len(self.records)
        frame = RGBFrame(frame_id, tick, captured, rgb)
        self.history.append(frame)
        path = f"rgb/{frame_id:04d}.png"
        Image.fromarray(rgb).save(self.trial / path)
        self.records.append({
            "frame_id": frame_id, "sim_tick": tick, "sim_time_s": tick * self.low.sim.get_physics_dt(),
            "captured_monotonic_s": captured, "capture_s": captured - begin,
            "save_s": time.monotonic() - captured,
            "path": path, "adapter_tick": adapter_tick,
            "base_pose": asdict(monitor.states[0]),
            "camera_pos_w": position[0].tolist(),
            "camera_quat_w_world": orientation[0].tolist(),
            "intrinsics": data.intrinsic_matrices[0].tolist(),
            "history_frame_ids": [None] * (WINDOW_SIZE - len(self.history.frames))
            + [item.frame_id for item in self.history.frames],
        })
        if "distance_to_image_plane" in data.output:
            depth = data.output["distance_to_image_plane"][0, :, :, 0].detach().cpu().numpy()
            path = f"rgb/{frame_id:04d}-depth.npy"
            np.save(self.trial / path, depth, allow_pickle=False)
            self.records[-1]["depth_path"] = path
            return depth
        return None
