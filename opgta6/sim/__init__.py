"""閉迴路模擬器：假的 PS5＋GTA＋bridge，協定與 rpbridge 相同。

命令列：uv run python -m opgta6.sim --help

程式介面（決定性、與實際時間無關，可離線快轉）：
    from opgta6.sim import Course, SimWorld, Renderer, VehicleParams
    world = SimWorld()                         # 預設賽道、右車道起步、6 台 NPC
    renderer = Renderer(world.course, 1280, 720, "chase")
    world.step_pad(1 / 120, pad)               # pad：遊戲「實際收到」的 Pad（延遲自行處理）
    img = renderer.render(world.render_view()) # BGR
    gt = world.ground_truth()                  # 與 UDP 真值相同的 dict
即時版（共享記憶體＋UDP）：opgta6.sim.runner.RealtimeSim(SimConfig(...)).run()
"""

from .camera import Camera, CameraSpec
from .config import GT_PORT, SimConfig
from .course import DEFAULT_START_S, Course, RoadLayout
from .minimap import MinimapGeometry, MinimapSpec, minimap_geometry
from .render import CarView, Renderer, RenderParams, RenderView
from .vehicle import Vehicle, VehicleParams, speed_reduction, steady_state_curvature
from .world import RunStats, SimWorld, WorldConfig

__all__ = [
    "Camera",
    "CameraSpec",
    "CarView",
    "Course",
    "DEFAULT_START_S",
    "GT_PORT",
    "MinimapGeometry",
    "MinimapSpec",
    "Renderer",
    "RenderParams",
    "RenderView",
    "RoadLayout",
    "RunStats",
    "SimConfig",
    "SimWorld",
    "Vehicle",
    "VehicleParams",
    "WorldConfig",
    "minimap_geometry",
    "speed_reduction",
    "steady_state_curvature",
]
