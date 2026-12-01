"""Closed-loop simulator: a fake PS5 + GTA + bridge, same protocol as rpbridge.

Command line: uv run python -m opgta6.sim --help

Programmatic API (deterministic, independent of wall-clock time, can fast-forward offline):
    from opgta6.sim import Course, SimWorld, Renderer, VehicleParams
    world = SimWorld()                         # default course, start in the right lane, 6 NPCs
    renderer = Renderer(world.course, 1280, 720, "chase")
    world.step_pad(1 / 120, pad)               # pad: the Pad the game "actually receives" (handle delays yourself)
    img = renderer.render(world.render_view()) # BGR
    gt = world.ground_truth()                  # same dict as the UDP ground truth
Real-time version (shared memory + UDP): opgta6.sim.runner.RealtimeSim(SimConfig(...)).run()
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
