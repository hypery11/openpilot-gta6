"""Virtual camera moved sideways (VCamSpec.y_m, left positive): the road in the output is the road seen from that spot."""
import numpy as np

from opbridge.frames import ChaseCam, VCamSpec, VirtualCamera


def _spot(vc, us, vs):
    nv12 = np.zeros((1620, 1920), np.uint8)
    nv12[1080:] = 128
    nv12[int(vs) - 3: int(vs) + 4, int(us) - 3: int(us) + 4] = 255
    buf = np.frombuffer(vc.pack(nv12), np.uint8)
    y = buf[: vc.stride * vc.y_height].reshape(vc.y_height, vc.stride)[:1208, :1928]
    ys, xs = np.nonzero(y > 128)
    assert len(xs) > 0
    return xs.mean(), ys.mean()


def test_sideways_camera_sees_the_road_shifted():
    """A mark on the car's centre line 25 m ahead appears 0.15 m to the RIGHT of a camera moved 0.15 m left."""
    base = VirtualCamera(ChaseCam(), VCamSpec(x_m=1.0, height_m=2.2, pitch_deg=0.0), temporal=False)
    moved = VirtualCamera(ChaseCam(), VCamSpec(x_m=1.0, height_m=2.2, pitch_deg=0.0, y_m=0.15), temporal=False)
    us, vs = base.ground_to_src(25.0, 0.0)  # car's centre line in the chase picture
    x0, y0 = _spot(base, us, vs)
    x1, y1 = _spot(moved, us, vs)
    # the same ground point seen from 0.15 m further left: y = -0.15 (right) in the moved camera's coordinates
    ud, vd = moved.ground_to_dst(25.0, -0.15)
    assert abs(x1 - ud) < 3 and abs(y1 - vd) < 3
    assert x1 > x0 + 3  # to the right of where the centred camera shows it
    assert abs(y1 - y0) < 1.5


def test_sideways_zero_is_unchanged():
    a = VirtualCamera(ChaseCam(), VCamSpec(x_m=1.0, height_m=2.2, pitch_deg=0.0), temporal=False)
    b = VirtualCamera(ChaseCam(), VCamSpec(x_m=1.0, height_m=2.2, pitch_deg=0.0, y_m=0.0), temporal=False)
    assert all(np.array_equal(p, q) for p, q in zip(a.map_y, b.map_y))
