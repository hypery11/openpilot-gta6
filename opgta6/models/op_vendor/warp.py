# ---------------------------------------------------------------------------
# Source: tinygrad/tinygrad @ ec91b74b5b6b0fc924b72d3f27689679ca2438b9
#       examples/openpilot/compile_warp.py (openpilot's SConscript uses it to compile driving_warp_*.pkl)
# Copyright (c) 2024, the tiny corp  MIT License (full text in LICENSE.tinygrad in this directory)
# Changes: tinygrad Tensor ops replaced line by line with numpy (float32); algorithm, sampling and channel order unchanged;
#       argparse / JIT / pickle parts removed. This is the "reference implementation"; the fast version in opgta6/models/op_geometry.py
#       (precomputed indices) is compared against it bit for bit in tests/test_openpilot_preprocess.py.
# ---------------------------------------------------------------------------
"""Compile perspective warps for NV12 frames (numpy version)."""
from typing import NamedTuple
import numpy as np


class NV12Frame(NamedTuple):
  width: int
  height: int
  stride: int
  y_height: int
  uv_height: int
  size: int


def warp_perspective_tinygrad(src_flat, M_inv, dst_shape, src_shape, stride_pad, border_fill_val=None):
  w_dst, h_dst = dst_shape
  h_src, w_src = src_shape

  # tinygrad's arange is int32 and multiplying by float32 M_inv promotes to float32; numpy 2 would promote to float64,
  # so use float32 coordinates directly here to keep the whole computation in float32 (same precision as the tinygrad kernel).
  x = np.broadcast_to(np.arange(w_dst, dtype=np.float32).reshape(1, w_dst), (h_dst, w_dst)).reshape(-1)
  y = np.broadcast_to(np.arange(h_dst, dtype=np.float32).reshape(h_dst, 1), (h_dst, w_dst)).reshape(-1)

  # inline 3x3 matmul as elementwise to avoid reduce op (enables fusion with gather)
  M_inv = np.asarray(M_inv, dtype=np.float32)
  src_x = M_inv[0, 0] * x + M_inv[0, 1] * y + M_inv[0, 2]
  src_y = M_inv[1, 0] * x + M_inv[1, 1] * y + M_inv[1, 2]
  src_w = M_inv[2, 0] * x + M_inv[2, 1] * y + M_inv[2, 2]

  src_x = src_x / src_w
  src_y = src_y / src_w

  x_round = np.round(src_x)  # tinygrad Tensor.round: round half to even, same as np.round
  y_round = np.round(src_y)
  x_nn_clipped = x_round.clip(0, w_src - 1).astype(np.int64)
  y_nn_clipped = y_round.clip(0, h_src - 1).astype(np.int64)
  idx = y_nn_clipped * (w_src + stride_pad) + x_nn_clipped
  sampled = src_flat[idx]

  if border_fill_val is None:
    return sampled

  in_bounds = ((x_round >= 0) & (x_round <= w_src - 1) &
               (y_round >= 0) & (y_round <= h_src - 1)).astype(sampled.dtype)
  return sampled * in_bounds + np.asarray(border_fill_val, dtype=sampled.dtype) * (1 - in_bounds)


def frames_to_tensor(frames):
  H = (frames.shape[0] * 2) // 3
  W = frames.shape[1]
  in_img1 = np.concatenate([frames[0:H:2, 0::2],
                            frames[1:H:2, 0::2],
                            frames[0:H:2, 1::2],
                            frames[1:H:2, 1::2],
                            frames[H:H+H//4].reshape((H//2, W//2)),
                            frames[H+H//4:H+H//2].reshape((H//2, W//2))], axis=0).reshape((6, H//2, W//2))
  return in_img1


def make_frame_prepare(nv12: NV12Frame, model_w, model_h):
  cam_w, cam_h, stride, y_height, uv_height, _ = nv12
  uv_offset = stride * y_height
  stride_pad = stride - cam_w

  def frame_prepare_tinygrad(input_frame, M_inv):
    M_inv = np.asarray(M_inv, dtype=np.float32)
    # UV_SCALE @ M_inv @ UV_SCALE_INV simplifies to elementwise scaling
    M_inv_uv = M_inv * np.array([[1.0, 1.0, 0.5], [1.0, 1.0, 0.5], [2.0, 2.0, 1.0]], dtype=np.float32)
    # deinterleave NV12 UV plane (UVUV... -> separate U, V)
    uv = input_frame[uv_offset:uv_offset + uv_height * stride].reshape(uv_height, stride)
    y = warp_perspective_tinygrad(input_frame[:cam_h*stride],
                                  M_inv, (model_w, model_h),
                                  (cam_h, cam_w), stride_pad)
    u = warp_perspective_tinygrad(np.ascontiguousarray(uv[:cam_h//2, :cam_w:2]).reshape(-1),
                                  M_inv_uv, (model_w//2, model_h//2),
                                  (cam_h//2, cam_w//2), 0)
    v = warp_perspective_tinygrad(np.ascontiguousarray(uv[:cam_h//2, 1:cam_w:2]).reshape(-1),
                                  M_inv_uv, (model_w//2, model_h//2),
                                  (cam_h//2, cam_w//2), 0)
    yuv = np.concatenate([y, u, v]).reshape((model_h * 3 // 2, model_w))
    tensor = frames_to_tensor(yuv)
    return tensor
  return frame_prepare_tinygrad


def run_frames(prepare, input_frames, M_invs):
  """Behavior with --frames 2: Tensor.stack(*(warp(input_frame[i], M_inv[i]) for i in range(frames)))."""
  return np.stack([prepare(input_frames[i], M_invs[i]) for i in range(len(M_invs))])
