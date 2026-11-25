"""測試用：模擬 driving_supercombo.onnx（b1a6620）輸入輸出的假後端。

- 遞迴狀態與真模型相同的 FIFO 語意（由 ONNX 圖讀出來的）：
    next_state_img_q    = cat(state_img_q[:, 1:], new_img[:, None])     模型用 [:, 0::4] → t-4 與 t
    next_state_desire_q = cat(state_desire_q[1:], desire.reshape(1,1,8))  132 步，每 4 步取 max
    next_state_feat_q   = cat(state_feat_q[1:], 新特徵)                    128 步，每 4 步取一個
- 輸出向量 outputs (1, 2580) 由測試自己填：mu(name) / log_std(name) 回傳 MDN 欄位的視圖，
  raw(name) 回傳非 MDN 欄位（action、各種 prob / logits）。值都是 openpilot 慣例（y 右、z 下）。
"""

from __future__ import annotations

import base64
import pickle

import numpy as np

# b1a6620 driving_supercombo.onnx metadata 的 output_slices（真模型讀出來的）
SUPERCOMBO_SLICES: dict[str, slice] = {
    "lane_lines": slice(0, 528), "lane_lines_prob": slice(528, 536), "road_edges": slice(536, 800),
    "meta": slice(800, 855), "desire_pred": slice(855, 887), "pose": slice(887, 899),
    "wide_from_device_euler": slice(899, 905), "road_transform": slice(905, 917), "plan": slice(917, 1907),
    "lead": slice(1907, 2051), "lead_prob": slice(2051, 2054), "desire_state": slice(2054, 2062),
    "action": slice(2062, 2066), "hidden_state": slice(2066, 2578), "pad": slice(2578, 2580),
}
MDN_SHAPES = {
    "plan": (33, 15), "lane_lines": (4, 33, 2), "road_edges": (2, 33, 2), "pose": (6,),
    "wide_from_device_euler": (3,), "road_transform": (6,), "lead": (3, 6, 4),
}
INPUT_SPECS = {
    "new_img": ((2, 6, 128, 256), np.dtype(np.uint8)),
    "desire": ((8,), np.dtype(np.float32)),
    "traffic_convention": ((1, 2), np.dtype(np.float32)),
    "action_t": ((1, 2), np.dtype(np.float32)),
    "state_img_q": ((2, 5, 6, 128, 256), np.dtype(np.uint8)),
    "state_desire_q": ((132, 1, 8), np.dtype(np.float32)),
    "state_feat_q": ((128, 1, 512), np.dtype(np.float32)),
}


class FakeSupercomboRunner:
    name = "fake"

    def __init__(self) -> None:
        self.input_specs = dict(INPUT_SPECS)
        self.output_names = ("outputs", "next_state_img_q", "next_state_desire_q", "next_state_feat_q")
        self.metadata = {"output_slices": base64.b64encode(pickle.dumps(SUPERCOMBO_SLICES)).decode(),
                         "model_checkpoint": "fake"}
        self.out = np.zeros(2580, dtype=np.float32)
        self.calls: list[dict[str, np.ndarray]] = []
        self.results: list[dict[str, np.ndarray]] = []

    # ---- 填輸出 ----
    def mu(self, name: str) -> np.ndarray:
        s = SUPERCOMBO_SLICES[name]
        n = (s.stop - s.start) // 2
        return self.out[s.start : s.start + n].reshape(MDN_SHAPES[name])

    def log_std(self, name: str) -> np.ndarray:
        s = SUPERCOMBO_SLICES[name]
        n = (s.stop - s.start) // 2
        return self.out[s.start + n : s.stop].reshape(MDN_SHAPES[name])

    def raw(self, name: str) -> np.ndarray:
        return self.out[SUPERCOMBO_SLICES[name]]

    # ---- 推論 ----
    def run(self, feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        for k, (shape, dtype) in self.input_specs.items():
            a = feeds[k]
            if a.shape != shape or a.dtype != dtype:
                raise ValueError(f"{k}: 期望 {shape} {dtype}，收到 {a.shape} {a.dtype}")
        self.calls.append({k: v.copy() for k, v in feeds.items()})
        feat = np.full((1, 1, 512), float(len(self.calls)), dtype=np.float32)  # 第 k 次呼叫的特徵 = k
        res = {
            "outputs": self.out[None].copy(),
            "next_state_img_q": np.concatenate([feeds["state_img_q"][:, 1:], feeds["new_img"][:, None]], axis=1),
            "next_state_desire_q": np.concatenate([feeds["state_desire_q"][1:], feeds["desire"].reshape(1, 1, 8)], 0),
            "next_state_feat_q": np.concatenate([feeds["state_feat_q"][1:], feat], axis=0),
        }
        self.results.append(res)
        return res
