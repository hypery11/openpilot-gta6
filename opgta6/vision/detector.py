"""物件偵測（YOLO Core ML）與前車追蹤（IoU 追蹤、框高成長率 TTC、緊急煞車判斷）。

執行期只用 coremltools（不需要 torch/ultralytics/Pillow）：模型由 tools/export_yolo_coreml.py 匯出，
輸入是 float16 (1, 3, H, W)、BGR、0..255。支援兩種輸出：
- end-to-end（YOLO26 one-to-one 頭，模型內 top-k，不需 NMS）：(1, K, 6) = [x1, y1, x2, y2, conf, cls]
- 原始（YOLO11 或 --raw）：(1, 4+nc, N) = [cx, cy, w, h, 分數…]，這裡用 cv2 做 NMS

追尾鏡頭下，自車本身會被偵測成一台大車；LeadTracker 會依相機模型投影出的自車框把它排除。
"""

from __future__ import annotations

import json
import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .camera_model import CameraModel, EgoCarBox, ego_car_polygons

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "yolo"

COCO_DRIVING: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    9: "traffic light",
    11: "stop sign",
}
VEHICLE_NAMES = frozenset({"car", "truck", "bus", "motorcycle", "bicycle"})
ROAD_USER_NAMES = VEHICLE_NAMES | {"person"}


# ====================================================================== 偵測
@dataclass
class Detection:
    cls_id: int
    name: str
    conf: float
    xyxy: np.ndarray  # (4,) float32，原始影格像素

    @property
    def w(self) -> float:
        return float(self.xyxy[2] - self.xyxy[0])

    @property
    def h(self) -> float:
        return float(self.xyxy[3] - self.xyxy[1])

    @property
    def cx(self) -> float:
        return float(self.xyxy[0] + self.xyxy[2]) * 0.5

    @property
    def bottom(self) -> float:
        return float(self.xyxy[3])


@dataclass
class DetectorConfig:
    model_path: str = ""  # 空字串 = 自動在 models/yolo 找
    compute_units: str = "CPU_AND_NE"  # CPU_ONLY / CPU_AND_GPU / CPU_AND_NE / ALL
    conf: float = 0.30
    class_conf: dict[str, float] = field(default_factory=lambda: {"traffic light": 0.25, "stop sign": 0.30})
    iou: float = 0.50  # 原始輸出時的 NMS 門檻；end-to-end 時用於跨車種去重
    classes: tuple[str, ...] = ("person", "bicycle", "car", "motorcycle", "bus", "truck", "traffic light", "stop sign")
    roi_norm: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)  # 只在這個區域偵測（正規化）
    min_box_px: float = 3.0
    pad_value: int = 114
    # 夜裡整張畫面很暗（平均亮度 < night_mean）：送進 YOLO 前先 gamma 提亮。2026-11-21 夜裡實測：
    # 倒車時正後方的拖車 0.42 → 0.82、原本完全沒抓到的車和人抓到了（後方 AEB、搶車、下車偵測都靠它）
    night_gamma: float = 0.6
    night_mean: float = 35.0


@dataclass
class DetectorResult:
    detections: list[Detection]
    t_capture_ns: int = 0
    frame_wh: tuple[int, int] = (0, 0)
    ms_pre: float = 0.0
    ms_infer: float = 0.0
    ms_post: float = 0.0

    @property
    def ms_total(self) -> float:
        return self.ms_pre + self.ms_infer + self.ms_post

    def by_name(self, *names: str) -> list[Detection]:
        s = set(names)
        return [d for d in self.detections if d.name in s]


def find_model(model_dir: Path = MODEL_DIR) -> Path | None:
    """預設模型搜尋順序：yolo26n_384x640 → yolo11n_384x640 → 資料夾內任一 .mlpackage。"""
    for stem in ("yolo26n_384x640", "yolo11n_384x640", "yolo26n_384x640_raw", "yolo11n_384x640_raw"):
        p = model_dir / f"{stem}.mlpackage"
        if p.exists():
            return p
    pkgs = sorted(model_dir.glob("*.mlpackage")) if model_dir.exists() else []
    return pkgs[0] if pkgs else None


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(N,4) × (M,4) xyxy → (N,M) IoU。"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-6)


_NIGHT_LUTS: dict[float, np.ndarray] = {}


def night_boost(img: np.ndarray, gamma: float, mean_thr: float) -> tuple[np.ndarray, bool]:
    """平均亮度 < mean_thr 的（夜間）畫面做 gamma 提亮（gamma < 1 = 變亮）；回傳（影像, 有沒有提亮）。"""
    if not gamma or gamma == 1.0 or float(img.mean()) >= mean_thr:
        return img, False
    lut = _NIGHT_LUTS.get(gamma)
    if lut is None:
        lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], np.float64).round().astype(np.uint8)
        _NIGHT_LUTS[gamma] = lut
    return cv2.LUT(img, lut), True


class ObjectDetector:
    """YOLO（Core ML，CPU_AND_NE）偵測駕駛相關的 COCO 類別。"""

    def __init__(self, cfg: DetectorConfig | str | Path | None = None, **overrides: Any) -> None:
        """cfg 可以是 DetectorConfig，或直接給模型路徑（字串／Path）；其餘設定用關鍵字覆寫。"""
        import coremltools as ct

        if isinstance(cfg, (str, Path)):
            cfg = DetectorConfig(model_path=str(cfg))
        self.cfg = cfg or DetectorConfig()
        self.night = False  # 最近一張有沒有做夜間提亮
        for k, v in overrides.items():
            setattr(self.cfg, k, v)
        path = Path(self.cfg.model_path) if self.cfg.model_path else find_model()
        if path is None or not path.exists():
            raise FileNotFoundError(
                "找不到 YOLO Core ML 模型；請先執行 uv run --with ultralytics python tools/export_yolo_coreml.py"
            )
        self.model_path = path
        cu = getattr(ct.ComputeUnit, self.cfg.compute_units)
        self.model = ct.models.MLModel(str(path), compute_units=cu)
        spec = self.model.get_spec()
        meta = dict(spec.description.metadata.userDefined)
        side = path.with_suffix(".json")
        if side.exists():
            meta.update({k: v if isinstance(v, str) else json.dumps(v) for k, v in json.loads(side.read_text()).items()})
        inp = spec.description.input[0]
        self.input_name = inp.name
        shp = list(inp.type.multiArrayType.shape)
        if len(shp) != 4:
            raise ValueError(f"模型輸入必須是 (1,3,H,W) 張量，實際 {shp}；請用 tools/export_yolo_coreml.py 重新匯出")
        self.in_h, self.in_w = int(shp[2]), int(shp[3])
        dt = inp.type.multiArrayType.dataType
        self.in_dtype = np.float16 if dt == inp.type.multiArrayType.FLOAT16 else np.float32
        self.output_name = spec.description.output[0].name
        fmt = meta.get("output_format", "")
        self.end2end = fmt.startswith("end2end") if fmt else self.output_name == "detections"
        names = meta.get("names")
        if names:
            raw = json.loads(names) if isinstance(names, str) else names
            self.names = {int(k): v for k, v in raw.items()}
        else:
            self.names = dict(COCO_DRIVING)
        self.meta = meta
        self._set_classes()
        self._geom: tuple | None = None
        self._x = np.zeros((1, 3, self.in_h, self.in_w), self.in_dtype)
        self._canvas = np.full((self.in_h, self.in_w, 3), self.cfg.pad_value, np.uint8)

    # ------------------------------------------------------------ 設定
    def _set_classes(self) -> None:
        name_to_id = {v: k for k, v in self.names.items()}
        self.class_ids = np.array(sorted(name_to_id[n] for n in self.cfg.classes if n in name_to_id), np.int64)
        thr = np.full(max(self.names) + 1, np.inf, np.float32)
        for cid in self.class_ids:
            thr[cid] = self.cfg.class_conf.get(self.names[int(cid)], self.cfg.conf)
        self._thr = thr
        self._min_thr = float(thr[self.class_ids].min()) if len(self.class_ids) else 1.0

    # ------------------------------------------------------------ 前處理
    def _geometry(self, w: int, h: int) -> tuple:
        rx0, ry0, rx1, ry1 = self.cfg.roi_norm
        x0, y0 = int(round(rx0 * w)), int(round(ry0 * h))
        x1, y1 = int(round(rx1 * w)), int(round(ry1 * h))
        cw, ch = max(1, x1 - x0), max(1, y1 - y0)
        r = min(self.in_w / cw, self.in_h / ch)
        nw, nh = int(round(cw * r)), int(round(ch * r))
        px, py = (self.in_w - nw) // 2, (self.in_h - nh) // 2
        return (w, h, x0, y0, x1, y1, r, nw, nh, px, py)

    def preprocess(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        if self._geom is None or self._geom[0] != w or self._geom[1] != h:
            self._geom = self._geometry(w, h)
            self._canvas[:] = self.cfg.pad_value
        _, _, x0, y0, x1, y1, r, nw, nh, px, py = self._geom
        crop = bgr[y0:y1, x0:x1]
        interp = cv2.INTER_AREA if r < 1.0 else cv2.INTER_LINEAR
        small, self.night = night_boost(cv2.resize(crop, (nw, nh), interpolation=interp), self.cfg.night_gamma,
                                        self.cfg.night_mean)
        self._canvas[py : py + nh, px : px + nw] = small
        np.copyto(self._x[0], self._canvas.transpose(2, 0, 1), casting="unsafe")
        return self._x

    # ------------------------------------------------------------ 推論
    def infer(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict({self.input_name: x})[self.output_name])

    def postprocess(self, out: np.ndarray) -> list[Detection]:
        _, _, x0, y0, x1, y1, r, nw, nh, px, py = self._geom
        if self.end2end:
            d = out.reshape(-1, out.shape[-1]).astype(np.float32)
            cls = d[:, 5].astype(np.int64)
            conf = d[:, 4]
            ok = (cls >= 0) & (cls < len(self._thr))
            d, cls, conf = d[ok], cls[ok], conf[ok]
            keep = conf >= self._thr[cls]
            boxes, conf, cls = d[keep, :4], conf[keep], cls[keep]
            if len(boxes) > 1:
                order = self._dedup_vehicles(boxes, conf, cls)
                boxes, conf, cls = boxes[order], conf[order], cls[order]
        else:
            p = out.reshape(out.shape[-2], out.shape[-1]).astype(np.float32).T  # (N, 4+nc)
            scores = p[:, 4:][:, self.class_ids]
            j = scores.argmax(1)
            conf = scores[np.arange(len(scores)), j]
            cls = self.class_ids[j]
            keep = conf >= self._thr[cls]
            p, conf, cls = p[keep], conf[keep], cls[keep]
            if len(p) == 0:
                return []
            xywh = np.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 2], p[:, 3]], axis=1)
            group = np.array([0 if self.names[int(c)] in VEHICLE_NAMES else int(c) + 1 for c in cls], np.int32)
            idx = cv2.dnn.NMSBoxesBatched(xywh.tolist(), conf.tolist(), group.tolist(), self._min_thr, self.cfg.iou)
            idx = np.asarray(idx, np.int64).reshape(-1)
            boxes = np.stack([xywh[idx, 0], xywh[idx, 1], xywh[idx, 0] + xywh[idx, 2], xywh[idx, 1] + xywh[idx, 3]], axis=1)
            conf, cls = conf[idx], cls[idx]
        if len(boxes) == 0:
            return []
        # 由 letterbox 座標換回原始影格
        b = boxes.copy()
        b[:, [0, 2]] = (b[:, [0, 2]] - px) / r + x0
        b[:, [1, 3]] = (b[:, [1, 3]] - py) / r + y0
        b[:, [0, 2]] = np.clip(b[:, [0, 2]], x0, x1)
        b[:, [1, 3]] = np.clip(b[:, [1, 3]], y0, y1)
        dets = []
        for bi, ci, si in zip(b, cls, conf):
            if bi[2] - bi[0] < self.cfg.min_box_px or bi[3] - bi[1] < self.cfg.min_box_px:
                continue
            dets.append(Detection(int(ci), self.names.get(int(ci), str(ci)), float(si), bi.astype(np.float32)))
        return dets

    def _dedup_vehicles(self, boxes: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> np.ndarray:
        """end-to-end 輸出偶爾同一台車同時給 car 與 truck：同屬車輛且 IoU 高的只留分數高者。"""
        order = np.argsort(-conf)
        veh = np.array([self.names.get(int(c), "") in VEHICLE_NAMES for c in cls])
        iou = _iou_matrix(boxes, boxes)
        keep: list[int] = []
        for i in order:
            if veh[i] and any(veh[k] and iou[i, k] > self.cfg.iou for k in keep):
                continue
            keep.append(int(i))
        return np.array(keep, np.int64)

    def detect(self, bgr: np.ndarray) -> list[Detection]:
        return self.process(bgr).detections

    def process(self, bgr: np.ndarray, t_capture_ns: int = 0) -> DetectorResult:
        t0 = time.perf_counter()
        x = self.preprocess(bgr)
        t1 = time.perf_counter()
        out = self.infer(x)
        t2 = time.perf_counter()
        dets = self.postprocess(out)
        t3 = time.perf_counter()
        h, w = bgr.shape[:2]
        return DetectorResult(dets, t_capture_ns, (w, h), (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3)

    def warmup(self, n: int = 3) -> None:
        for _ in range(n):
            self.infer(self._x)

    # ------------------------------------------------------------ 疊圖
    @staticmethod
    def draw(img: np.ndarray, result: DetectorResult, thickness: int = 2) -> np.ndarray:
        colors = {"person": (0, 200, 255), "traffic light": (0, 255, 0), "stop sign": (0, 0, 255)}
        for d in result.detections:
            c = colors.get(d.name, (255, 160, 0))
            x1, y1, x2, y2 = (int(round(v)) for v in d.xyxy)
            cv2.rectangle(img, (x1, y1), (x2, y2), c, thickness)
            cv2.putText(img, f"{d.name} {d.conf:.2f}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
        cv2.putText(img, f"det {result.ms_total:.1f} ms", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return img


# ====================================================================== 前車追蹤
@dataclass
class LeadTrackerConfig:
    # 影像空間走廊：正規化 (u, v) 多邊形；None = 依相機模型把 |y| ≤ corridor_half_width_m 的帶狀區投影出來
    corridor_norm: list[tuple[float, float]] | None = None
    corridor_half_width_m: float = 1.7
    corridor_x_range_m: tuple[float, float] = (2.0, 90.0)
    min_overlap_frac: float = 0.3  # 框與走廊在框底那一列的水平重疊比例（取兩者較窄者為分母）
    # 自車排除：正規化 xyxy；None = 依相機模型與 EgoCarBox 投影
    ego_box_norm: tuple[float, float, float, float] | None = None
    ego_iou_thresh: float = 0.35
    ego_inside_frac: float = 0.85  # 框有這麼多面積落在自車框內、且框底接近自車框底 → 視為自車
    # IoU 追蹤
    iou_match: float = 0.25
    max_misses: int = 6
    min_hits: int = 2
    # TTC（框高成長率；框底被自車或畫面邊緣遮住時改用框寬）
    ttc_window_s: float = 0.6
    ttc_min_samples: int = 4
    inv_ttc_alpha: float = 0.35  # 成長率「預測＋修正」濾波的修正係數
    ttc_max_s: float = 30.0
    # 距離估計
    obj_height_m: dict[str, float] = field(
        default_factory=lambda: {"car": 1.5, "truck": 3.0, "bus": 3.2, "motorcycle": 1.4, "bicycle": 1.6, "person": 1.75}
    )
    # 框底被自車擋住時框高不可靠 → 用車寬估距離
    obj_width_m: dict[str, float] = field(
        default_factory=lambda: {"car": 1.85, "truck": 2.5, "bus": 2.55, "motorcycle": 0.8, "bicycle": 0.6, "person": 0.55}
    )
    ego_front_m: float = 2.3  # 自車中心到前保險桿（模擬器車長 4.6 m）
    # 緊急煞車
    aeb_classes: tuple[str, ...] = ("person", "car", "truck", "bus", "motorcycle", "bicycle")
    aeb_ttc_s: float = 1.4
    aeb_max_gap_m: float = 40.0  # TTC 規則只在這個距離內生效（遠處框太小、雜訊大）
    aeb_min_gap_m: float = 4.0  # 極近：不管 TTC 直接煞
    side_gap_m: float = -0.3  # 車尾在我方車頭後面超過這個距離（gap 為負）→ 在旁邊並行，不是前車、不觸發 AEB
    aeb_person_gap_m: float = 10.0  # 行人在走廊內且在這個距離內
    aeb_min_conf: float = 0.35
    aeb_hold_s: float = 0.5


@dataclass
class Track:
    id: int
    name: str
    cls_id: int
    box: np.ndarray
    conf: float
    t_first: float
    t_last: float
    hits: int = 1
    misses: int = 0
    in_path: bool = False
    is_ego: bool = False
    bottom_visible: bool = True
    dist_m: float | None = None  # 前車車尾在自車座標的 x
    gap_m: float | None = None  # 自車前保險桿到前車車尾
    range_cam_m: float | None = None  # 相機到前車的距離（TTC 換算用）
    growth: float | None = None  # 平滑後的 d ln(size)/dt（1/s）
    t_growth: float | None = None
    ttc_s: float | None = None
    closing_mps: float | None = None
    hist: deque = field(default_factory=lambda: deque(maxlen=60), repr=False)

    @property
    def confirmed(self) -> bool:
        return self.hits >= 2


@dataclass
class LeadResult:
    lead: Track | None
    tracks: list[Track]
    emergency_brake: bool = False
    reason: str = ""
    corridor_px: np.ndarray | None = None
    ego_box_px: np.ndarray | None = None
    traffic_lights: list[Track] = field(default_factory=list)
    stop_signs: list[Track] = field(default_factory=list)

    @property
    def lead_dist_m(self) -> float | None:
        return None if self.lead is None else self.lead.gap_m

    @property
    def lead_ttc_s(self) -> float | None:
        return None if self.lead is None else self.lead.ttc_s

    # 別名（與 Plan 欄位、整合層的取值習慣一致）：dist_m = 自車前保險桿到前車車尾的間距
    @property
    def dist_m(self) -> float | None:
        return self.lead_dist_m

    @property
    def ttc_s(self) -> float | None:
        return self.lead_ttc_s

    def plan_fields(self) -> dict[str, Any]:
        """對應 opgta6.types.Plan 的欄位。"""
        return {"lead_dist_m": self.lead_dist_m, "lead_ttc_s": self.lead_ttc_s, "emergency_brake": self.emergency_brake}


def default_corridor(cam: CameraModel, half_width_m: float, x_range_m: tuple[float, float], n: int = 24) -> np.ndarray:
    """把自車前方 |y| ≤ half_width 的地面帶投影成影像多邊形（像素）。"""
    xs = np.geomspace(max(0.5, x_range_m[0] - cam.x_m), x_range_m[1] - cam.x_m, n) + cam.x_m
    left = np.stack([xs, np.full_like(xs, half_width_m)], axis=1)
    right = np.stack([xs[::-1], np.full_like(xs, -half_width_m)], axis=1)
    uv, ok = cam.ground_to_image(np.concatenate([left, right]))
    return uv[ok].astype(np.float32)


def path_corridor(
    cam: CameraModel, path_xy: np.ndarray, half_width_m: float, x_range_m: tuple[float, float], n: int = 24
) -> np.ndarray | None:
    """沿預測路徑（自車座標折線，例如車道中心或小地圖路線）左右各 half_width 的帶狀區 → 影像多邊形。
    彎道上前車不在正前方，直的走廊會漏掉它。"""
    p = np.asarray(path_xy, dtype=np.float64).reshape(-1, 2)
    if len(p) < 2:
        return None
    seg = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1.0:
        return None
    # 以弧長取樣（近處密、遠處疏），只取 x 在範圍內的部分
    q = np.geomspace(1.0, max(2.0, s[-1]), n) - 1.0
    px, py = np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])
    tx, ty = np.gradient(px), np.gradient(py)
    nrm = np.hypot(tx, ty) + 1e-9
    nx, ny = -ty / nrm, tx / nrm  # 左法線
    keep = (px >= x_range_m[0]) & (px <= x_range_m[1])
    if np.count_nonzero(keep) < 2:
        return None
    left = np.stack([px + half_width_m * nx, py + half_width_m * ny], axis=1)[keep]
    right = np.stack([px - half_width_m * nx, py - half_width_m * ny], axis=1)[keep][::-1]
    uv, ok = cam.ground_to_image(np.concatenate([left, right]))
    return uv[ok].astype(np.float32) if np.count_nonzero(ok) >= 3 else None


def _row_extent(poly: np.ndarray, v: float) -> tuple[float, float] | None:
    """多邊形與水平線 v 的交集 [u_min, u_max]（凸多邊形）。v 超出範圍時取最近的端點列。"""
    vmin, vmax = float(poly[:, 1].min()), float(poly[:, 1].max())
    v = min(max(v, vmin + 1e-3), vmax - 1e-3)
    us = []
    n = len(poly)
    for i in range(n):
        (u1, v1), (u2, v2) = poly[i], poly[(i + 1) % n]
        if (v1 - v) * (v2 - v) <= 0 and v1 != v2:
            us.append(u1 + (v - v1) * (u2 - u1) / (v2 - v1))
    if len(us) < 2:
        return None
    return min(us), max(us)


class LeadTracker:
    """在影像空間走廊內挑前車、IoU 追蹤、框尺寸成長率算 TTC，並做緊急煞車判斷。"""

    def __init__(
        self,
        cfg: LeadTrackerConfig | None = None,
        cam: CameraModel | None = None,
        car: EgoCarBox | None = None,
    ) -> None:
        self.cfg = cfg or LeadTrackerConfig()
        self.cam0 = cam or CameraModel.sim_chase()
        self.car = car or EgoCarBox()
        self.tracks: list[Track] = []
        self._next_id = 1
        self._aeb_until = -1.0
        self._aeb_reason = ""
        self._geom_wh: tuple[int, int] | None = None

    # ------------------------------------------------------------ 幾何（依影格大小快取）
    def _geometry(self, w: int, h: int) -> None:
        if self._geom_wh == (w, h):
            return
        cam = self.cam0.scaled(w, h)
        self.cam = cam
        c = self.cfg
        if c.corridor_norm:
            self.corridor0 = np.asarray(c.corridor_norm, np.float32) * np.array([w, h], np.float32)
        else:
            self.corridor0 = default_corridor(cam, c.corridor_half_width_m, c.corridor_x_range_m)
        self.corridor = self.corridor0
        if c.ego_box_norm is not None:
            x0, y0, x1, y1 = c.ego_box_norm
            self.ego_box = np.array([x0 * w, y0 * h, x1 * w, y1 * h], np.float32)
            self.ego_poly = np.array([[x0 * w, y0 * h], [x1 * w, y0 * h], [x1 * w, y1 * h], [x0 * w, y1 * h]], np.float32)
        else:
            polys = ego_car_polygons(cam, EgoCarBox(**{**self.car.to_dict(), "margin_m": 0.0}))  # enabled=False → []
            if not polys:
                self.ego_box = None
                self.ego_poly = None
            else:
                p = np.clip(np.concatenate(polys), [0, 0], [w, h])
                self.ego_poly = cv2.convexHull(p.astype(np.float32)).reshape(-1, 2)
                self.ego_box = np.array([p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()], np.float32)
        self._geom_wh = (w, h)

    def _is_ego(self, box: np.ndarray) -> bool:
        if self.ego_box is None:
            return False
        e = self.ego_box
        iou = float(_iou_matrix(box[None], e[None])[0, 0])
        if iou > self.cfg.ego_iou_thresh:
            return True
        ix = max(0.0, min(box[2], e[2]) - max(box[0], e[0]))
        iy = max(0.0, min(box[3], e[3]) - max(box[1], e[1]))
        area = max(1e-6, (box[2] - box[0]) * (box[3] - box[1]))
        near_bottom = box[3] > e[3] - 0.15 * (e[3] - e[1])
        if ix * iy / area > self.cfg.ego_inside_frac and near_bottom:
            return True
        # 自車的一部分（例如追尾鏡頭下皮卡的駕駛艙）被另外框成一台車：框中心落在自車框內、且比自車框小
        cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
        e_area = max(1e-6, (e[2] - e[0]) * (e[3] - e[1]))
        return bool(self.cfg.ego_box_norm is not None and e[0] <= cx <= e[2] and e[1] <= cy <= e[3] and area < e_area)

    def _bottom_visible(self, box: np.ndarray, w: int, h: int) -> bool:
        if box[3] >= h - 2:
            return False
        if self.ego_poly is not None:
            pt = (float((box[0] + box[2]) / 2), float(box[3]) + 2.0)
            if cv2.pointPolygonTest(self.ego_poly.reshape(-1, 1, 2), pt, False) >= 0:
                return False
        return True

    def _in_path(self, box: np.ndarray) -> bool:
        ext = _row_extent(self.corridor, float(box[3]))
        if ext is None:
            return False
        ov = min(box[2], ext[1]) - max(box[0], ext[0])
        den = max(1.0, min(box[2] - box[0], ext[1] - ext[0]))
        return ov / den >= self.cfg.min_overlap_frac

    def _distance(self, tr: Track) -> None:
        cam, b = self.cam, tr.box
        x_rear: float | None = None
        rng: float | None = None
        if tr.bottom_visible:
            g, ok = cam.image_to_ground(np.array([[(b[0] + b[2]) / 2, b[3]]]))
            if ok[0]:
                x_rear = float(g[0, 0])
                rng = float(math.hypot(g[0, 0] - cam.C[0], g[0, 1] - cam.C[1]))
        if x_rear is None:
            w_img, h_img = cam.width, cam.height
            side_cut = b[0] <= 1 or b[2] >= w_img - 2
            wm = self.cfg.obj_width_m.get(tr.name)
            hm = self.cfg.obj_height_m.get(tr.name)
            wp, hp = float(b[2] - b[0]), float(b[3] - b[1])
            if not tr.bottom_visible and not side_cut and wm and wp > 2:
                rng = cam.fx * wm / wp  # 框底被擋：用寬度
            elif hm and hp > 2 and b[3] < h_img - 2:
                rng = cam.fy * hm / hp
            elif wm and wp > 2:
                rng = cam.fx * wm / wp
            if rng is not None:
                x_rear = cam.C[0] + rng
        tr.dist_m = x_rear
        tr.range_cam_m = rng
        tr.gap_m = None if x_rear is None else x_rear - self.cfg.ego_front_m

    def _ttc(self, tr: Track) -> None:
        """尺寸成長率 g = d ln(size)/dt（相機距離 Z 的倒數 TTC：g = −Ż/Z）→ 接近速度 = g·Z → 自車 TTC = 間距 / 接近速度。

        - 尺寸用框高；這一張框底被自車或畫面下緣擋住時改用框寬（整個視窗都用同一種量，避免切換時的假成長）。
        - 視窗內的線性迴歸估到的是視窗「中點」的成長率；等速接近時 g 會隨時間變大，
          用 g_now = g / (1 − g·τ)（τ = 最新樣本與時間中點的差）補回這段延遲。
        - 平滑：對 g 做「預測＋修正」（等速接近的預測 g' = g / (1 − g·dt)），不會因平滑而延遲。
        """
        c = self.cfg
        hist = [hh for hh in tr.hist if tr.t_last - hh[0] <= c.ttc_window_s]
        if not hist:
            return
        cur = hist[-1]
        if cur[3]:  # 框底看得到 → 用框高（只取框底也看得到的樣本）
            vals = [(hh[0], hh[1]) for hh in hist if hh[3]]
        elif not cur[4]:  # 框底被擋 → 用框寬（左右沒被畫面切掉的樣本）
            vals = [(hh[0], hh[2]) for hh in hist if not hh[4]]
        else:
            vals = []
        g_meas = None
        if len(vals) >= c.ttc_min_samples:
            t = np.array([v[0] for v in vals])
            y = np.log(np.maximum(np.array([v[1] for v in vals]), 1.0))
            tm = t - t.mean()
            den = float((tm * tm).sum())
            if den > 1e-6:
                g = float((tm * (y - y.mean())).sum() / den)
                tau = float(t[-1] - t.mean())
                g_meas = g / (1.0 - g * tau) if g * tau < 0.8 else g / 0.2
        if tr.growth is not None and tr.t_growth is not None:
            dt = max(0.0, tr.t_last - tr.t_growth)
            g_pred = tr.growth / (1.0 - tr.growth * dt) if tr.growth * dt < 0.8 else tr.growth / 0.2
            tr.growth = g_pred if g_meas is None else g_pred + c.inv_ttc_alpha * (g_meas - g_pred)
            tr.t_growth = tr.t_last
        elif g_meas is not None:
            tr.growth, tr.t_growth = g_meas, tr.t_last
        if tr.growth is None or tr.range_cam_m is None or tr.gap_m is None:
            tr.ttc_s, tr.closing_mps = None, None
            return
        closing = tr.growth * tr.range_cam_m  # 尺寸成長率 × 相機距離 = 接近速度
        tr.closing_mps = closing
        if closing <= 0.05:
            tr.ttc_s = None
        else:
            tr.ttc_s = min(c.ttc_max_s, max(0.0, tr.gap_m) / closing)

    # ------------------------------------------------------------ 主流程
    def update(
        self,
        detections: list[Detection] | DetectorResult,
        t_s: float | None = None,
        frame_wh: tuple[int, int] | None = None,
        path_xy: np.ndarray | None = None,
        curvature: float | None = None,
    ) -> LeadResult:
        """detections：本影格偵測（list 或 DetectorResult）；t_s：影格擷取時間（秒，單調時鐘；
        None 時取 DetectorResult.t_capture_ns，再不行用現在時間）；frame_wh：(寬, 高)，可由 DetectorResult 推得。
        path_xy／curvature（可選）：預測路徑（自車座標）或曲率，走廊會沿著它彎；都沒給就用正前方的直走廊。"""
        if isinstance(detections, DetectorResult):
            frame_wh = frame_wh or detections.frame_wh
            if t_s is None and detections.t_capture_ns:
                t_s = detections.t_capture_ns / 1e9
            detections = detections.detections
        if t_s is None:
            t_s = time.monotonic()
        if not frame_wh or frame_wh[0] <= 0:
            frame_wh = self._geom_wh or (self.cam0.width, self.cam0.height)
        w, h = frame_wh
        self._geometry(w, h)
        c = self.cfg
        self.corridor = self.corridor0
        if path_xy is None and curvature is not None and abs(curvature) > 1e-5 and not c.corridor_norm:
            xs = np.linspace(0.0, c.corridor_x_range_m[1], 30)
            path_xy = np.stack([xs, 0.5 * curvature * xs * xs], axis=1)
        if path_xy is not None and not c.corridor_norm:
            poly = path_corridor(self.cam, path_xy, c.corridor_half_width_m, c.corridor_x_range_m)
            if poly is not None:
                self.corridor = poly
        dets = [d for d in detections if d.name in ROAD_USER_NAMES or d.name in ("traffic light", "stop sign")]
        boxes = np.array([d.xyxy for d in dets], np.float32).reshape(-1, 4)
        tboxes = np.array([t.box for t in self.tracks], np.float32).reshape(-1, 4)
        iou = _iou_matrix(tboxes, boxes)
        # 同一大類才配對（車種之間可互換，行人/號誌/標誌各自一類）
        def grp(name: str) -> str:
            return "veh" if name in VEHICLE_NAMES else name

        for i, tr in enumerate(self.tracks):
            for j, d in enumerate(dets):
                if grp(tr.name) != grp(d.name):
                    iou[i, j] = 0.0
        matched_t: set[int] = set()
        matched_d: set[int] = set()
        if iou.size:
            for flat in np.argsort(-iou, axis=None):
                i, j = divmod(int(flat), iou.shape[1])
                if iou[i, j] < c.iou_match:
                    break
                if i in matched_t or j in matched_d:
                    continue
                matched_t.add(i)
                matched_d.add(j)
                tr, d = self.tracks[i], dets[j]
                tr.box, tr.conf, tr.t_last = d.xyxy.copy(), d.conf, t_s
                if d.conf > 0.5 or tr.name not in VEHICLE_NAMES:
                    tr.name, tr.cls_id = d.name, d.cls_id
                tr.hits += 1
                tr.misses = 0
        for i, tr in enumerate(self.tracks):
            if i not in matched_t:
                tr.misses += 1
        for j, d in enumerate(dets):
            if j not in matched_d:
                self.tracks.append(Track(self._next_id, d.name, d.cls_id, d.xyxy.copy(), d.conf, t_s, t_s))
                self._next_id += 1
        self.tracks = [t for t in self.tracks if t.misses <= c.max_misses]

        lead: Track | None = None
        for tr in self.tracks:
            if tr.misses:
                continue
            b = tr.box
            tr.is_ego = tr.name in VEHICLE_NAMES and self._is_ego(b)
            tr.bottom_visible = self._bottom_visible(b, w, h)
            side_cut = b[0] <= 1 or b[2] >= w - 2
            tr.hist.append((t_s, float(b[3] - b[1]), float(b[2] - b[0]), tr.bottom_visible, side_cut))
            if tr.name not in ROAD_USER_NAMES:
                continue
            tr.in_path = (not tr.is_ego) and self._in_path(b)
            self._distance(tr)
            self._ttc(tr)
            if tr.in_path and tr.hits >= c.min_hits and tr.gap_m is not None and tr.gap_m >= c.side_gap_m:
                if lead is None or tr.gap_m < (lead.gap_m if lead.gap_m is not None else 1e9):
                    lead = tr

        # 緊急煞車
        reason = ""
        for tr in self.tracks:
            if tr.misses or not tr.in_path or tr.hits < c.min_hits or tr.name not in c.aeb_classes:
                continue
            if tr.conf < c.aeb_min_conf or tr.gap_m is None or tr.gap_m < c.side_gap_m:
                continue  # 沒有距離、或在旁邊並行（車尾在我方車頭後面）
            if tr.gap_m < c.aeb_min_gap_m:
                reason = f"{tr.name}#{tr.id} very close {tr.gap_m:.1f} m"
            elif tr.name == "person" and tr.gap_m < c.aeb_person_gap_m:
                reason = f"person#{tr.id} in path {tr.gap_m:.1f} m"
            elif tr.ttc_s is not None and tr.ttc_s < c.aeb_ttc_s and tr.gap_m < c.aeb_max_gap_m:
                reason = f"{tr.name}#{tr.id} TTC {tr.ttc_s:.2f} s"
            if reason:
                break
        if reason:
            self._aeb_until = t_s + c.aeb_hold_s
            self._aeb_reason = reason
        emergency = t_s <= self._aeb_until
        if emergency and not reason:
            reason = self._aeb_reason + " (hold)"
        live = [t for t in self.tracks if not t.misses]
        return LeadResult(
            lead=lead,
            tracks=live,
            emergency_brake=emergency,
            reason=reason,
            corridor_px=self.corridor,
            ego_box_px=self.ego_box,
            traffic_lights=[t for t in live if t.name == "traffic light" and t.hits >= c.min_hits],
            stop_signs=[t for t in live if t.name == "stop sign" and t.hits >= c.min_hits],
        )

    def reset(self) -> None:
        self.tracks.clear()
        self._aeb_until = -1.0

    # ------------------------------------------------------------ 疊圖
    @staticmethod
    def draw(img: np.ndarray, result: LeadResult) -> np.ndarray:
        if result.corridor_px is not None and len(result.corridor_px) >= 3:
            cv2.polylines(img, [np.round(result.corridor_px).astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 255), 1, cv2.LINE_AA)
        if result.ego_box_px is not None:
            x1, y1, x2, y2 = (int(round(v)) for v in result.ego_box_px)
            cv2.rectangle(img, (x1, y1), (x2, y2), (128, 128, 128), 1)
        for tr in result.tracks:
            x1, y1, x2, y2 = (int(round(v)) for v in tr.box)
            if tr.is_ego:
                col = (128, 128, 128)
            elif tr is result.lead:
                col = (0, 0, 255) if result.emergency_brake else (0, 165, 255)
            elif tr.in_path:
                col = (0, 255, 255)
            else:
                col = (200, 200, 200)
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2 if tr is result.lead else 1)
            label = f"#{tr.id} {tr.name}"
            if tr.gap_m is not None and not tr.is_ego:
                label += f" {tr.gap_m:.0f}m"
            if tr.ttc_s is not None:
                label += f" ttc {tr.ttc_s:.1f}s"
            cv2.putText(img, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
        if result.emergency_brake:
            cv2.putText(img, f"AEB: {result.reason}", (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
        return img
