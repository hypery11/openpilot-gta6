# openpilot-gta6 架構與介面規格

> 這份文件是各模組之間的契約。改介面前先改這裡。

## 兩個版本

| 版本 | 影像來源 | 控制輸出 |
|---|---|---|
| Remote Play 版 | `rpbridge` 解碼 PS5 Remote Play 串流 → 共享記憶體 `/rpb_frames`（NV12） | `rpbridge` → PS5（Remote Play 手把通道） |
| 鏡頭版 | MacBook 內建鏡頭拍電視（AVFoundation）→ ArUco 校正成「螢幕畫面」 | 同上（`rpbridge --no-video`） |

不使用任何硬體轉接器。

## 行程

```
rpbridge（C，libchiaki）──共享記憶體 /rpb_frames（NV12）──► opgta6.app.drive（Python）
   ▲  UDP 127.0.0.1:47001 指令（rpb_cmd_t）                    │
   └────────────────────────────────────────────────────────────┘
   └── UDP 127.0.0.1:47002 遙測（rpb_telem_t，~100 Hz）──► opgta6.app.drive
opgta6.sim：可完全取代 rpbridge（同一份共享記憶體與 UDP 協定），用來在沒有 PS5 時開發。
```

- 協定定義：rpbridge 的 `include/rpb_protocol.h`（C；這個資料夾裡是 `bridge/include/`）與 `opgta6/protocol.py`（Python），兩者必須一致。
- 共享記憶體讀寫：`opgta6/ipc/shm.py`（`FrameRingReader`、`FrameRingWriter`）。
- UDP：`opgta6/ipc/udp.py`（`CommandSender`、`TelemetryReceiver`、`CommandReceiver`、`TelemetrySender`）。
- 所有工具都要接受 `--shm NAME --cmd-port N --telem-port N`，測試時用非預設值避免互相干擾。

## 共通慣例

- 時間：`time.monotonic_ns()`；C 端 `clock_gettime_nsec_np(CLOCK_UPTIME_RAW)`（已驗證兩者相同）。
- 自車座標：x 向前、y 向左（公尺）；角度與曲率左轉為正（rad、1/m）。
- 影像座標：u 向右、v 向下（像素）；正規化座標 0..1。
- 手把（chiaki/SDL 慣例）：`lx` 負 = 左、`ly` 負 = 上；扳機 0..255。
- 控制層內部：`steer ∈ [-1, 1]`（+1 = 搖桿推到最右）、`throttle ∈ [0, 1]`（R2）、`brake ∈ [0, 1]`（L2）。
- 預設影格 1280×720（模擬器）或 1920×1080（Remote Play 1080p）；模組一律用正規化座標設定 ROI。
- 程式碼註解與文件用繁體中文（台灣），識別字用英文。

## 型別（`opgta6/types.py`）

- `Frame`：`seq, t_capture_ns, width, height, fmt (FMT_NV12|FMT_BGR24), data, source`；`bgr()`、`gray()`、`nv12()`。
- `FrameSource`：`start()`、`read(timeout_s) -> Frame | None`（比上次新的影格）、`stop()`、`name`。
- `Plan`：感知融合後的駕駛計畫（曲率、路徑、橫向偏移、航向誤差、v_est、前車距離／TTC、緊急煞車…）。

## Python 模組

| 模組 | 主要類別 | 負責 |
|---|---|---|
| `opgta6/sources/remoteplay.py` | `ShmSource` | 讀 `/rpb_frames` |
| `opgta6/sources/camera.py` | `CameraSource` | AVFoundation 鏡頭擷取 |
| `opgta6/sources/video.py` | `VideoFileSource` | 回放錄影 |
| `opgta6/vision/rectify.py` | `ScreenRectifier` | ArUco → 單應性矩陣 → 螢幕畫面；反投影疊圖 |
| `opgta6/vision/minimap.py` | `MinimapRoute` | 小地圖 GPS 路線 → 航向誤差、前方轉彎 |
| `opgta6/vision/detector.py` | `ObjectDetector`, `LeadTracker` | YOLO（Core ML）→ 前車、行人、號誌；TTC |
| `opgta6/vision/flow.py` | `FlowSpeedEstimator` | 光流 → 車速與偏航率估計 |
| `opgta6/vision/lanes.py` | `LaneDetector` | 傳統車道線 → 橫向偏移、航向、曲率 |
| `opgta6/models/openpilot.py` | `OpenpilotDriver` | openpilot 駕駛模型 → 曲率、加速度、路徑、車道線 |
| `opgta6/control/*` | `LateralController`, `LongitudinalController`, `Engagement` | 控制與狀態機 |
| `opgta6/app/drive.py` | — | 主迴圈、UI、記錄 |
| `opgta6/sim/` | — | 模擬器（假 bridge） |

每個感知模組提供 `process(...) -> XxxResult`（dataclass）與 `draw(img_bgr, result)`（除錯疊圖）。

## 模擬器 HUD 與鏡頭預設（感知模組的預設值要對得上）

- 小地圖：畫面左下圓角矩形，正規化範圍 x ∈ [0.015, 0.175]、y ∈ [0.73, 0.97]；車頭朝上旋轉；
  玩家箭頭在小地圖矩形內 (0.5, 0.62)；GPS 路線為粉紅色 RGB(255, 64, 200)，線寬約畫面高度的 1.2%；
  1 像素（1280×720 畫面）約 1.5 公尺。實際 GTA6 數值解鎖後用 `tools/minimap_tune.py` 重新調整。
- 追尾鏡頭：車後 6.0 m、離地 2.2 m、俯角 8°、水平 FOV 70°；自車畫在畫面下方中央。
- 引擎蓋鏡頭（選用）：離地 1.2 m、車頭位置、俯角 0°、水平 FOV 60°。

## 安全規則

- 只在單機故事模式使用。
- 自動駕駛永遠不能按按鈕（bridge 白名單預設 0）；只動左搖桿 X、R2、L2（延遲測試時允許右搖桿）。
- bridge 端：指令逾時 100 ms → 中立／人類；人類任何明顯輸入立刻讓手並保持 500 ms。
- Python 端：感知中斷 > 0.25 s 鬆油門、> 0.75 s 平緩煞停、> 3 s 解除。
