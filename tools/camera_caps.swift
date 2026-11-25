// camera_caps.swift — 列出 AVCaptureDevice、每個格式與幀率範圍，以及 macOS 上
// 曝光／白平衡／對焦模式（locked、continuousAuto…）的支援情況。
//
// 用法（在專案根目錄）：
//   swift tools/camera_caps.swift                              # 只列出，不開鏡頭、不需要相機權限
//   swift tools/camera_caps.swift --try-lock                   # 實際開鏡頭，試著鎖定曝光／白平衡／對焦並觀察 5 秒
//   swift tools/camera_caps.swift --try-lock --device FaceTime --seconds 10
//
// 「OpenCV 索引」就是 OpenCV AVFoundation 後端用的索引（devicesWithMediaType(video) + (muxed)，
// 依 uniqueID 排序），給 opgta6.sources.camera.CameraSource(index) 或 --device 用。
// --try-lock 需要相機權限：第一次會跳出授權視窗，權限屬於執行它的終端機 App。
// macOS 沒有手動曝光（快門／ISO）API；這裡只能試 .locked 模式，鎖定後請晃動手或改變電視亮度，
// 看「亮度」那欄是否還在變，確認是否真的鎖住。

import AVFoundation
import CoreMedia
import Foundation

// MARK: - 參數

var tryLock = false
var seconds = 5.0
var deviceQuery: String?
var argIndex = 1
let argv = CommandLine.arguments
while argIndex < argv.count {
    let a = argv[argIndex]
    switch a {
    case "--try-lock":
        tryLock = true
    case "--seconds":
        argIndex += 1
        if argIndex < argv.count, let v = Double(argv[argIndex]), v > 0 { seconds = v }
    case "--device":
        argIndex += 1
        if argIndex < argv.count { deviceQuery = argv[argIndex] }
    case "-h", "--help":
        print("用法：swift tools/camera_caps.swift [--try-lock] [--device 名稱或OpenCV索引] [--seconds N]")
        exit(0)
    default:
        print("未知參數：\(a)（用 --help 看用法）")
        exit(2)
    }
    argIndex += 1
}

// MARK: - 小工具

func fourCC(_ code: UInt32) -> String {
    let bytes = [24, 16, 8, 0].map { UInt8((code >> UInt32($0)) & 0xFF) }
    if bytes.allSatisfy({ $0 >= 32 && $0 < 127 }), let s = String(bytes: bytes, encoding: .ascii) {
        return "'\(s)'"
    }
    return String(format: "0x%08X", code)
}

func durationText(_ t: CMTime) -> String {
    let s = CMTimeGetSeconds(t)
    guard t.isValid, s.isFinite, s > 0 else { return "（未設定）" }
    return String(format: "%.4f s（%.2f fps）", s, 1.0 / s)
}

func yesNo(_ b: Bool) -> String { b ? "支援" : "不支援" }

/// 依終端機顯示寬度補空白（中日韓全形字算 2 格）。
func pad(_ s: String, _ n: Int) -> String {
    let width = s.unicodeScalars.reduce(0) { $0 + ($1.value >= 0x1100 ? 2 : 1) }
    return width >= n ? s : s + String(repeating: " ", count: n - width)
}

func authText(_ s: AVAuthorizationStatus) -> String {
    switch s {
    case .authorized: return "已授權（authorized）"
    case .denied: return "已拒絕（denied）→ 系統設定 → 隱私權與安全性 → 相機，允許你的終端機 App"
    case .restricted: return "受限制（restricted）"
    case .notDetermined: return "尚未決定（notDetermined）：第一次開鏡頭時系統會詢問"
    @unknown default: return "未知（\(s.rawValue)）"
    }
}

let exposureModes: [(AVCaptureDevice.ExposureMode, String)] = [
    (.locked, "locked"), (.autoExpose, "autoExpose"),
    (.continuousAutoExposure, "continuousAutoExposure"), (.custom, "custom"),
]
let whiteBalanceModes: [(AVCaptureDevice.WhiteBalanceMode, String)] = [
    (.locked, "locked"), (.autoWhiteBalance, "autoWhiteBalance"),
    (.continuousAutoWhiteBalance, "continuousAutoWhiteBalance"),
]
let focusModes: [(AVCaptureDevice.FocusMode, String)] = [
    (.locked, "locked"), (.autoFocus, "autoFocus"), (.continuousAutoFocus, "continuousAutoFocus"),
]

// 不讀全域變數，Swift 5 與 Swift 6 語言模式都能編譯
func name(_ m: AVCaptureDevice.ExposureMode) -> String {
    switch m {
    case .locked: return "locked"
    case .autoExpose: return "autoExpose"
    case .continuousAutoExposure: return "continuousAutoExposure"
    case .custom: return "custom"
    @unknown default: return "\(m.rawValue)"
    }
}

func name(_ m: AVCaptureDevice.WhiteBalanceMode) -> String {
    switch m {
    case .locked: return "locked"
    case .autoWhiteBalance: return "autoWhiteBalance"
    case .continuousAutoWhiteBalance: return "continuousAutoWhiteBalance"
    @unknown default: return "\(m.rawValue)"
    }
}

func name(_ m: AVCaptureDevice.FocusMode) -> String {
    switch m {
    case .locked: return "locked"
    case .autoFocus: return "autoFocus"
    case .continuousAutoFocus: return "continuousAutoFocus"
    @unknown default: return "\(m.rawValue)"
    }
}

/// 舊 API devicesWithMediaType:（OpenCV 用的）。用 ObjC runtime 呼叫，避免 deprecated 警告。
func legacyDevices(_ mediaType: AVMediaType) -> [AVCaptureDevice] {
    let cls: AnyObject = AVCaptureDevice.self
    let sel = NSSelectorFromString("devicesWithMediaType:")
    guard cls.responds(to: sel), let r = cls.perform(sel, with: mediaType.rawValue) else { return [] }
    return (r.takeUnretainedValue() as? [AVCaptureDevice]) ?? []
}

/// 讀 AVCaptureDevice 的類別屬性（控制中心的視訊效果）；這個 macOS 沒有就回傳 nil。用 KVC，舊 SDK 也能編譯。
func classFlag(_ key: String) -> Bool? {
    let cls: AnyObject = AVCaptureDevice.self
    let isKey = "is" + key.prefix(1).uppercased() + key.dropFirst()
    guard cls.responds(to: NSSelectorFromString(key)) || cls.responds(to: NSSelectorFromString(isKey)) else {
        return nil
    }
    return cls.value(forKey: key) as? Bool
}

// MARK: - 列出裝置

print("macOS \(ProcessInfo.processInfo.operatingSystemVersionString)")
print("相機權限：\(authText(AVCaptureDevice.authorizationStatus(for: .video)))")

print("\n系統視訊效果（控制中心 → 視訊效果；拍電視時全部關掉）：")
let effects: [(String, String)] = [
    ("centerStageEnabled", "人物居中 Center Stage"), ("portraitEffectEnabled", "人像 Portrait"),
    ("studioLightEnabled", "攝影棚燈光 Studio Light"), ("reactionEffectsEnabled", "反應 Reactions"),
    ("backgroundReplacementEnabled", "背景 Background"), ("edgeLightEnabled", "邊緣光 Edge Light"),
]
for (key, label) in effects {
    if let on = classFlag(key) {
        print("  \(pad(label, 26)) \(on ? "開（請關掉）" : "關")")
    } else {
        print("  \(pad(label, 26)) （這個 macOS 沒有）")
    }
}

var discoveryTypes: [AVCaptureDevice.DeviceType] = [.builtInWideAngleCamera]
if #available(macOS 14.0, *) {
    discoveryTypes.append(.external)
} else {
    discoveryTypes.append(AVCaptureDevice.DeviceType(rawValue: "AVCaptureDeviceTypeExternalUnknown"))
}
let discovered = AVCaptureDevice.DiscoverySession(
    deviceTypes: discoveryTypes, mediaType: nil, position: .unspecified
).devices.filter { $0.hasMediaType(.video) || $0.hasMediaType(.muxed) }

let openCVOrder = (legacyDevices(.video) + legacyDevices(.muxed)).sorted {
    $0.uniqueID.compare($1.uniqueID) == .orderedAscending
}
var all: [AVCaptureDevice] = openCVOrder
for d in discovered where !all.contains(where: { $0.uniqueID == d.uniqueID }) {
    all.append(d)
}

if all.isEmpty {
    print("\n（沒有找到任何影像擷取裝置）")
    if tryLock { print("沒有裝置可以試鎖定。") }
    exit(0)
}

print("\n找到 \(all.count) 個影像裝置：")
for d in all {
    let cv = openCVOrder.firstIndex { $0.uniqueID == d.uniqueID }
    let tag = cv.map { "OpenCV 索引 \($0)" } ?? "OpenCV 看不到"
    print("\n[\(tag)] \(d.localizedName)")
    print("  uniqueID：\(d.uniqueID)")
    print("  modelID：\(d.modelID)    製造商：\(d.manufacturer)")
    print("  類型：\(d.deviceType.rawValue)    傳輸：\(fourCC(UInt32(bitPattern: d.transportType)))")
    print("  已連線：\(d.isConnected ? "是" : "否")    被其他 App 使用中：\(d.isInUseByAnotherApplication ? "是" : "否")")
    let active = d.activeFormat
    print("  格式（\(d.formats.count)）：")
    for (i, f) in d.formats.enumerated() {
        let dims = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
        let sub = CMFormatDescriptionGetMediaSubType(f.formatDescription)
        let ranges = f.videoSupportedFrameRateRanges.map {
            String(format: "%.2f–%.2f", $0.minFrameRate, $0.maxFrameRate)
        }.joined(separator: ", ")
        let mark = f == active ? "  ← 目前" : ""
        print("    #\(pad(String(i), 2)) \(pad("\(dims.width)x\(dims.height)", 10)) \(fourCC(sub))  fps \(ranges)\(mark)")
    }
    print("  目前幀間隔：min \(durationText(d.activeVideoMinFrameDuration))    max \(durationText(d.activeVideoMaxFrameDuration))")
    print("  曝光模式：" + exposureModes.map { "\($0.1) \(yesNo(d.isExposureModeSupported($0.0)))" }.joined(separator: "，")
        + "；目前 \(name(d.exposureMode))，調整中：\(d.isAdjustingExposure ? "是" : "否")")
    print("  白平衡模式：" + whiteBalanceModes.map { "\($0.1) \(yesNo(d.isWhiteBalanceModeSupported($0.0)))" }.joined(separator: "，")
        + "；目前 \(name(d.whiteBalanceMode))，調整中：\(d.isAdjustingWhiteBalance ? "是" : "否")")
    print("  對焦模式：" + focusModes.map { "\($0.1) \(yesNo(d.isFocusModeSupported($0.0)))" }.joined(separator: "，")
        + "；目前 \(name(d.focusMode))，調整中：\(d.isAdjustingFocus ? "是" : "否")")
    print("  曝光測光點：\(yesNo(d.isExposurePointOfInterestSupported))    對焦點：\(yesNo(d.isFocusPointOfInterestSupported))")
    print("  （macOS 沒有手動快門／ISO：setExposureModeCustom、exposureDuration、ISO 都只在 iOS）")
}

guard tryLock else { exit(0) }

// MARK: - 試鎖定

final class Box: @unchecked Sendable {
    var granted = false
}

final class Probe: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    private let lock = NSLock()
    private var frames = 0
    private var luma = 0.0

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard let pb = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return }
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb), bpr = CVPixelBufferGetBytesPerRow(pb)
        let p = base.assumingMemoryBound(to: UInt8.self)
        var sum = 0.0
        var n = 0
        var y = h / 4
        while y < 3 * h / 4 {  // 中央一半區域、每 8 像素取樣的平均亮度（BGRA）
            var x = w / 4
            while x < 3 * w / 4 {
                let o = y * bpr + x * 4
                sum += 0.114 * Double(p[o]) + 0.587 * Double(p[o + 1]) + 0.299 * Double(p[o + 2])
                n += 1
                x += 8
            }
            y += 8
        }
        lock.lock()
        frames += 1
        if n > 0 { luma = sum / Double(n) }
        lock.unlock()
    }

    func snapshot() -> (frames: Int, luma: Double) {
        lock.lock()
        defer { lock.unlock() }
        return (frames, luma)
    }
}

func ensureAuthorized() -> Bool {
    switch AVCaptureDevice.authorizationStatus(for: .video) {
    case .authorized:
        return true
    case .notDetermined:
        print("\n等待相機授權：請在系統視窗中按「允許」…")
        let sem = DispatchSemaphore(value: 0)
        let box = Box()
        AVCaptureDevice.requestAccess(for: .video) { ok in
            box.granted = ok
            sem.signal()
        }
        if sem.wait(timeout: .now() + 60) == .timedOut { return false }
        return box.granted
    default:
        return false
    }
}

func pickDevice(_ query: String?, ordered: [AVCaptureDevice], all: [AVCaptureDevice]) -> AVCaptureDevice? {
    guard let q = query else { return ordered.first ?? all.first }
    if let i = Int(q) { return i >= 0 && i < ordered.count ? ordered[i] : nil }
    return all.first { $0.localizedName.localizedCaseInsensitiveContains(q) || $0.uniqueID == q }
}

guard ensureAuthorized() else {
    print("\n沒有相機權限，無法試鎖定。到「系統設定 → 隱私權與安全性 → 相機」允許你的終端機 App，或執行 tccutil reset Camera。")
    exit(1)
}
guard let dev = pickDevice(deviceQuery, ordered: openCVOrder, all: all) else {
    print("\n找不到 --device \(deviceQuery ?? "")")
    exit(2)
}

print("\n=== 試鎖定：\(dev.localizedName) ===")
let session = AVCaptureSession()
guard let input = try? AVCaptureDeviceInput(device: dev), session.canAddInput(input) else {
    print("無法建立 AVCaptureDeviceInput（被其他 App 占用？）")
    exit(1)
}
session.addInput(input)
let output = AVCaptureVideoDataOutput()
output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA)]
output.alwaysDiscardsLateVideoFrames = true
let probe = Probe()
output.setSampleBufferDelegate(probe, queue: DispatchQueue(label: "opgta6.camera_caps.frames"))
guard session.canAddOutput(output) else {
    print("無法加入 AVCaptureVideoDataOutput")
    exit(1)
}
session.addOutput(output)
session.startRunning()
Thread.sleep(forTimeInterval: 1.5)  // 讓自動曝光先收斂
let before = probe.snapshot()
print(String(format: "鎖定前：%d 張，中央平均亮度 %.1f", before.frames, before.luma))

do {
    try dev.lockForConfiguration()
    if dev.isExposureModeSupported(.locked) {
        dev.exposureMode = .locked
        print("  曝光：設為 locked → 讀回 \(name(dev.exposureMode))")
    } else {
        print("  曝光：不支援 locked")
    }
    if dev.isWhiteBalanceModeSupported(.locked) {
        dev.whiteBalanceMode = .locked
        print("  白平衡：設為 locked → 讀回 \(name(dev.whiteBalanceMode))")
    } else {
        print("  白平衡：不支援 locked")
    }
    if dev.isFocusModeSupported(.locked) {
        dev.focusMode = .locked
        print("  對焦：設為 locked → 讀回 \(name(dev.focusMode))")
    } else {
        print("  對焦：不支援 locked")
    }
    let has30 = dev.activeFormat.videoSupportedFrameRateRanges.contains {
        $0.minFrameRate <= 30.0 + 1e-6 && $0.maxFrameRate >= 30.0 - 1e-6
    }
    if has30 {
        let d30 = CMTime(value: 1, timescale: 30)
        dev.activeVideoMinFrameDuration = d30
        dev.activeVideoMaxFrameDuration = d30
        print("  幀率：min/max frame duration 都設為 1/30 s（暗場也不降幀）")
    }
    dev.unlockForConfiguration()
} catch {
    print("  lockForConfiguration 失敗：\(error.localizedDescription)")
}

print(String(format: "觀察 %.0f 秒（現在晃晃手、調電視亮度，看亮度是否跟著變）：", seconds))
let t0 = Date()
var last = probe.snapshot()
var lastT = 0.0
while Date().timeIntervalSince(t0) < seconds {
    Thread.sleep(forTimeInterval: 0.5)
    let s = probe.snapshot()
    let t = Date().timeIntervalSince(t0)
    let fps = Double(s.frames - last.frames) / max(t - lastT, 1e-3)
    print(String(format: "  t=%4.1fs  %5.1f fps  亮度 %6.1f", t, fps, s.luma)
        + "  曝光調整中 \(dev.isAdjustingExposure ? "是" : "否")  白平衡調整中 \(dev.isAdjustingWhiteBalance ? "是" : "否")"
        + "  模式 \(name(dev.exposureMode))/\(name(dev.whiteBalanceMode))")
    last = s
    lastT = t
}

// 還原成連續自動，避免影響之後開鏡頭的 App
if (try? dev.lockForConfiguration()) != nil {
    if dev.isExposureModeSupported(.continuousAutoExposure) { dev.exposureMode = .continuousAutoExposure }
    if dev.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance) {
        dev.whiteBalanceMode = .continuousAutoWhiteBalance
    }
    if dev.isFocusModeSupported(.continuousAutoFocus) { dev.focusMode = .continuousAutoFocus }
    dev.unlockForConfiguration()
}
session.stopRunning()
print("完成（已還原成連續自動模式）。")
