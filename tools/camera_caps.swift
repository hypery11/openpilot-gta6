// camera_caps.swift — lists AVCaptureDevices, each format and frame-rate range, and which
// exposure/white-balance/focus modes (locked, continuousAuto…) macOS supports.
//
// Usage (from the project root):
//   swift tools/camera_caps.swift                              # list only; does not open the camera or need camera permission
//   swift tools/camera_caps.swift --try-lock                   # opens the camera, tries to lock exposure/white balance/focus and watches for 5 seconds
//   swift tools/camera_caps.swift --try-lock --device FaceTime --seconds 10
//
// The "OpenCV index" is the index used by OpenCV's AVFoundation backend (devicesWithMediaType(video) + (muxed),
// sorted by uniqueID), for opgta6.sources.camera.CameraSource(index) or --device.
// --try-lock needs camera permission: the first run shows a permission prompt, and the permission belongs to the terminal app running it.
// macOS has no manual exposure (shutter/ISO) API; only the .locked mode can be tried here. After locking, wave a hand or change the TV brightness
// and watch whether the "luma" column still changes to confirm it is really locked.

import AVFoundation
import CoreMedia
import Foundation

// MARK: - Arguments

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
        print("usage: swift tools/camera_caps.swift [--try-lock] [--device NAME_OR_OPENCV_INDEX] [--seconds N]")
        exit(0)
    default:
        print("unknown argument: \(a) (see --help)")
        exit(2)
    }
    argIndex += 1
}

// MARK: - Helpers

func fourCC(_ code: UInt32) -> String {
    let bytes = [24, 16, 8, 0].map { UInt8((code >> UInt32($0)) & 0xFF) }
    if bytes.allSatisfy({ $0 >= 32 && $0 < 127 }), let s = String(bytes: bytes, encoding: .ascii) {
        return "'\(s)'"
    }
    return String(format: "0x%08X", code)
}

func durationText(_ t: CMTime) -> String {
    let s = CMTimeGetSeconds(t)
    guard t.isValid, s.isFinite, s > 0 else { return "(not set)" }
    return String(format: "%.4f s (%.2f fps)", s, 1.0 / s)
}

func yesNo(_ b: Bool) -> String { b ? "yes" : "no" }

/// Pad with spaces to a terminal display width (full-width CJK characters count as 2 cells).
func pad(_ s: String, _ n: Int) -> String {
    let width = s.unicodeScalars.reduce(0) { $0 + ($1.value >= 0x1100 ? 2 : 1) }
    return width >= n ? s : s + String(repeating: " ", count: n - width)
}

func authText(_ s: AVAuthorizationStatus) -> String {
    switch s {
    case .authorized: return "authorized"
    case .denied: return "denied → System Settings → Privacy & Security → Camera, allow your terminal app"
    case .restricted: return "restricted"
    case .notDetermined: return "notDetermined: the system will ask the first time the camera opens"
    @unknown default: return "unknown (\(s.rawValue))"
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

// Reads no global variables, so it compiles in both Swift 5 and Swift 6 language modes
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

/// Old API devicesWithMediaType: (the one OpenCV uses). Called through the ObjC runtime to avoid the deprecation warning.
func legacyDevices(_ mediaType: AVMediaType) -> [AVCaptureDevice] {
    let cls: AnyObject = AVCaptureDevice.self
    let sel = NSSelectorFromString("devicesWithMediaType:")
    guard cls.responds(to: sel), let r = cls.perform(sel, with: mediaType.rawValue) else { return [] }
    return (r.takeUnretainedValue() as? [AVCaptureDevice]) ?? []
}

/// Read an AVCaptureDevice class property (Control Center video effects); returns nil if this macOS lacks it. Uses KVC so older SDKs compile too.
func classFlag(_ key: String) -> Bool? {
    let cls: AnyObject = AVCaptureDevice.self
    let isKey = "is" + key.prefix(1).uppercased() + key.dropFirst()
    guard cls.responds(to: NSSelectorFromString(key)) || cls.responds(to: NSSelectorFromString(isKey)) else {
        return nil
    }
    return cls.value(forKey: key) as? Bool
}

// MARK: - List devices

print("macOS \(ProcessInfo.processInfo.operatingSystemVersionString)")
print("camera permission: \(authText(AVCaptureDevice.authorizationStatus(for: .video)))")

print("\nsystem video effects (Control Center → Video Effects; turn them all off when filming the TV):")
let effects: [(String, String)] = [
    ("centerStageEnabled", "Center Stage"), ("portraitEffectEnabled", "Portrait"),
    ("studioLightEnabled", "Studio Light"), ("reactionEffectsEnabled", "Reactions"),
    ("backgroundReplacementEnabled", "Background"), ("edgeLightEnabled", "Edge Light"),
]
for (key, label) in effects {
    if let on = classFlag(key) {
        print("  \(pad(label, 26)) \(on ? "on (turn it off)" : "off")")
    } else {
        print("  \(pad(label, 26)) (not on this macOS)")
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
    print("\n(no video capture devices found)")
    if tryLock { print("No device to try locking.") }
    exit(0)
}

print("\nfound \(all.count) video devices:")
for d in all {
    let cv = openCVOrder.firstIndex { $0.uniqueID == d.uniqueID }
    let tag = cv.map { "OpenCV index \($0)" } ?? "not visible to OpenCV"
    print("\n[\(tag)] \(d.localizedName)")
    print("  uniqueID: \(d.uniqueID)")
    print("  modelID: \(d.modelID)    manufacturer: \(d.manufacturer)")
    print("  type: \(d.deviceType.rawValue)    transport: \(fourCC(UInt32(bitPattern: d.transportType)))")
    print("  connected: \(d.isConnected ? "yes" : "no")    in use by another app: \(d.isInUseByAnotherApplication ? "yes" : "no")")
    let active = d.activeFormat
    print("  formats (\(d.formats.count)):")
    for (i, f) in d.formats.enumerated() {
        let dims = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
        let sub = CMFormatDescriptionGetMediaSubType(f.formatDescription)
        let ranges = f.videoSupportedFrameRateRanges.map {
            String(format: "%.2f–%.2f", $0.minFrameRate, $0.maxFrameRate)
        }.joined(separator: ", ")
        let mark = f == active ? "  ← active" : ""
        print("    #\(pad(String(i), 2)) \(pad("\(dims.width)x\(dims.height)", 10)) \(fourCC(sub))  fps \(ranges)\(mark)")
    }
    print("  active frame duration: min \(durationText(d.activeVideoMinFrameDuration))    max \(durationText(d.activeVideoMaxFrameDuration))")
    print("  exposure modes: " + exposureModes.map { "\($0.1) \(yesNo(d.isExposureModeSupported($0.0)))" }.joined(separator: ", ")
        + "; active \(name(d.exposureMode)), adjusting: \(d.isAdjustingExposure ? "yes" : "no")")
    print("  white balance modes: " + whiteBalanceModes.map { "\($0.1) \(yesNo(d.isWhiteBalanceModeSupported($0.0)))" }.joined(separator: ", ")
        + "; active \(name(d.whiteBalanceMode)), adjusting: \(d.isAdjustingWhiteBalance ? "yes" : "no")")
    print("  focus modes: " + focusModes.map { "\($0.1) \(yesNo(d.isFocusModeSupported($0.0)))" }.joined(separator: ", ")
        + "; active \(name(d.focusMode)), adjusting: \(d.isAdjustingFocus ? "yes" : "no")")
    print("  exposure point of interest: \(yesNo(d.isExposurePointOfInterestSupported))    focus point: \(yesNo(d.isFocusPointOfInterestSupported))")
    print("  (macOS has no manual shutter/ISO: setExposureModeCustom, exposureDuration and ISO are iOS-only)")
}

guard tryLock else { exit(0) }

// MARK: - Try locking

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
        while y < 3 * h / 4 {  // mean luma of the central half, sampled every 8 pixels (BGRA)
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
        print("\nwaiting for camera permission: click \"Allow\" in the system prompt…")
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
    print("\nno camera permission, cannot try locking. Allow your terminal app under \"System Settings → Privacy & Security → Camera\", or run tccutil reset Camera.")
    exit(1)
}
guard let dev = pickDevice(deviceQuery, ordered: openCVOrder, all: all) else {
    print("\n--device not found: \(deviceQuery ?? "")")
    exit(2)
}

print("\n=== try locking: \(dev.localizedName) ===")
let session = AVCaptureSession()
guard let input = try? AVCaptureDeviceInput(device: dev), session.canAddInput(input) else {
    print("cannot create AVCaptureDeviceInput (in use by another app?)")
    exit(1)
}
session.addInput(input)
let output = AVCaptureVideoDataOutput()
output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA)]
output.alwaysDiscardsLateVideoFrames = true
let probe = Probe()
output.setSampleBufferDelegate(probe, queue: DispatchQueue(label: "opgta6.camera_caps.frames"))
guard session.canAddOutput(output) else {
    print("cannot add AVCaptureVideoDataOutput")
    exit(1)
}
session.addOutput(output)
session.startRunning()
Thread.sleep(forTimeInterval: 1.5)  // let auto exposure settle first
let before = probe.snapshot()
print(String(format: "before locking: %d frames, central mean luma %.1f", before.frames, before.luma))

do {
    try dev.lockForConfiguration()
    if dev.isExposureModeSupported(.locked) {
        dev.exposureMode = .locked
        print("  exposure: set to locked → reads back \(name(dev.exposureMode))")
    } else {
        print("  exposure: locked not supported")
    }
    if dev.isWhiteBalanceModeSupported(.locked) {
        dev.whiteBalanceMode = .locked
        print("  white balance: set to locked → reads back \(name(dev.whiteBalanceMode))")
    } else {
        print("  white balance: locked not supported")
    }
    if dev.isFocusModeSupported(.locked) {
        dev.focusMode = .locked
        print("  focus: set to locked → reads back \(name(dev.focusMode))")
    } else {
        print("  focus: locked not supported")
    }
    let has30 = dev.activeFormat.videoSupportedFrameRateRanges.contains {
        $0.minFrameRate <= 30.0 + 1e-6 && $0.maxFrameRate >= 30.0 - 1e-6
    }
    if has30 {
        let d30 = CMTime(value: 1, timescale: 30)
        dev.activeVideoMinFrameDuration = d30
        dev.activeVideoMaxFrameDuration = d30
        print("  frame rate: min/max frame duration both set to 1/30 s (no frame-rate drop in dark scenes)")
    }
    dev.unlockForConfiguration()
} catch {
    print("  lockForConfiguration failed: \(error.localizedDescription)")
}

print(String(format: "watching for %.0f seconds (wave a hand or change the TV brightness now and see whether luma follows):", seconds))
let t0 = Date()
var last = probe.snapshot()
var lastT = 0.0
while Date().timeIntervalSince(t0) < seconds {
    Thread.sleep(forTimeInterval: 0.5)
    let s = probe.snapshot()
    let t = Date().timeIntervalSince(t0)
    let fps = Double(s.frames - last.frames) / max(t - lastT, 1e-3)
    print(String(format: "  t=%4.1fs  %5.1f fps  luma %6.1f", t, fps, s.luma)
        + "  exposure adjusting \(dev.isAdjustingExposure ? "yes" : "no")  white balance adjusting \(dev.isAdjustingWhiteBalance ? "yes" : "no")"
        + "  mode \(name(dev.exposureMode))/\(name(dev.whiteBalanceMode))")
    last = s
    lastT = t
}

// Restore continuous auto so apps that open the camera later are not affected
if (try? dev.lockForConfiguration()) != nil {
    if dev.isExposureModeSupported(.continuousAutoExposure) { dev.exposureMode = .continuousAutoExposure }
    if dev.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance) {
        dev.whiteBalanceMode = .continuousAutoWhiteBalance
    }
    if dev.isFocusModeSupported(.continuousAutoFocus) { dev.focusMode = .continuousAutoFocus }
    dev.unlockForConfiguration()
}
session.stopRunning()
print("done (restored continuous auto modes).")
