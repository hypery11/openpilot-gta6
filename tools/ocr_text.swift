// Read text on the game screen (Traditional Chinese + English): macOS Vision's VNRecognizeTextRequest.
// GTA6's interaction prompts ("□ break window", "△ copy key", "hotwire"…) are in Traditional Chinese, and tesseract has no Chinese data; Vision is built in, offline, and takes < 100 ms per small crop on an M1.
//
// Build: swiftc -O tools/ocr_text.swift -o tools/bin/ocr_text   (tools/ocr.py builds it automatically)
// Usage:
//   tools/bin/ocr_text a.png b.jpg        prints one JSON line per image: [{"text":…, "conf":…, "box":[x0,y0,x1,y1]}, …]
//   tools/bin/ocr_text --serve            reads one image path per line from stdin and answers each with one JSON line (for a long-running Python process)
//   --revision2                           the older recognition model; works when macOS cannot load the current one (see tools/ocr.py)
//   --fast                                fast mode (inaccurate, reads almost no Chinese; default is accurate)
// box is in normalized coordinates with a top-left origin (same as OpenCV).

import Foundation
import Vision
import CoreImage

var fast = false
var serve = false
var revision2 = false
var paths: [String] = []
for a in CommandLine.arguments.dropFirst() {
    switch a {
    case "--fast": fast = true
    case "--serve": serve = true
    case "--revision2": revision2 = true
    default: paths.append(a)
    }
}

func recognize(_ path: String) -> String {
    let url = URL(fileURLWithPath: path)
    guard let img = CIImage(contentsOf: url) else {
        return "{\"error\":\"unreadable\"}"
    }
    let req = VNRecognizeTextRequest()
    if revision2 { req.revision = VNRecognizeTextRequestRevision2 }
    req.recognitionLevel = fast ? .fast : .accurate
    req.recognitionLanguages = ["zh-Hant", "en-US"]
    req.usesLanguageCorrection = true
    req.minimumTextHeight = 0.0
    let handler = VNImageRequestHandler(ciImage: img, options: [:])
    do {
        try handler.perform([req])
    } catch {
        return "{\"error\":\"\(error.localizedDescription)\"}"
    }
    var out: [[String: Any]] = []
    for obs in req.results ?? [] {
        guard let cand = obs.topCandidates(1).first else { continue }
        let b = obs.boundingBox  // bottom-left origin, normalized
        out.append([
            "text": cand.string,
            "conf": Double(cand.confidence),
            "box": [Double(b.minX), Double(1.0 - b.maxY), Double(b.maxX), Double(1.0 - b.minY)],
        ])
    }
    guard let data = try? JSONSerialization.data(withJSONObject: out, options: []),
          let s = String(data: data, encoding: .utf8) else {
        return "[]"
    }
    return s
}

setvbuf(stdout, nil, _IOLBF, 0)
if serve {
    while let line = readLine() {
        let p = line.trimmingCharacters(in: .whitespacesAndNewlines)
        if p.isEmpty { continue }
        print(recognize(p))
    }
} else {
    for p in paths {
        print(recognize(p))
    }
}
