// 讀遊戲畫面上的文字（繁中＋英文）：macOS Vision 的 VNRecognizeTextRequest。
// GTA6 的互動提示（「□ 破窗」「△ 複製鑰匙」「熱接線」…）是繁中，tesseract 沒有中文資料；Vision 內建、離線、M1 上一小塊 < 100 ms。
//
// 編譯：swiftc -O tools/ocr_text.swift -o tools/bin/ocr_text   （tools/ocr.py 會自動編）
// 用法：
//   tools/bin/ocr_text a.png b.jpg        每張印一行 JSON：[{"text":…, "conf":…, "box":[x0,y0,x1,y1]}, …]
//   tools/bin/ocr_text --serve            從 stdin 一行一個圖檔路徑，每個回一行 JSON（給 Python 常駐用）
//   --fast                                快速模式（不準，中文幾乎讀不到；預設 accurate）
// box 是正規化座標、左上原點（跟 OpenCV 一樣）。

import Foundation
import Vision
import CoreImage

var fast = false
var serve = false
var paths: [String] = []
for a in CommandLine.arguments.dropFirst() {
    switch a {
    case "--fast": fast = true
    case "--serve": serve = true
    default: paths.append(a)
    }
}

func recognize(_ path: String) -> String {
    let url = URL(fileURLWithPath: path)
    guard let img = CIImage(contentsOf: url) else {
        return "{\"error\":\"unreadable\"}"
    }
    let req = VNRecognizeTextRequest()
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
        let b = obs.boundingBox  // 左下原點、正規化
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
