import AVFoundation
import AppKit
import Foundation

guard CommandLine.arguments.count >= 4 else {
    fputs("Usage: swift encode_mp4.swift <frames_dir> <output_mp4> <fps>\n", stderr)
    exit(1)
}

let framesDir = URL(fileURLWithPath: CommandLine.arguments[1])
let outputURL = URL(fileURLWithPath: CommandLine.arguments[2])
let fps = Int32(CommandLine.arguments[3]) ?? 12

let fm = FileManager.default
if fm.fileExists(atPath: outputURL.path) {
    try fm.removeItem(at: outputURL)
}

let frameFiles = try fm.contentsOfDirectory(at: framesDir, includingPropertiesForKeys: nil)
    .filter { $0.pathExtension.lowercased() == "png" }
    .sorted { $0.lastPathComponent < $1.lastPathComponent }

guard let firstURL = frameFiles.first,
      let firstData = try? Data(contentsOf: firstURL),
      let firstRep = NSBitmapImageRep(data: firstData) else {
    fputs("No PNG frames found in \(framesDir.path)\n", stderr)
    exit(1)
}

let width = firstRep.pixelsWide
let height = firstRep.pixelsHigh

let writer = try AVAssetWriter(outputURL: outputURL, fileType: .mp4)
let videoSettings: [String: Any] = [
    AVVideoCodecKey: AVVideoCodecType.h264,
    AVVideoWidthKey: width,
    AVVideoHeightKey: height,
    AVVideoCompressionPropertiesKey: [
        AVVideoAverageBitRateKey: 3_000_000,
    ],
]

let input = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
input.expectsMediaDataInRealTime = false

let attrs: [String: Any] = [
    kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA),
    kCVPixelBufferWidthKey as String: width,
    kCVPixelBufferHeightKey as String: height,
]
let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: attrs)

guard writer.canAdd(input) else {
    fputs("Cannot add AVAssetWriterInput\n", stderr)
    exit(1)
}
writer.add(input)
writer.startWriting()
writer.startSession(atSourceTime: .zero)

func makePixelBuffer(from imageURL: URL, width: Int, height: Int) -> CVPixelBuffer? {
    guard let data = try? Data(contentsOf: imageURL),
          let rep = NSBitmapImageRep(data: data),
          let cgImage = rep.cgImage else {
        return nil
    }
    var buffer: CVPixelBuffer?
    let status = CVPixelBufferCreate(
        kCFAllocatorDefault,
        width,
        height,
        kCVPixelFormatType_32BGRA,
        [
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true,
        ] as CFDictionary,
        &buffer
    )
    guard status == kCVReturnSuccess, let pb = buffer else { return nil }
    CVPixelBufferLockBaseAddress(pb, [])
    defer { CVPixelBufferUnlockBaseAddress(pb, []) }

    let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
    guard let ctx = CGContext(
        data: CVPixelBufferGetBaseAddress(pb),
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: CVPixelBufferGetBytesPerRow(pb),
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: bitmapInfo
    ) else { return nil }

    ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
    return pb
}

var frameIdx: Int64 = 0
for url in frameFiles {
    while !input.isReadyForMoreMediaData {
        Thread.sleep(forTimeInterval: 0.005)
    }
    if let pb = makePixelBuffer(from: url, width: width, height: height) {
        let time = CMTime(value: frameIdx, timescale: fps)
        if !adaptor.append(pb, withPresentationTime: time) {
            fputs("Append failed at frame \(frameIdx): \(writer.error?.localizedDescription ?? "unknown")\n", stderr)
            break
        }
        frameIdx += 1
    }
}

input.markAsFinished()
let semaphore = DispatchSemaphore(value: 0)
writer.finishWriting {
    semaphore.signal()
}
semaphore.wait()

if writer.status == .completed {
    print("Encoded \(frameIdx) frames -> \(outputURL.path)")
} else {
    fputs("Failed encoding MP4: \(writer.error?.localizedDescription ?? "unknown")\n", stderr)
    exit(1)
}
