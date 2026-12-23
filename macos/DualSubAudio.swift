import AVFoundation
import Foundation
import ScreenCaptureKit

// stdout is a private pipe: ASCII sample rate + newline, then mono Float32 PCM.
private func header(_ rate: Int) {
    FileHandle.standardOutput.write(Data("\(rate)\n".utf8))
}

private func writeMono(_ buffer: AVAudioPCMBuffer) {
    guard let first = buffer.floatChannelData?[0] else { return }
    FileHandle.standardOutput.write(Data(bytes: first, count: Int(buffer.frameLength) * MemoryLayout<Float>.size))
}

private func installMicrophoneTap(_ input: AVAudioInputNode, format: AVAudioFormat) throws {
    #if compiler(>=6.4)
    if #available(macOS 27, *) {
        try input.installAudioTap(onBus: 0, bufferSize: 1024, format: format) { buffer, _ in
            buffer.withUnsafeAudioBufferList { list in
                let channel = list.pointee.mBuffers
                guard let data = channel.mData else { return }
                FileHandle.standardOutput.write(Data(bytes: data, count: buffer.frameLength * MemoryLayout<Float>.size))
            }
        }
    } else {
        input.installTap(onBus: 0, bufferSize: 1024, format: format) { buffer, _ in
            writeMono(buffer)
        }
    }
    #else
    input.installTap(onBus: 0, bufferSize: 1024, format: format) { buffer, _ in
        writeMono(buffer)
    }
    #endif
}

// Exit codes shared with mac_capture_error in app/audio_capture.py.
private func failCapture(_ error: Error) -> Never {
    switch (error as NSError).code {
    case -3801: exit(11)
    case -3804, -3805: exit(2)
    default: exit(1)
    }
}

private final class Output: NSObject, SCStreamOutput, SCStreamDelegate {
    private var sentHeader = false

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        failCapture(error)
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sample: CMSampleBuffer,
                of type: SCStreamOutputType) {
        guard type == .audio, sample.isValid, sample.numSamples > 0 else { return }
        guard let asbd = sample.formatDescription?.audioStreamBasicDescription,
              asbd.mFormatID == kAudioFormatLinearPCM,
              asbd.mFormatFlags & kAudioFormatFlagIsFloat != 0,
              asbd.mChannelsPerFrame == 1, asbd.mBitsPerChannel == 32 else { exit(3) }
        if !sentHeader {
            header(Int(asbd.mSampleRate))
            sentHeader = true
        }
        do {
            try sample.withAudioBufferList { buffers, _ in
                guard let mono = buffers.first, let data = mono.mData else { return }
                FileHandle.standardOutput.write(Data(bytes: data, count: Int(mono.mDataByteSize)))
            }
        } catch {
            exit(3)
        }
    }
}

@main
struct DualSubAudio {
    static func main() async {
        // Offline pipe check: one second of synthetic PCM and a silent tail.
        // This path never constructs a capture session or opens an input device.
        if CommandLine.arguments.last == "--test-tone" {
            guard let format = AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1),
                  let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 25600),
                  let samples = buffer.floatChannelData?[0] else { exit(3) }
            buffer.frameLength = buffer.frameCapacity
            for i in 0..<Int(buffer.frameLength) {
                samples[i] = i < 16000 ? 0.1 * sin(2 * Float.pi * 440 * Float(i) / 16000) : 0
            }
            header(16000)
            writeMono(buffer)
            return
        }
        // A closed stdin also ends capture if the parent process disappears.
        DispatchQueue.global().async {
            _ = FileHandle.standardInput.readDataToEndOfFile()
            exit(0)
        }
        do {
            switch CommandLine.arguments.last {
            case "mic":
                guard await AVCaptureDevice.requestAccess(for: .audio) else { exit(10) }
                let engine = AVAudioEngine()
                let input = engine.inputNode
                let format = input.outputFormat(forBus: 0)
                guard format.channelCount > 0, format.sampleRate > 0,
                      format.commonFormat == .pcmFormatFloat32, !format.isInterleaved else { exit(3) }
                try installMicrophoneTap(input, format: format)
                header(Int(format.sampleRate))
                try engine.start()
                while engine.isRunning { try await Task.sleep(nanoseconds: 500_000_000) }
            case "system":
                let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
                guard let display = content.displays.first else { exit(12) }
                let filter = SCContentFilter(display: display, excludingWindows: [])
                let config = SCStreamConfiguration()
                config.capturesAudio = true
                config.excludesCurrentProcessAudio = true
                config.sampleRate = 16000
                config.channelCount = 1
                config.width = 2
                config.height = 2
                config.minimumFrameInterval = CMTime(value: 1, timescale: 1)
                let output = Output()
                let stream = SCStream(filter: filter, configuration: config, delegate: output)
                try stream.addStreamOutput(output, type: .audio,
                                           sampleHandlerQueue: DispatchQueue(label: "DualSub.system"))
                try await stream.startCapture()
                while true {
                    try await Task.sleep(nanoseconds: 1_000_000_000)
                    withExtendedLifetime((stream, output)) {}
                }
            default:
                exit(1)
            }
        } catch {
            failCapture(error)
        }
    }
}
