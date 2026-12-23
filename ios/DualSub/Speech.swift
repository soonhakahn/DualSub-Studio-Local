import AVFoundation
import Speech
import SwiftUI

enum InputLanguage: String, CaseIterable, Identifiable {
    case automatic = "자동"
    case korean = "한 → 영"
    case english = "영 → 한"

    var id: Self { self }
    var locales: [String] {
        switch self {
        case .automatic: return ["ko-KR", "en-US"]
        case .korean: return ["ko-KR"]
        case .english: return ["en-US"]
        }
    }
}

struct Candidate {
    let locale: String
    let text: String
    let confidence: Float
    var source: String { locale == "ko-KR" ? "ko" : "en" }
    var target: String { source == "ko" ? "en" : "ko" }

    static func best(_ options: [Candidate]) -> Candidate? {
        options.filter { !$0.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
            .max { $0.confidence < $1.confidence }
    }
}

struct Caption: Identifiable {
    let id = UUID()
    let speech: Candidate
    var translation: String?
    var error: String?
    var pending: Bool { translation == nil && error == nil }
}

// Audio tap buffers belong to the engine. Only copy mono samples out of the tap.
private func microphoneTap(_ deliver: @escaping @Sendable ([Float]) -> Void) -> AVAudioNodeTapBlock {
    { buffer, _ in
        guard let channel = buffer.floatChannelData?[0] else { return }
        deliver(Array(UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength))))
    }
}

struct Utterances {
    private var samples: [Float] = []
    private var silence = 0
    private var voice = 0
    private var previous: [Float] = []

    mutating func append(_ block: [Float], rate: Int) -> [Float]? {
        let voiced = block.reduce(Float.zero) { $0 + $1 * $1 } > 0.000064 * Float(block.count)
        if voiced {
            if samples.isEmpty { samples = previous }
            silence = 0
            voice += block.count
        } else if samples.isEmpty {
            previous = block
            return nil
        } else {
            silence += block.count
        }
        samples += block
        guard samples.count >= 4 * rate || silence >= rate / 2 else { return nil }
        defer { self = Utterances() }
        return voice >= rate / 6 ? samples : nil
    }
}

@MainActor
final class Listening: ObservableObject {
    @Published var language = InputLanguage.automatic
    @Published private(set) var running = false
    @Published private(set) var status = "마이크를 시작하면 이 화면에 자막이 나타납니다."
    @Published private(set) var lines: [Caption] = []
    @Published private(set) var skipped = 0

    private let engine = AVAudioEngine()
    private var hasTap = false
    private var sessionID = UUID()
    private var chunks = Utterances()
    private var sampleRate = 0
    private var queue: [[Float]] = []
    private var recognizers: [String: SFSpeechRecognizer] = [:]
    private var recognition: SFSpeechRecognitionTask?
    private var deadline: Task<Void, Never>?
    private var attemptID = UUID()
    private var busy = false

    func start() async {
        guard !running else { return }
        let token = UUID()
        sessionID = token
        running = true
        skipped = 0
        status = "마이크와 기기 내 음성 인식 확인 중…"
        let mic = await AVAudioApplication.requestRecordPermission()
        guard sessionID == token else { return }
        guard mic else { stop("설정에서 마이크 접근을 허용하세요."); return }
        let access: SFSpeechRecognizerAuthorizationStatus = await withCheckedContinuation { continuation in
            SFSpeechRecognizer.requestAuthorization { continuation.resume(returning: $0) }
        }
        guard sessionID == token else { return }
        guard access == .authorized else { stop("설정에서 음성 인식을 허용하세요."); return }
        for code in language.locales {
            guard let recognizer = SFSpeechRecognizer(locale: Locale(identifier: code)),
                  recognizer.supportsOnDeviceRecognition, recognizer.isAvailable else {
                stop("\(code) 기기 내 인식을 사용할 수 없습니다. 지원하는 언어를 수동으로 선택하세요.")
                return
            }
            recognizers[code] = recognizer
        }
        let audio = AVAudioSession.sharedInstance()
        do {
            try audio.setCategory(.record, mode: .measurement)
            try audio.setActive(true)
            let input = engine.inputNode
            let fmt = input.outputFormat(forBus: 0)
            guard fmt.sampleRate > 0, fmt.channelCount > 0, !fmt.isInterleaved,
                  fmt.commonFormat == .pcmFormatFloat32 else {
                stop("마이크 입력 형식을 확인하세요.")
                return
            }
            sampleRate = Int(fmt.sampleRate)
            let tap = microphoneTap { [weak self] block in
                Task { @MainActor in
                    guard let self, self.sessionID == token else { return }
                    self.receive(block)
                }
            }
            input.installTap(onBus: 0, bufferSize: 1024, format: fmt, block: tap)
            hasTap = true
            engine.prepare()
            try engine.start()
            status = "듣는 중 · \(language.rawValue)"
        } catch {
            stop("마이크 시작 실패 · \(error.localizedDescription)")
        }
    }

    func stop(_ message: String = "정지됨") {
        sessionID = UUID()
        attemptID = UUID()
        running = false
        deadline?.cancel()
        recognition?.cancel()
        recognition = nil
        recognizers.removeAll()
        if hasTap {
            engine.stop()
            engine.inputNode.removeTap(onBus: 0)
            hasTap = false
        }
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        chunks = Utterances()
        queue.removeAll()
        busy = false
        for index in lines.indices where lines[index].pending { lines[index].error = "번역 중단" }
        status = message
    }

    func clear() { lines.removeAll() }

    private func receive(_ block: [Float]) {
        guard let samples = chunks.append(block, rate: sampleRate) else { return }
        if queue.count >= 2 {
            queue.removeFirst()
            skipped += 1
        }
        queue.append(samples)
        next()
    }

    private func next() {
        guard running, !busy, !queue.isEmpty else { return }
        busy = true
        let samples = queue.removeFirst()
        guard let format = AVAudioFormat(standardFormatWithSampleRate: Double(sampleRate), channels: 1),
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(samples.count)),
              let destination = buffer.floatChannelData?[0] else {
            stop("음성 버퍼를 만들 수 없습니다.")
            return
        }
        buffer.frameLength = buffer.frameCapacity
        samples.withUnsafeBufferPointer { destination.update(from: $0.baseAddress!, count: $0.count) }
        recognize(buffer, remaining: language.locales[...], candidates: [])
    }

    // Replay each short utterance sequentially, never run two recognizers concurrently.
    private func recognize(_ buffer: AVAudioPCMBuffer, remaining: ArraySlice<String>, candidates: [Candidate]) {
        guard let code = remaining.first else {
            if let best = Candidate.best(candidates) {
                lines.insert(Caption(speech: best), at: 0)
                lines = Array(lines.prefix(40))
                status = "듣는 중 · \(language.rawValue)"
            } else {
                status = "인식 실패 또는 시간 초과 · 마이크와 언어 설정을 확인하세요."
            }
            busy = false
            next()
            return
        }
        guard let recognizer = recognizers[code], recognizer.supportsOnDeviceRecognition,
              recognizer.isAvailable else {
            stop("\(code) 기기 내 인식 중단 · 잠시 후 다시 시작하세요.")
            return
        }
        let request = SFSpeechAudioBufferRecognitionRequest()
        request.requiresOnDeviceRecognition = true
        request.shouldReportPartialResults = false
        let attempt = UUID()
        attemptID = attempt
        let finish: @MainActor (Candidate?) -> Void = { [weak self] result in
            guard let self, self.attemptID == attempt else { return }
            self.attemptID = UUID()
            self.deadline?.cancel()
            self.recognition?.cancel()
            self.recognition = nil
            self.recognize(buffer, remaining: remaining.dropFirst(),
                           candidates: candidates + [result].compactMap { $0 })
        }
        deadline = Task {
            try? await Task.sleep(for: .seconds(5))
            if !Task.isCancelled { finish(nil) }
        }
        recognition = recognizer.recognitionTask(with: request) { result, error in
            guard result?.isFinal == true || error != nil else { return }
            let candidate = result.map { response -> Candidate in
                let transcript = response.bestTranscription
                let scores = transcript.segments.map(\.confidence)
                return Candidate(locale: code, text: transcript.formattedString,
                                 confidence: scores.reduce(0, +) / Float(max(scores.count, 1)))
            }
            Task { @MainActor in finish(candidate) }
        }
        request.append(buffer)
        request.endAudio()
    }

    var pending: Caption? { lines.last(where: { $0.pending }) }

    func complete(_ id: UUID, text: String? = nil, error: String? = nil) {
        guard let index = lines.firstIndex(where: { $0.id == id }), lines[index].pending else { return }
        lines[index].translation = text
        lines[index].error = error
    }
}
