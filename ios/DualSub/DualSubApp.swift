import AVFoundation
import SwiftUI
import Translation

@main
struct DualSubApp: App {
    var body: some Scene {
        WindowGroup { CaptionView() }
    }
}

struct CaptionView: View {
    @StateObject private var live = Listening()
    @Environment(\.scenePhase) private var phase

    var body: some View {
        NavigationStack {
            VStack(alignment: .leading, spacing: 12) {
                Picker("입력 언어", selection: $live.language) {
                    ForEach(InputLanguage.allCases) { mode in Text(mode.rawValue).tag(mode) }
                }
                .pickerStyle(.segmented)
                .disabled(live.running)
                Label(live.status, systemImage: live.running ? "waveform" : "mic.slash")
                    .font(.subheadline)
                if live.skipped > 0 {
                    Text("지연으로 이전 음성 \(live.skipped)개 건너뜀").font(.caption)
                }
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 12) {
                        ForEach(live.lines) { line in
                            VStack(alignment: .leading, spacing: 6) {
                                Text(line.speech.source == "ko" ? "한국어 → English" : "English → 한국어")
                                    .font(.caption.bold()).foregroundStyle(.secondary)
                                Text(verbatim: line.speech.text).font(.title3.bold())
                                if let translated = line.translation {
                                    Text(verbatim: translated).foregroundStyle(.teal)
                                } else {
                                    Text(line.error ?? "번역 중…").font(.callout).foregroundStyle(.secondary)
                                }
                            }
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding()
                            .background(.thinMaterial, in: RoundedRectangle(cornerRadius: 14))
                            .textSelection(.enabled)
                        }
                    }
                }
                .overlay {
                    if live.lines.isEmpty {
                        ContentUnavailableView("마이크 자막", systemImage: "captions.bubble",
                            description: Text("직접 말하거나 다른 기기의 스피커 소리를 들려주세요. 다른 앱의 내부 소리는 받지 않습니다."))
                    }
                }
                Text("기기 내 인식·번역 전용 · 언어 팩이 필요할 수 있습니다. 주변 사람의 동의를 받고 사용하세요.")
                    .font(.footnote).foregroundStyle(.secondary)
                Button {
                    if live.running { live.stop() }
                    else { Task { await live.start() } }
                } label: {
                    Label(live.running ? "정지" : "마이크 시작",
                          systemImage: live.running ? "stop.fill" : "mic.fill")
                        .frame(maxWidth: .infinity).padding(.vertical, 6)
                }
                .buttonStyle(.borderedProminent)
                .tint(live.running ? .red : .indigo)
            }
            .padding(.horizontal)
            .navigationTitle("DualSub Studio")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { Button("지우기") { live.clear() }.disabled(live.lines.isEmpty) }
            .background {
                // Stable job identity prevents a late translation from updating another line.
                if let line = live.pending {
                    TranslationJob(line: line, live: live).id(line.id)
                }
            }
        }
        .onChange(of: phase) { _, newPhase in
            if newPhase == .background, live.running { live.stop("백그라운드 전환으로 정지됨") }
        }
        .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.interruptionNotification)) { _ in
            if live.running { live.stop("오디오 중단 · 다시 시작하세요.") }
        }
        .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.routeChangeNotification)) { note in
            let reason = note.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt
            if live.running, reason == AVAudioSession.RouteChangeReason.oldDeviceUnavailable.rawValue {
                live.stop("입력 장치 연결 해제 · 다시 시작하세요.")
            }
        }
    }
}

struct TranslationJob: View {
    let line: Caption
    @ObservedObject var live: Listening

    @State private var installed = false

    nonisolated static func canTranslate(_ status: LanguageAvailability.Status) -> Bool {
        if case .installed = status { return true }
        return false
    }

    var body: some View {
        let source = Locale.Language(identifier: line.speech.source)
        let target = Locale.Language(identifier: line.speech.target)
        Group {
            if installed {
                Color.clear.translationTask(source: source, target: target) { session in
                    do {
                        let response = try await session.translate(line.speech.text)
                        guard !Task.isCancelled else { return }
                        await live.complete(line.id, text: response.targetText)
                    } catch {
                        guard !Task.isCancelled else { return }
                        await live.complete(line.id, error: "번역 실패 · 한국어와 영어 언어 팩을 확인하세요.")
                    }
                }
            } else {
                Color.clear.task {
                    let status = await LanguageAvailability().status(from: source, to: target)
                    guard !Task.isCancelled else { return }
                    guard Self.canTranslate(status) else {
                        live.complete(line.id, error: "설치된 번역 언어 팩이 필요합니다. 원문만 표시합니다.")
                        return
                    }
                    installed = true
                }
            }
        }
            .task {
                try? await Task.sleep(for: .seconds(20))
                if !Task.isCancelled { live.complete(line.id, error: "번역 시간 초과 · 언어 팩 확인 후 다시 시도하세요.") }
            }
    }
}
