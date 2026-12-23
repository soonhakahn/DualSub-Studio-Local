import XCTest
import Translation
@testable import DualSub

final class SpeechTests: XCTestCase {
    func testOnlyInstalledLanguagePairsCanTranslate() {
        XCTAssertTrue(TranslationJob.canTranslate(.installed))
        XCTAssertFalse(TranslationJob.canTranslate(.supported))
        XCTAssertFalse(TranslationJob.canTranslate(.unsupported))
    }

    func testManualAndAutomatic() {
        XCTAssertEqual(InputLanguage.korean.locales, ["ko-KR"])
        XCTAssertEqual(InputLanguage.english.locales, ["en-US"])
        XCTAssertEqual(InputLanguage.automatic.locales.count, 2)
        let ko = Candidate(locale: "ko-KR", text: "내일 봐요", confidence: 0.91)
        let en = Candidate(locale: "en-US", text: "Hello", confidence: 0.42)
        XCTAssertEqual(Candidate.best([en, ko])?.target, "en")
        XCTAssertEqual(Candidate.best([en])?.target, "ko")
        XCTAssertNil(Candidate.best([]))
    }

    func testSilenceAndContinuousSpeech() {
        var chunks = Utterances()
        let quiet = [Float](repeating: 0, count: 500)
        let voice = [Float](repeating: 0.1, count: 500)
        XCTAssertNil(chunks.append(quiet, rate: 1000))
        XCTAssertNil(chunks.append(voice, rate: 1000))
        XCTAssertNotNil(chunks.append(quiet, rate: 1000))
        for _ in 0..<7 { XCTAssertNil(chunks.append(voice, rate: 1000)) }
        XCTAssertEqual(chunks.append(voice, rate: 1000)?.count, 4000)
    }
}
