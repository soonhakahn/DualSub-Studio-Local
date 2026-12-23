"""Explicit local check. Fixed synthetic lines only. No capture, history or Whisper."""
import re
from app.config import AppConfig, ENGINE_OLLAMA
from app.pipeline import SubtitlePipeline
from app.translator import TranslationService


def run():
    cfg = AppConfig()
    svc = TranslationService(cfg, translation_consent=ENGINE_OLLAMA, timeout=20)
    pipe = SubtitlePipeline(cfg, svc)
    for source, line, expected in [
        ("ko", "기차는 오후 세 시에 출발합니다.", r"(?i)train"),
        ("en", "The train leaves at three in the afternoon.", "기차|열차"),
    ]:
        row = pipe._emit_subtitle(line, source_lang=source)
        translated = row["translation"]
        if (row["original"] != line or not re.search(expected, translated)
                or row["target_lang"] != ("ko" if source == "en" else "en")):
            raise SystemExit(f"Check failed: {row.get('error') or translated}")
        print(f"{source} → {row['target_lang']} ({row['latency']:.2f}s) {line} → {translated}")


if __name__ == "__main__":
    run()
