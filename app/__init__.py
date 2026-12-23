"""DualSub Studio — Windows·macOS용 실시간 한영 동시 번역 자막 & 문장별 학습 앱."""

import os

__version__ = "1.1.0"
APP_NAME = "DualSub Studio"

# This desktop build uses only preinstalled speech models.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
