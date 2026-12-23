"""학습장 로컬 SQLite 저장소 (app_home 아래 study.db).

테이블
  - sentences : 저장한 문장 (영어·한국어·출처·상태·메모·분석 결과 JSON·복습 횟수)
  - vocab     : 단어·표현 카드 (뜻·품사·뉘앙스·예문·링크·상태·복습 횟수)
  - settings  : 간단한 앱 상태(key/value)

상태 값은 'learning'(학습중) / 'done'(완료) 두 가지다.
모든 메서드는 스레드 안전을 위해 내부 Lock 으로 보호된다 (백그라운드 분석 스레드가 함께 씀).
"""
from __future__ import annotations

import csv
import json
import re
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .config import db_path

STATUS_LEARNING = "learning"
STATUS_DONE = "done"
VALID_STATUS = (STATUS_LEARNING, STATUS_DONE)

SCHEMA = """
CREATE TABLE IF NOT EXISTS sentences (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    english TEXT NOT NULL,
    english_norm TEXT NOT NULL UNIQUE,
    korean TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'learning',
    note TEXT NOT NULL DEFAULT '',
    analysis_json TEXT NOT NULL DEFAULT '',
    analysis_backend TEXT NOT NULL DEFAULT '',
    difficulty TEXT NOT NULL DEFAULT '',
    review_count INTEGER NOT NULL DEFAULT 0,
    last_reviewed_at TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS vocab (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    term TEXT NOT NULL,
    term_norm TEXT NOT NULL UNIQUE,
    sentence_id INTEGER,
    source_sentence_en TEXT NOT NULL DEFAULT '',
    meaning_ko TEXT NOT NULL DEFAULT '',
    part_of_speech TEXT NOT NULL DEFAULT '',
    nuance_ko TEXT NOT NULL DEFAULT '',
    example_en TEXT NOT NULL DEFAULT '',
    example_ko TEXT NOT NULL DEFAULT '',
    link TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'learning',
    review_count INTEGER NOT NULL DEFAULT 0,
    last_reviewed_at TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(sentence_id) REFERENCES sentences(id) ON DELETE SET NULL
);
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sentences_status ON sentences(status);
CREATE INDEX IF NOT EXISTS idx_vocab_status ON vocab(status);
CREATE INDEX IF NOT EXISTS idx_vocab_sentence ON vocab(sentence_id);
"""

_SENTENCE_FIELDS = {"korean", "source", "note", "status"}
_VOCAB_FIELDS = {"meaning_ko", "part_of_speech", "nuance_ko", "example_en", "example_ko",
                 "link", "status", "source_sentence_en"}


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def normalize_english(text: str) -> str:
    """중복 판별용 정규화: 소문자, 문장부호 제거, 공백 정리."""
    s = (text or "").lower()
    s = re.sub(r"[^0-9a-z가-힣\s']", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def normalize_term(text: str) -> str:
    return normalize_english(text)


def _like_escape(q: str) -> str:
    return q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _row_to_dict(row: Optional[sqlite3.Row]) -> Optional[Dict[str, Any]]:
    if row is None:
        return None
    return {k: row[k] for k in row.keys()}


class StudyStore:
    def __init__(self, path: Optional[Path] = None, check_same_thread: bool = False):
        self.path = Path(path) if path else db_path()
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=check_same_thread)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            if str(self.path) != ":memory:":
                try:
                    self._conn.execute("PRAGMA journal_mode = WAL")
                except sqlite3.DatabaseError:
                    pass
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    # ------------------------------------------------------------------ 기본
    def close(self) -> None:
        with self._lock:
            try:
                self._conn.commit()
                self._conn.close()
            except Exception:
                pass

    def __enter__(self) -> "StudyStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------------ 문장
    def add_sentence(self, english: str, korean: str = "", source: str = "",
                     status: str = STATUS_LEARNING) -> Tuple[int, bool]:
        """문장을 저장한다. 같은 문장(정규화 기준)이 있으면 기존 id 와 created=False 를 돌려준다."""
        english = (english or "").strip()
        if not english:
            raise ValueError("빈 문장은 저장할 수 없습니다.")
        if status not in VALID_STATUS:
            status = STATUS_LEARNING
        norm = normalize_english(english)
        if not norm:
            raise ValueError("문장에 저장할 글자가 없습니다.")
        with self._lock:
            row = self._conn.execute(
                "SELECT id, korean FROM sentences WHERE english_norm = ?", (norm,)
            ).fetchone()
            if row is not None:
                # 기존 항목의 빈 한국어 번역은 새 번역으로 채워 준다.
                if korean and not (row["korean"] or "").strip():
                    self._conn.execute(
                        "UPDATE sentences SET korean = ? WHERE id = ?", (korean.strip(), row["id"])
                    )
                    self._conn.commit()
                return int(row["id"]), False
            cur = self._conn.execute(
                "INSERT INTO sentences (english, english_norm, korean, source, status, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (english, norm, (korean or "").strip(), (source or "").strip(), status, _now()),
            )
            self._conn.commit()
            return int(cur.lastrowid), True

    def _decorate_sentence(self, row: sqlite3.Row) -> Dict[str, Any]:
        d = _row_to_dict(row) or {}
        raw = d.pop("analysis_json", "") or ""
        analysis = None
        if raw:
            try:
                analysis = json.loads(raw)
                if not isinstance(analysis, dict):
                    analysis = None
            except Exception:
                analysis = None
        d["analysis"] = analysis
        d["vocab"] = self._list_vocab_nolock(sentence_id=d["id"])
        return d

    def get_sentence(self, sentence_id: int) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM sentences WHERE id = ?", (int(sentence_id),)).fetchone()
            if row is None:
                return None
            return self._decorate_sentence(row)

    def list_sentences(self, query: str = "", status: str = "all", limit: int = 300) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM sentences WHERE 1=1"
        params: List[Any] = []
        if status in VALID_STATUS:
            sql += " AND status = ?"
            params.append(status)
        q = (query or "").strip()
        if q:
            like = f"%{_like_escape(q)}%"
            sql += (" AND (english LIKE ? ESCAPE '\\' OR korean LIKE ? ESCAPE '\\'"
                    " OR note LIKE ? ESCAPE '\\' OR analysis_json LIKE ? ESCAPE '\\')")
            params.extend([like, like, like, like])
        sql += " ORDER BY created_at DESC, id DESC LIMIT ?"
        params.append(max(1, int(limit)))
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [self._decorate_sentence(r) for r in rows]

    def update_sentence(self, sentence_id: int, **fields: Any) -> bool:
        updates = {k: v for k, v in fields.items() if k in _SENTENCE_FIELDS}
        if "status" in updates and updates["status"] not in VALID_STATUS:
            raise ValueError(f"잘못된 상태 값: {updates['status']}")
        if not updates:
            return False
        sets = ", ".join(f"{k} = ?" for k in updates)
        vals = list(updates.values()) + [int(sentence_id)]
        with self._lock:
            cur = self._conn.execute(f"UPDATE sentences SET {sets} WHERE id = ?", vals)
            self._conn.commit()
            return cur.rowcount > 0

    def set_sentence_status(self, sentence_id: int, status: str) -> bool:
        return self.update_sentence(sentence_id, status=status)

    def toggle_sentence_status(self, sentence_id: int) -> Optional[str]:
        with self._lock:
            row = self._conn.execute("SELECT status FROM sentences WHERE id = ?", (int(sentence_id),)).fetchone()
            if row is None:
                return None
            new = STATUS_DONE if row["status"] == STATUS_LEARNING else STATUS_LEARNING
            self.update_sentence(sentence_id, status=new)
            return new

    def delete_sentence(self, sentence_id: int) -> bool:
        """문장을 삭제한다. 연결된 단어 카드는 남기되 source_sentence_en 만 유지한다(FK SET NULL)."""
        with self._lock:
            cur = self._conn.execute("DELETE FROM sentences WHERE id = ?", (int(sentence_id),))
            self._conn.commit()
            return cur.rowcount > 0

    def save_analysis(self, sentence_id: int, analysis: Dict[str, Any]) -> bool:
        """분석 결과를 문장에 저장한다."""
        backend = str(analysis.get("backend", "")) if isinstance(analysis, dict) else ""
        difficulty = str(analysis.get("difficulty", "")) if isinstance(analysis, dict) else ""
        payload = json.dumps(analysis, ensure_ascii=False)
        with self._lock:
            cur = self._conn.execute(
                "UPDATE sentences SET analysis_json = ?, analysis_backend = ?, difficulty = ? WHERE id = ?",
                (payload, backend, difficulty, int(sentence_id)),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def save_vocab_items(self, sentence_id: Optional[int], sentence_en: str,
                         items: Iterable[Dict[str, Any]]) -> List[int]:
        """분석 결과의 vocab 목록을 단어장에 저장(중복은 갱신)하고 id 목록을 돌려준다."""
        ids: List[int] = []
        for item in items or []:
            term = str(item.get("term", "")).strip()
            if not term:
                continue
            vid, _created = self.add_vocab(
                term=term,
                meaning_ko=str(item.get("meaning_ko", "")),
                part_of_speech=str(item.get("part_of_speech", "")),
                nuance_ko=str(item.get("nuance_ko", "")),
                example_en=str(item.get("example_en", "")),
                example_ko=str(item.get("example_ko", "")),
                link=str(item.get("link", "")),
                sentence_id=sentence_id,
                source_sentence_en=sentence_en,
            )
            ids.append(vid)
        return ids

    # ------------------------------------------------------------------ 단어·표현
    def _list_vocab_nolock(self, query: str = "", status: str = "all",
                           sentence_id: Optional[int] = None, limit: int = 500) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM vocab WHERE 1=1"
        params: List[Any] = []
        if status in VALID_STATUS:
            sql += " AND status = ?"
            params.append(status)
        if sentence_id is not None:
            sql += " AND sentence_id = ?"
            params.append(int(sentence_id))
        q = (query or "").strip()
        if q:
            like = f"%{_like_escape(q)}%"
            sql += (" AND (term LIKE ? ESCAPE '\\' OR meaning_ko LIKE ? ESCAPE '\\'"
                    " OR nuance_ko LIKE ? ESCAPE '\\' OR source_sentence_en LIKE ? ESCAPE '\\'"
                    " OR example_en LIKE ? ESCAPE '\\')")
            params.extend([like, like, like, like, like])
        sql += " ORDER BY created_at DESC, id DESC LIMIT ?"
        params.append(max(1, int(limit)))
        rows = self._conn.execute(sql, params).fetchall()
        return [_row_to_dict(r) for r in rows]

    def add_vocab(self, term: str, meaning_ko: str = "", part_of_speech: str = "",
                  nuance_ko: str = "", example_en: str = "", example_ko: str = "",
                  link: str = "", sentence_id: Optional[int] = None,
                  source_sentence_en: str = "", status: str = STATUS_LEARNING) -> Tuple[int, bool]:
        term = (term or "").strip()
        if not term:
            raise ValueError("빈 단어는 저장할 수 없습니다.")
        if status not in VALID_STATUS:
            status = STATUS_LEARNING
        norm = normalize_term(term)
        with self._lock:
            row = self._conn.execute("SELECT * FROM vocab WHERE term_norm = ?", (norm,)).fetchone()
            if row is not None:
                # 빈 칸만 새 정보로 채운다 (사용자가 직접 고친 내용은 덮어쓰지 않음).
                fills = {}
                for k, v in (
                    ("meaning_ko", meaning_ko), ("part_of_speech", part_of_speech),
                    ("nuance_ko", nuance_ko), ("example_en", example_en),
                    ("example_ko", example_ko), ("link", link),
                    ("source_sentence_en", source_sentence_en),
                ):
                    v = (v or "").strip()
                    if v and not (row[k] or "").strip():
                        fills[k] = v
                if sentence_id is not None and row["sentence_id"] is None:
                    fills["sentence_id"] = int(sentence_id)
                if fills:
                    sets = ", ".join(f"{k} = ?" for k in fills)
                    self._conn.execute(f"UPDATE vocab SET {sets} WHERE id = ?",
                                       list(fills.values()) + [row["id"]])
                    self._conn.commit()
                return int(row["id"]), False
            cur = self._conn.execute(
                "INSERT INTO vocab (term, term_norm, sentence_id, source_sentence_en, meaning_ko,"
                " part_of_speech, nuance_ko, example_en, example_ko, link, status, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (term, norm, int(sentence_id) if sentence_id is not None else None,
                 (source_sentence_en or "").strip(), (meaning_ko or "").strip(),
                 (part_of_speech or "").strip(), (nuance_ko or "").strip(),
                 (example_en or "").strip(), (example_ko or "").strip(), (link or "").strip(),
                 status, _now()),
            )
            self._conn.commit()
            return int(cur.lastrowid), True

    def get_vocab(self, vocab_id: int) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM vocab WHERE id = ?", (int(vocab_id),)).fetchone()
            return _row_to_dict(row)

    def list_vocab(self, query: str = "", status: str = "all", sentence_id: Optional[int] = None,
                   limit: int = 500) -> List[Dict[str, Any]]:
        with self._lock:
            return self._list_vocab_nolock(query, status, sentence_id, limit)

    def update_vocab(self, vocab_id: int, **fields: Any) -> bool:
        updates = {k: v for k, v in fields.items() if k in _VOCAB_FIELDS}
        if "status" in updates and updates["status"] not in VALID_STATUS:
            raise ValueError(f"잘못된 상태 값: {updates['status']}")
        if not updates:
            return False
        sets = ", ".join(f"{k} = ?" for k in updates)
        vals = list(updates.values()) + [int(vocab_id)]
        with self._lock:
            cur = self._conn.execute(f"UPDATE vocab SET {sets} WHERE id = ?", vals)
            self._conn.commit()
            return cur.rowcount > 0

    def delete_vocab(self, vocab_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM vocab WHERE id = ?", (int(vocab_id),))
            self._conn.commit()
            return cur.rowcount > 0

    # ------------------------------------------------------------------ 복습
    def record_review(self, kind: str, item_id: int, known: bool) -> Optional[Dict[str, Any]]:
        """플래시카드 복습 결과 반영. known=True → 완료, False → 학습중 유지 + 복습 횟수 증가."""
        if kind not in ("sentence", "vocab"):
            raise ValueError("kind 는 'sentence' 또는 'vocab' 이어야 합니다.")
        table = "sentences" if kind == "sentence" else "vocab"
        new_status = STATUS_DONE if known else STATUS_LEARNING
        with self._lock:
            cur = self._conn.execute(
                f"UPDATE {table} SET review_count = review_count + 1, last_reviewed_at = ?,"
                " status = ? WHERE id = ?",
                (_now(), new_status, int(item_id)),
            )
            self._conn.commit()
            if cur.rowcount == 0:
                return None
            row = self._conn.execute(f"SELECT * FROM {table} WHERE id = ?", (int(item_id),)).fetchone()
            if table == "sentences":
                return self._decorate_sentence(row)
            return _row_to_dict(row)

    def quiz_cards(self, kind: str = "all", limit: int = 60, shuffle: bool = True,
                   include_done: bool = True) -> List[Dict[str, Any]]:
        """복습 퀴즈 카드 목록. 학습중 → 복습 횟수 적은 순 우선, 같은 조건이면 무작위."""
        cards: List[Dict[str, Any]] = []
        with self._lock:
            if kind in ("all", "sentence"):
                sql = "SELECT * FROM sentences"
                if not include_done:
                    sql += " WHERE status = 'learning'"
                sql += " ORDER BY CASE WHEN status = 'learning' THEN 0 ELSE 1 END, review_count ASC"
                if shuffle:
                    sql += ", RANDOM()"
                else:
                    sql += ", id ASC"
                sql += " LIMIT ?"
                for r in self._conn.execute(sql, (int(limit),)).fetchall():
                    cards.append({
                        "kind": "sentence",
                        "id": r["id"],
                        "front": r["english"],
                        "back": r["korean"] or "(저장된 번역이 없습니다)",
                        "example": "",
                        "example_ko": "",
                        "nuance": "",
                        "status": r["status"],
                        "review_count": r["review_count"],
                    })
            if kind in ("all", "vocab"):
                sql = "SELECT * FROM vocab"
                if not include_done:
                    sql += " WHERE status = 'learning'"
                sql += " ORDER BY CASE WHEN status = 'learning' THEN 0 ELSE 1 END, review_count ASC"
                if shuffle:
                    sql += ", RANDOM()"
                else:
                    sql += ", id ASC"
                sql += " LIMIT ?"
                for r in self._conn.execute(sql, (int(limit),)).fetchall():
                    cards.append({
                        "kind": "vocab",
                        "id": r["id"],
                        "front": r["term"],
                        "back": r["meaning_ko"] or "(뜻 없음)",
                        "example": r["example_en"] or r["source_sentence_en"] or "",
                        "example_ko": r["example_ko"] or "",
                        "nuance": r["nuance_ko"] or "",
                        "source": r["source_sentence_en"] or "",
                        "status": r["status"],
                        "review_count": r["review_count"],
                    })
        if shuffle and kind == "all":
            # 문장·단어 카드를 섞는다 (파이썬 random 은 앱 안에서만 사용)
            import random

            random.shuffle(cards)
        return cards[: max(1, int(limit))]

    # ------------------------------------------------------------------ 통계 / 설정
    def stats(self) -> Dict[str, Any]:
        with self._lock:
            s_total = self._conn.execute("SELECT COUNT(*) FROM sentences").fetchone()[0]
            s_learning = self._conn.execute(
                "SELECT COUNT(*) FROM sentences WHERE status = 'learning'").fetchone()[0]
            v_total = self._conn.execute("SELECT COUNT(*) FROM vocab").fetchone()[0]
            v_learning = self._conn.execute(
                "SELECT COUNT(*) FROM vocab WHERE status = 'learning'").fetchone()[0]
            last = self._conn.execute("SELECT MAX(created_at) FROM sentences").fetchone()[0]
        return {
            "sentences_total": int(s_total),
            "sentences_learning": int(s_learning),
            "sentences_done": int(s_total) - int(s_learning),
            "vocab_total": int(v_total),
            "vocab_learning": int(v_learning),
            "vocab_done": int(v_total) - int(v_learning),
            "last_created_at": last or "",
        }

    def set_setting(self, key: str, value: Any) -> None:
        payload = json.dumps(value, ensure_ascii=False)
        with self._lock:
            self._conn.execute(
                "INSERT INTO settings (key, value) VALUES (?, ?)"
                " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (str(key), payload),
            )
            self._conn.commit()

    def get_setting(self, key: str, default: Any = None) -> Any:
        with self._lock:
            row = self._conn.execute("SELECT value FROM settings WHERE key = ?", (str(key),)).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row["value"])
        except Exception:
            return row["value"]

    # ------------------------------------------------------------------ 내보내기
    def _vocab_summary_map(self) -> Dict[int, str]:
        out: Dict[int, List[str]] = {}
        for r in self._conn.execute("SELECT sentence_id, term FROM vocab WHERE sentence_id IS NOT NULL ORDER BY id"):
            out.setdefault(int(r["sentence_id"]), []).append(r["term"])
        return {k: "; ".join(v) for k, v in out.items()}

    def sentences_as_rows(self) -> Tuple[List[str], List[List[Any]]]:
        headers = ["id", "english", "korean", "source", "status", "note", "difficulty",
                   "analysis_backend", "vocab_terms", "review_count", "last_reviewed_at", "created_at"]
        with self._lock:
            rows = self._conn.execute("SELECT * FROM sentences ORDER BY id ASC").fetchall()
            vmap = self._vocab_summary_map()
        data = []
        for r in rows:
            data.append([
                r["id"], r["english"], r["korean"], r["source"], r["status"], r["note"],
                r["difficulty"], r["analysis_backend"], vmap.get(int(r["id"]), ""),
                r["review_count"], r["last_reviewed_at"] or "", r["created_at"],
            ])
        return headers, data

    def vocab_as_rows(self) -> Tuple[List[str], List[List[Any]]]:
        headers = ["id", "term", "meaning_ko", "part_of_speech", "nuance_ko", "example_en",
                   "example_ko", "link", "source_sentence_en", "status", "review_count",
                   "last_reviewed_at", "created_at"]
        with self._lock:
            rows = self._conn.execute("SELECT * FROM vocab ORDER BY id ASC").fetchall()
        data = []
        for r in rows:
            data.append([
                r["id"], r["term"], r["meaning_ko"], r["part_of_speech"], r["nuance_ko"],
                r["example_en"], r["example_ko"], r["link"], r["source_sentence_en"],
                r["status"], r["review_count"], r["last_reviewed_at"] or "", r["created_at"],
            ])
        return headers, data

    def export_csv(self, out_dir: Path) -> Dict[str, Path]:
        """문장·단어장을 각각 CSV 로 저장한다 (엑셀에서 한글 안 깨지는 utf-8-sig)."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        result: Dict[str, Path] = {}
        for name, (headers, data) in (
            ("sentences", self.sentences_as_rows()),
            ("vocab", self.vocab_as_rows()),
        ):
            path = out_dir / f"dualsub_{name}_{stamp}.csv"
            with path.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(headers)
                w.writerows(data)
            result[name] = path
        return result

    def export_json(self, path: Optional[Path] = None) -> Path:
        if path is None:
            from .config import exports_dir

            out_dir = exports_dir()
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / f"dualsub_study_{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "app": "DualSub Studio",
            "exported_at": _now(),
            "sentences": self.list_sentences(limit=100000),
            "vocab": self.list_vocab(limit=100000),
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def export_all(self, out_dir: Path) -> Dict[str, Path]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        csvs = self.export_csv(out_dir)
        json_path = self.export_json(out_dir / f"dualsub_study_{stamp}.json")
        return {
            "sentences_csv": csvs["sentences"],
            "vocab_csv": csvs["vocab"],
            "json": json_path,
        }
