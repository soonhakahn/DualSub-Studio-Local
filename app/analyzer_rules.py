"""무료 오프라인 규칙 기반 문장 분석기 (API 키·인터넷·Ollama 없이 동작).

문장에서
- 자주 쓰는 관용구·구동사(idioms.tsv 약 140개)를 찾아 뜻·뉘앙스·예문을 제시하고,
- 핵심 어휘(core_vocab.tsv 약 480개)의 한국어 뜻과 품사를 붙이며,
- 사전에 없는 긴 단어는 '후보 단어'로 표시하고,
- 간단한 문법 패턴 힌트와 난이도 추정치를 제공한다.
모든 항목에는 Naver 어학사전·Cambridge·YouGlish 링크가 붙는다.
"""
from __future__ import annotations

import re
import urllib.parse
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

DATA_DIR = Path(__file__).resolve().parent / "data"
MAX_VOCAB_ITEMS = 8
MAX_IDIOM_ITEMS = 4
MAX_WORDS = 6

TOKEN_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")


def dictionary_links(term: str) -> Dict[str, str]:
    """단어/표현을 바로 찾아볼 수 있는 무료 사전·발음 링크."""
    t = (term or "").strip()
    q = urllib.parse.quote(t)
    qp = urllib.parse.quote_plus(t)
    return {
        "naver": f"https://en.dict.naver.com/#/search?query={q}",
        "cambridge": f"https://dictionary.cambridge.org/dictionary/english/{q}",
        "youglish": f"https://youglish.com/pronounce/{qp}/english?",
    }


@dataclass(frozen=True)
class Idiom:
    phrase: str
    meaning_ko: str
    nuance_ko: str
    example_en: str
    example_ko: str
    tokens: Tuple[str, ...]


@dataclass(frozen=True)
class WordEntry:
    word: str
    pos: str
    meaning_ko: str
    nuance_ko: str


def _read_tsv(path: Path) -> List[List[str]]:
    rows: List[List[str]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split("\t")
        rows.append([p.strip() for p in parts])
    return rows


@lru_cache(maxsize=1)
def load_idioms() -> List[Idiom]:
    idioms: List[Idiom] = []
    for parts in _read_tsv(DATA_DIR / "idioms.tsv"):
        if len(parts) < 5:
            parts = parts + [""] * (5 - len(parts))
        phrase = parts[0].lower().strip()
        toks = tuple(re.findall(r"[a-z']+", phrase))
        if len(toks) < 2:
            continue
        idioms.append(
            Idiom(phrase, parts[1], parts[2], parts[3], parts[4], toks)
        )
    # 긴 표현을 먼저 매칭
    idioms.sort(key=lambda x: (-len(x.tokens), x.phrase))
    return idioms


@lru_cache(maxsize=1)
def load_vocab() -> Dict[str, WordEntry]:
    vocab: Dict[str, WordEntry] = {}
    for parts in _read_tsv(DATA_DIR / "core_vocab.tsv"):
        if len(parts) < 3:
            continue
        w = parts[0].lower().strip()
        pos = parts[1] if len(parts) > 1 else ""
        meaning = parts[2] if len(parts) > 2 else ""
        nuance = parts[3] if len(parts) > 3 else ""
        if w and w not in vocab:
            vocab[w] = WordEntry(w, pos, meaning, nuance)
    return vocab


# 기능어(의미어로 뽑지 않을 단어들)
STOPWORDS: Set[str] = set(
    """
    a an the i me my mine myself you your yours yourself he him his himself she her hers herself
    it its itself we us our ours ourselves they them their theirs themselves this that these those
    who whom whose which what where when why how there here
    am is are was were be been being do does did done doing have has had having
    will would shall should can could may might must ought need dare
    and or but so because if than then else while although though unless until since as
    of in on at to for with from by about into onto over under between among through during
    before after above below up down out off again further once
    not no yes nor too very just only also even still yet ever never always often sometimes
    all any both each every few more most other some such own same
    one two three four five six seven eight nine ten
    there's it's that's what's who's he's she's there're they're we're you're i'm i've i'll i'd
    don't doesn't didn't can't couldn't won't wouldn't shouldn't isn't aren't wasn't weren't
    haven't hasn't hadn't don't've gonna wanna gotta kinda sorta okay ok oh ah uh um yeah yep nope
    well like know think say said get got go going went come came make made take took see saw look
    give gave let put tell told thing things people man guy guys really actually maybe probably
    please thank thanks sorry hello hi hey bye
    """.split()
)

# 불규칙 동사 활용 → 원형 (관용구·어휘 매칭용)
IRREGULAR: Dict[str, str] = {
    "gave": "give", "given": "give", "took": "take", "taken": "take", "made": "make",
    "got": "get", "gotten": "get", "went": "go", "gone": "go", "came": "come",
    "ran": "run", "saw": "see", "seen": "see", "found": "find", "thought": "think",
    "brought": "bring", "caught": "catch", "held": "hold", "kept": "keep",
    "left": "leave", "lost": "lose", "put": "put", "said": "say", "told": "tell",
    "felt": "feel", "fell": "fall", "fallen": "fall", "broke": "break", "broken": "break",
    "chose": "choose", "chosen": "choose", "did": "do", "done": "do", "had": "have",
    "was": "be", "were": "be", "been": "be", "is": "be", "are": "be", "am": "be",
    "knew": "know", "known": "know", "grew": "grow", "grown": "grow", "drew": "draw",
    "drawn": "draw", "wrote": "write", "written": "write", "spoke": "speak",
    "spoken": "speak", "stole": "steal", "stolen": "steal", "threw": "throw",
    "thrown": "throw", "wore": "wear", "worn": "wear", "began": "begin", "begun": "begin",
    "drank": "drink", "drunk": "drink", "sang": "sing", "sung": "sing", "swam": "swim",
    "sat": "sit", "stood": "stand", "understood": "understand", "paid": "pay",
    "built": "build", "sent": "send", "spent": "spend", "lent": "lend", "met": "meet",
    "led": "lead", "meant": "mean", "dealt": "deal", "heard": "hear", "won": "win",
    "sold": "sell", "taught": "teach", "fought": "fight", "bought": "buy",
    "became": "become", "rose": "rise", "risen": "rise", "lay": "lie", "lain": "lie",
    "hung": "hang", "dug": "dig", "shook": "shake", "shaken": "shake", "rode": "ride",
    "ridden": "ride", "drove": "drive", "driven": "drive", "ate": "eat", "eaten": "eat",
    "forgot": "forget", "forgotten": "forget", "hid": "hide", "hidden": "hide",
}


def tokenize(text: str) -> List[str]:
    """원형 그대로의 토큰 목록(대소문자 유지)."""
    return TOKEN_RE.findall(text or "")


def _normalize_token(tok: str) -> str:
    return tok.replace("’", "'").lower()


def word_variants(token: str) -> List[str]:
    """굴절형(복수·과거·진행·3인칭)에서 사전 원형 후보들을 만든다."""
    t = _normalize_token(token)
    out: List[str] = []

    def add(x: str) -> None:
        if x and x not in out:
            out.append(x)

    add(t)
    if t.endswith("'s"):
        add(t[:-2])
        return out
    if t in IRREGULAR:
        add(IRREGULAR[t])
    base = t

    # 복수/3인칭
    if base.endswith("ies") and len(base) > 4:
        add(base[:-3] + "y")
    if base.endswith("es") and len(base) > 4:
        add(base[:-2])
    if base.endswith("s") and len(base) > 3:
        add(base[:-1])
    # 과거/과거분사
    if base.endswith("ied") and len(base) > 4:
        add(base[:-3] + "y")
    if base.endswith("ed") and len(base) > 4:
        stem = base[:-2]
        add(stem)
        add(stem + "e")
        if len(stem) > 2 and stem[-1] == stem[-2]:
            add(stem[:-1])
        if stem:
            add(stem[:-1] + "y") if stem.endswith("i") else None
    # 진행형
    if base.endswith("ing") and len(base) > 5:
        stem = base[:-3]
        add(stem)
        add(stem + "e")
        if len(stem) > 2 and stem[-1] == stem[-2]:
            add(stem[:-1])
    # 비교급/최상급/부사
    if base.endswith("ier") and len(base) > 5:
        add(base[:-3] + "y")
    if base.endswith("est") and len(base) > 5:
        add(base[:-3])
        add(base[:-2])
    if base.endswith("er") and len(base) > 5:
        add(base[:-2])
        add(base[:-1])
    return out


def _lemma(token: str, vocab: Dict[str, WordEntry]) -> Optional[WordEntry]:
    for cand in word_variants(token):
        if cand in vocab:
            return vocab[cand]
    return None


def _idiom_matches(tokens: List[str], idiom: Idiom) -> List[Tuple[int, int]]:
    """문장 토큰 안에서 관용구가 나타난 (시작, 끝) 구간을 찾는다."""
    n = len(idiom.tokens)
    spans: List[Tuple[int, int]] = []
    for i in range(0, len(tokens) - n + 1):
        ok = True
        for j, ptok in enumerate(idiom.tokens):
            w = _normalize_token(tokens[i + j])
            if j == 0:
                if ptok not in word_variants(w) and w != ptok:
                    ok = False
                    break
            else:
                # 마지막 토큰이 to the 같은 불변 어구이거나 굴절형일 수 있음
                if w == ptok:
                    continue
                if j == n - 1 and ptok in word_variants(w):
                    continue
                ok = False
                break
        if ok:
            spans.append((i, i + n))
    return spans


def _guess_pos(word: str) -> str:
    w = word.lower()
    if w.endswith(("tion", "sion", "ment", "ness", "ity", "ship", "ance", "ence", "ist", "ism", "er", "or")):
        return "명사 추정"
    if w.endswith(("ous", "ful", "ive", "able", "ible", "al", "ic", "less", "ish", "ant", "ent")):
        return "형용사 추정"
    if w.endswith("ly"):
        return "부사 추정"
    if w.endswith(("ize", "ise", "ify", "ate", "en")):
        return "동사 추정"
    if w.endswith(("ing", "ed")):
        return "동사 변형"
    return "단어"


GRAMMAR_PATTERNS: List[Tuple[str, str]] = [
    (r"\b(?:have|has|had)\s+been\s+\w+ing\b", "현재완료 진행 (have been -ing): 과거부터 지금까지 계속되고 있는 동작"),
    (r"\b(?:would|could|should|might)\s+have\s+\w+", "가정·후회 (would/could/should have p.p.): 과거에 하지 못한 일에 대한 아쉬움이나 가정"),
    (r"\bused\s+to\s+\w+", "used to + 동사원형: 과거에는 ~했지만 지금은 아니라는 뜻"),
    (r"\bbe\s+used\s+to\b|\bam\s+used\s+to\b|\bis\s+used\s+to\b|\bwas\s+used\s+to\b", "be used to + 명사/-ing: ~에 익숙하다"),
    (r"\b(?:am|is|are|was|were|be|been)\s+going\s+to\b", "be going to + 동사원형: ~할 예정·의도"),
    (r"\bhad\s+better\b|\b'd\s+better\b", "had better + 동사원형: ~하는 게 낫다 (강한 권고·경고)"),
    (r"\bwould\s+rather\b|\b'd\s+rather\b", "would rather + 동사원형: 차라리 ~하겠다"),
    (r"\bnot\s+only\b.+\bbut\s+also\b", "not only A but also B: A뿐만 아니라 B도"),
    (r"\bso\s+\w+\s+that\b", "so + 형용사/부사 + that: 너무 ~해서 ...하다"),
    (r"\bif\s+(?:i|you|he|she|it|we|they)\s+were\b", "가정법 과거 (if + were): 사실과 다른 상황을 가정"),
    (r"\b(?:is|are|was|were)\s+supposed\s+to\b", "be supposed to + 동사원형: ~하기로 되어 있다"),
    (r"\b(?:can't|cannot|can\s+not)\s+help\s+\w+ing\b", "can't help -ing: ~하지 않을 수 없다"),
    (r"\bworth\s+\w+ing\b", "be worth -ing: ~할 가치가 있다"),
    (r"\bwould\s+you\s+mind\b", "Would you mind -ing?: 정중하게 부탁할 때"),
    (r"\b(?:as\s+)?\w+er\s+and\s+\w+er\b", "비교급 and 비교급: 점점 더 ~하다"),
    (r"\bthe\s+\w+est\b|\bthe\s+most\s+\w+", "최상급: 가장 ~한"),
    (r"\b(?:there|it)\s+(?:is|are|was|were)\s+\w+ing\b", "진행형 (be -ing): 지금 하고 있는 동작"),
    (r"\b(?:didn't|don't|doesn't|won't|can't)\s+\w+\b", "부정문 축약형(n't = not): 듣기에서 자주 붙어 들린다"),
]


def grammar_notes(sentence: str, limit: int = 2) -> str:
    s = (sentence or "").lower().replace("’", "'")
    found: List[str] = []
    for pattern, note in GRAMMAR_PATTERNS:
        if re.search(pattern, s) and note not in found:
            found.append(note)
        if len(found) >= limit:
            break
    return " / ".join(found)


def estimate_difficulty(tokens: List[str], vocab: Dict[str, WordEntry]) -> str:
    """간단한 휴리스틱 CEFR 추정 (정확한 측정이 아니라 참고용)."""
    content = []
    for t in tokens:
        w = _normalize_token(t)
        if w in STOPWORDS or len(w) <= 2 or not re.match(r"^[a-z']+$", w):
            continue
        content.append(w)
    if not content:
        return "A1~A2"
    unique = sorted(set(content))
    long_words = [w for w in unique if len(w) >= 8]
    unknown = [w for w in unique if _lemma(w, vocab) is None]
    avg_len = sum(len(w) for w in unique) / len(unique)
    score = len(unique) + 0.7 * len(long_words) + 0.5 * len(unknown) + max(0.0, avg_len - 4.5) * 2
    if score < 5:
        return "A2"
    if score < 9:
        return "B1"
    if score < 14:
        return "B2"
    if score < 20:
        return "C1"
    return "C1+"


def analyze_local(english: str, korean: str = "") -> Dict:
    """오프라인 규칙 기반 분석. LLM 분석과 같은 스키마의 dict 를 돌려준다."""
    sentence = (english or "").strip()
    korean = (korean or "").strip()
    tokens = tokenize(sentence)
    vocab = load_vocab()

    used_spans: List[Tuple[int, int]] = []
    items: List[Dict] = []
    seen_terms: Set[str] = set()

    def add_item(term: str, meaning: str, pos: str, nuance: str,
                 example_en: str, example_ko: str) -> None:
        key = term.lower()
        if key in seen_terms or len(items) >= MAX_VOCAB_ITEMS:
            return
        seen_terms.add(key)
        items.append(
            {
                "term": term,
                "meaning_ko": meaning,
                "part_of_speech": pos,
                "nuance_ko": nuance,
                "example_en": example_en,
                "example_ko": example_ko,
                "link": dictionary_links(term)["naver"],
            }
        )

    # 1) 관용구·구동사
    idiom_count = 0
    for idiom in load_idioms():
        if idiom_count >= MAX_IDIOM_ITEMS:
            break
        spans = _idiom_matches(tokens, idiom)
        if not spans:
            continue
        # 이미 사용한 토큰과 겹치면 건너뜀
        taken = False
        for a, b in spans:
            if any(not (b <= x or a >= y) for x, y in used_spans):
                taken = True
                break
        if taken:
            continue
        a, b = spans[0]
        used_spans.append((a, b))
        add_item(idiom.phrase, idiom.meaning_ko, "관용구·구동사", idiom.nuance_ko,
                 idiom.example_en, idiom.example_ko)
        idiom_count += 1

    used_idx: Set[int] = set()
    for a, b in used_spans:
        used_idx.update(range(a, b))

    # 2) 핵심 어휘 사전 매칭
    word_hits: List[Tuple[int, str, WordEntry]] = []
    for i, tok in enumerate(tokens):
        if i in used_idx:
            continue
        w = _normalize_token(tok)
        if w in STOPWORDS or len(w) <= 2:
            continue
        entry = _lemma(tok, vocab)
        if entry is not None and entry.word not in seen_terms:
            word_hits.append((i, tok, entry))
    # 긴 단어(정보량이 큰 단어) 우선
    word_hits.sort(key=lambda x: (-len(x[2].word), x[0]))
    word_budget = max(1, MAX_WORDS - idiom_count) if idiom_count < MAX_WORDS else 0
    picked_words = word_hits[:word_budget]
    picked_idx: Set[int] = set()
    for i, tok, entry in picked_words:
        picked_idx.add(i)
        add_item(entry.word, entry.meaning_ko, entry.pos, entry.nuance_ko,
                 sentence, korean)

    # 3) 사전에 없는 긴 단어 후보
    for i, tok in enumerate(tokens):
        if len(items) >= MAX_VOCAB_ITEMS:
            break
        if i in used_idx or i in picked_idx:
            continue
        raw = tok.replace("’", "'")
        w = raw.lower()
        if "'" in w or w in STOPWORDS or not w.isalpha() or len(w) < 6:
            continue
        # 문장 중간의 대문자 단어(고유명사)는 제외
        if i > 0 and raw[0].isupper():
            continue
        if any(c in w for c in "aeiou") is False:
            continue
        add_item(w, "뜻 미확인 — 사전에서 확인해 보세요", _guess_pos(w),
                 "무료 기본 분석기가 사전에 없는 단어로 표시했습니다. 사전·YouGlish 링크로 확인해 보세요.",
                 sentence, korean)

    note = ""
    if not items:
        note = "분석할 핵심 단어를 찾지 못했습니다. 짧은 문장이거나 기능어 위주라면 정상입니다."
    return {
        "summary_ko": korean,
        "vocab": items,
        "grammar_note_ko": grammar_notes(sentence),
        "difficulty": estimate_difficulty(tokens, vocab),
        "backend": "free_local",
        "fallback": False,
        "note": note,
    }
