"""English narration boundaries without rewriting the script."""
import re
from dataclasses import dataclass

MAX_CHARS = 150
MAX_WORDS = 24
PARAGRAPH_MAX_CHARS = 290
PARAGRAPH_MAX_WORDS = 55
_END = re.compile(r"""[.!?…]+["'”’\])}]*$""")
_CLAUSE = re.compile(r"""[,;:—–]["'”’\])}]*$""")
_ABBR = re.compile(r"(?i)(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|e\.g|i\.e|rs|no|fig|approx)\.$")
_INITIALS = re.compile(r"(?:[A-Za-z]\.){2,}$|[A-Z]\.$")


@dataclass(frozen=True)
class Segment:
    text: str
    pause_ms: int  # Desired quiet interval after this segment.


def _sentence_end(word: str) -> bool:
    return bool(_END.search(word) and not (_ABBR.fullmatch(word) or _INITIALS.fullmatch(word)))


def _paragraph(
    words: list[str],
    max_chars: int = MAX_CHARS,
    max_words: int = MAX_WORDS,
    sentence_pause: int = 320,
    clause_pause: int = 160,
    word_pause: int = 85,
):
    start = 0
    while start < len(words):
        size = 0
        end = start
        sentence = clause = 0
        while end < min(start + max_words, len(words)):
            word = words[end]
            new_size = size + len(word) + int(end > start)
            if new_size > max_chars:
                break
            size = new_size
            end += 1
            if _sentence_end(word):
                sentence = end
            elif _CLAUSE.search(word):
                clause = end
        if end == start:
            raise ValueError(f"A single word exceeds {max_chars} characters. Break it up before rendering.")
        if end == len(words):
            cut, pause = end, 0
        elif sentence:
            cut, pause = sentence, sentence_pause
        elif clause:
            cut, pause = clause, clause_pause
        else:
            cut, pause = end, word_pause
        yield Segment(" ".join(words[start:cut]), pause)
        start = cut


def segment_script(
    text: str,
    max_chars: int = MAX_CHARS,
    max_words: int = MAX_WORDS,
    sentence_pause: int = 320,
    clause_pause: int = 160,
    word_pause: int = 85,
    paragraph_pause: int = 510,
) -> list[Segment]:
    """Pack whole sentences, then prefer clauses or word boundaries for overflow."""
    result = []
    for paragraph in re.split(r"\n[ \t]*\n+", text.replace("\r\n", "\n").strip()):
        if not paragraph.strip():
            continue
        if result:
            result[-1] = Segment(result[-1].text, paragraph_pause)
        result.extend(_paragraph(paragraph.split(), max_chars, max_words, sentence_pause, clause_pause, word_pause))
    if not result:
        raise ValueError("Enter some text to narrate.")
    return result
