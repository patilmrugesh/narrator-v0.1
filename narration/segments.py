"""English narration boundaries without rewriting the script."""
import re
from dataclasses import dataclass

MAX_CHARS = 150
MAX_WORDS = 24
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


def _paragraph(words: list[str]):
    start = 0
    while start < len(words):
        size = 0
        end = start
        sentence = clause = 0
        while end < min(start + MAX_WORDS, len(words)):
            word = words[end]
            new_size = size + len(word) + int(end > start)
            if new_size > MAX_CHARS:
                break
            size = new_size
            end += 1
            if _sentence_end(word):
                sentence = end
            elif _CLAUSE.search(word):
                clause = end
        if end == start:
            raise ValueError(f"A single word exceeds {MAX_CHARS} characters. Break it up before rendering.")
        if end == len(words):
            cut, pause = end, 0
        elif sentence:
            cut, pause = sentence, 320
        elif clause:
            cut, pause = clause, 160
        else:
            cut, pause = end, 85
        yield Segment(" ".join(words[start:cut]), pause)
        start = cut


def segment_script(text: str) -> list[Segment]:
    """Pack whole sentences, then prefer clauses or word boundaries for overflow."""
    result = []
    for paragraph in re.split(r"\n[ \t]*\n+", text.replace("\r\n", "\n").strip()):
        if not paragraph.strip():
            continue
        if result:
            result[-1] = Segment(result[-1].text, 510)
        result.extend(_paragraph(paragraph.split()))
    if not result:
        raise ValueError("Enter some text to narrate.")
    return result
