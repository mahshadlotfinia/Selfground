"""
Inference/parser.py
Created on November 15, 2026

@author: Mahshad Lotfinia
https://github.com/mahshadlotfinia
"""

import re
from typing import Dict, Optional, Sequence


_STRIP = ".,!?:;*\"'`()[]"


def clean_text(text: Optional[str]) -> str:
    text = "" if text is None else str(text)
    return text.replace("Ġ", " ").replace("Ċ", "\n").replace("▁", " ").strip()


def is_abstention(text: Optional[str], pcfg: Dict) -> bool:
    low = clean_text(text).lower()
    return any(p in low for p in pcfg["abstention_phrases"])


_STATEMENT = re.compile(r"(?:\b(?i:(?:correct|final|best)\s+)?(?i:answer|option|choice)\s*(?:is\s*:?|:|would\s+be\s*:?)|\bis\s+(?=(?i:option|choice)\b))"
                        r"\s*[*_\s]*(?:(?i:option|choice)\s*[*_\s]*)?(?:\(([A-Ha-h])\)|([A-H])(?![A-Za-z]))")
_BOXED = re.compile(r"\\boxed\{\s*(?:\\text(?:bf)?\{\s*)?\(?([A-Ha-h])\)?(?![A-Za-z])")


def _bold_option(letter: str, text: str):
    body = re.escape(str(text).strip().rstrip("."))
    return re.compile(r"\*\*\s*(?:\((?i:" + re.escape(letter) + r")\)|" + re.escape(letter) + r"[.):])\s*(?i:" + body + r")\s*[.,;:]?\s*\*\*")


def parse_option(text: Optional[str], options: Sequence[Sequence[str]], pcfg: Dict) -> int:
    text = clean_text(text)
    if not text:
        return -1
    letters = [str(o[0]) for o in options]
    word = text.split()[0].strip(_STRIP)
    if word in letters:
        return letters.index(word)
    bare = text.strip(_STRIP).upper()
    if len(bare) == 1 and bare in letters:
        return letters.index(bare)
    stated = [(m.start(), (m.group(1) or m.group(2)).upper()) for m in _STATEMENT.finditer(text)]
    stated += [(m.start(), m.group(1).upper()) for m in _BOXED.finditer(text)]
    if stated and max(stated)[1] in letters:
        return letters.index(max(stated)[1])
    last = re.fullmatch(r"\(?([A-H])\)?(?:[.:)]\s*(.*))?", text.splitlines()[-1].strip().strip("*_ "))
    if last and last.group(1) in letters:
        rest = (last.group(2) or "").strip("*_ .:").lower()
        if not rest or rest == str(options[letters.index(last.group(1))][1]).strip().strip(".").lower():
            return letters.index(last.group(1))
    named = re.search(r"\b(?i:option|answer(?:\s+is)?)\s*:?\s*\(?([A-H])\)?(?![A-Za-z])", text[: int(pcfg["head_chars"])])
    if named and named.group(1) in letters:
        return letters.index(named.group(1))
    bold = {L for L, o in zip(letters, options) if _bold_option(L, o[1]).search(text)}
    if len(bold) == 1:
        return letters.index(bold.pop())
    if is_abstention(text, pcfg):
        return -1
    low = text.lower()
    starts = [i for i, o in enumerate(options) if str(o[1]).strip() and low.startswith(str(o[1]).strip().lower())]
    if len(starts) == 1:
        return starts[0]
    found = {c for c in re.findall(r"(?<![A-Za-z])([A-H])(?![A-Za-z])", text[: int(pcfg["head_chars"])]) if c in letters}
    return letters.index(found.pop()) if len(found) == 1 else -1
