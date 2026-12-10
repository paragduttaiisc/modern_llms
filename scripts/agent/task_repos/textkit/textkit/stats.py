from collections import Counter

from .tokens import sentences, words

VOWELS = "aeiouy"


def word_frequencies(text: str, top: int = 3) -> list[tuple[str, int]]:
    counts = Counter(words(text))
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:top]


def count_syllables(word: str) -> int:
    word = word.lower()
    count = 0
    prev_vowel = False
    for ch in word:
        is_vowel = ch in VOWELS
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    if word.endswith("e") and count > 1:
        count -= 1
    return max(count, 1)


def average_word_length(text: str) -> float:
    ws = words(text)
    if not ws:
        return 0.0
    return sum(len(w) for w in ws) / len(ws)


def reading_ease(text: str) -> float:
    ws = words(text)
    ss = sentences(text)
    if not ws or not ss:
        return 0.0
    syllables = sum(count_syllables(w) for w in ws)
    return round(206.835 - 1.015 * len(ws) / len(ss) - 84.6 * syllables / len(ws), 1)
