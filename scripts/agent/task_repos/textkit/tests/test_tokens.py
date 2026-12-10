import pytest

from textkit.tokens import ngrams, sentences, words


def test_words():
    assert words("Hello, World! It's 2 o'clock.") == ["hello", "world", "it's", "2", "o'clock"]


def test_sentences():
    assert sentences("One. Two!  Three?? ") == ["One", "Two", "Three"]


def test_ngrams():
    assert ngrams(["a", "b", "c"], 2) == [("a", "b"), ("b", "c")]
    assert ngrams(["a", "b"], 3) == []
    assert ngrams(["a"], 1) == [("a",)]
    with pytest.raises(ValueError):
        ngrams(["a"], 0)
