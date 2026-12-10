from textkit.stats import average_word_length, count_syllables, reading_ease, word_frequencies


def test_frequencies():
    assert word_frequencies("b a b c a b") == [("b", 3), ("a", 2), ("c", 1)]
    assert word_frequencies("x y", top=1) == [("x", 1)]


def test_syllables():
    assert count_syllables("cat") == 1
    assert count_syllables("table") == 1
    assert count_syllables("banana") == 3
    assert count_syllables("the") == 1
    assert count_syllables("rhythm") == 1


def test_average_word_length():
    assert average_word_length("ab abcd") == 3.0
    assert average_word_length("") == 0.0


def test_reading_ease():
    assert reading_ease("The cat sat. The dog ran.") == 119.2
    assert reading_ease("") == 0.0
