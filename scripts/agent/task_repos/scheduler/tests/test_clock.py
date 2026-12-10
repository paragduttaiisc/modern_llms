import pytest

from scheduler.clock import duration_text, format_hhmm, parse_hhmm


def test_parse():
    assert parse_hhmm("09:30") == 570
    assert parse_hhmm(" 0:05") == 5
    with pytest.raises(ValueError):
        parse_hhmm("24:00")
    with pytest.raises(ValueError):
        parse_hhmm("10:60")


def test_format():
    assert format_hhmm(570) == "09:30"
    assert format_hhmm(24 * 60 + 61) == "01:01"


def test_duration():
    assert duration_text(90) == "1h 30m"
    assert duration_text(120) == "2h"
    assert duration_text(45) == "45m"
    assert duration_text(0) == "0m"
