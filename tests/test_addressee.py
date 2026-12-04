import pytest

from floorcontrol.addressee import detect_addressee

NAMES = ("Ada", "Bayo", "Chi")


@pytest.mark.parametrize(
    "text, expected",
    [
        ("@Ada what do you think?", "Ada"),
        ("what do you think @bayo", "Bayo"),
        ("Ada, can you check this bug?", "Ada"),
        ("chi: is inflation slowing?", "Chi"),
        ("What do you think, Bayo?", "Bayo"),
        ("What do you think, Bayo?!  ", "Bayo"),
    ],
)
def test_addressed(text, expected):
    assert detect_addressee(text, NAMES) == expected


@pytest.mark.parametrize(
    "text",
    [
        "What does everyone think?",
        "I agree with Ada on this one",  # mentioned, not addressed
        "Adam, are you there?",  # a longer name is not Ada
        "Chinedu, hello",  # not Chi
        "",
    ],
)
def test_not_addressed(text):
    assert detect_addressee(text, NAMES) is None


def test_earliest_mention_wins():
    assert detect_addressee("@Chi and @Ada, thoughts?", NAMES) == "Chi"


def test_no_agents():
    assert detect_addressee("@Ada hello", ()) is None


def test_name_with_regex_characters_is_escaped():
    assert detect_addressee("@C++ fix this", ("C++",)) == "C++"
