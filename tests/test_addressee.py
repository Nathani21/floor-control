import pytest

from floorcontrol.addressee import detect_addressee

NAMES = ("Marcus", "Julia", "Felix")


@pytest.mark.parametrize(
    "text, expected",
    [
        ("@Marcus what do you think?", "Marcus"),
        ("what do you think @julia", "Julia"),
        ("Marcus, can you check this bug?", "Marcus"),
        ("felix: is inflation slowing?", "Felix"),
        ("What do you think, Julia?", "Julia"),
        ("What do you think, Julia?!  ", "Julia"),
    ],
)
def test_addressed(text, expected):
    assert detect_addressee(text, NAMES) == expected


@pytest.mark.parametrize(
    "text",
    [
        "What does everyone think?",
        "I agree with Marcus on this one",  # mentioned, not addressed
        "Marcusa, are you there?",  # a longer name is not Marcus
        "Felixa, hello",  # not Felix
        "",
    ],
)
def test_not_addressed(text):
    assert detect_addressee(text, NAMES) is None


def test_earliest_mention_wins():
    assert detect_addressee("@Felix and @Marcus, thoughts?", NAMES) == "Felix"


def test_no_agents():
    assert detect_addressee("@Marcus hello", ()) is None


def test_name_with_regex_characters_is_escaped():
    assert detect_addressee("@C++ fix this", ("C++",)) == "C++"
