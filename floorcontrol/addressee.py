"""Work out which agent, if any, a message is aimed at.

Rule-based on purpose: it is the baseline a learned classifier must beat later.
"""

import re


def _name_pattern(name: str) -> str:
    # (?<!\w) and (?!\w) instead of \b, so names next to punctuation still match.
    return rf"(?<!\w){re.escape(name)}(?!\w)"


def detect_addressee(text: str, agent_names: list[str] | tuple[str, ...]) -> str | None:
    """Return the agent a message is addressed to, or None for the whole room.

    Recognised forms (case-insensitive):
      - an @mention anywhere: "@Marcus what do you think?"
      - the name opening the message: "Marcus, what do you think?"
      - the name closing the message: "What do you think, Marcus?"

    When several agents are mentioned, the earliest mention wins.
    A name that only appears mid-sentence ("I agree with Marcus") is not an address.
    """
    if not text or not agent_names:
        return None

    found: list[tuple[int, str]] = []
    for name in agent_names:
        name_re = _name_pattern(name)
        patterns = (
            rf"@{name_re}",  # @mention
            rf"^\s*{name_re}\s*[,:]",  # "Marcus, ..."
            rf",\s*{name_re}\s*[?.!]*\s*$",  # "..., Marcus?"
        )
        for pattern in patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                found.append((match.start(), name))
                break

    if not found:
        return None
    found.sort()
    return found[0][1]
