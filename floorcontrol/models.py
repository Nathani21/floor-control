"""Plain data types shared by the floor-control modules."""

from dataclasses import dataclass, field

HUMAN = "human"


@dataclass(frozen=True)
class Message:
    """One chat message.

    sender: "human" or an agent's name.
    text: what was said.
    """

    sender: str
    text: str


@dataclass
class TurnRecord:
    """What the controller decided for one incoming message (used for metrics).

    bids is empty when the strategy never asked for bids.
    replies holds the reply texts, in the same order as speakers.
    collision is True when more than one agent was allowed to speak.
    """

    message: Message
    addressee: str | None
    bids: dict[str, float]
    speakers: list[str]
    strategy: str
    replies: list[str] = field(default_factory=list)
    collision: bool = field(init=False)

    def __post_init__(self) -> None:
        self.collision = len(self.speakers) > 1
