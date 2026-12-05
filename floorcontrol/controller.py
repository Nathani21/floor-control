"""The floor controller: sits between the chat and the agents and decides who speaks."""

from collections.abc import Callable, Sequence

from .addressee import detect_addressee
from .agents import Agent
from .models import HUMAN, Message, TurnRecord
from .strategies import Strategy, Turn


class FloorController:
    """Routes each human message through a strategy and collects the replies.

    Only human messages open a turn. Agent replies are added to the history
    but do not trigger more replies, so agents cannot loop forever.
    """

    def __init__(
        self,
        agents: Sequence[Agent],
        strategy: Strategy,
        detector: Callable[[str, tuple[str, ...]], str | None] = detect_addressee,
    ) -> None:
        names = tuple(agent.name for agent in agents)
        if len(set(n.lower() for n in names)) != len(names):
            raise ValueError("Agent names must be unique (case-insensitive)")
        if HUMAN in (n.lower() for n in names):
            raise ValueError(f"{HUMAN!r} is reserved for the person in the chat")
        self.agents = {agent.name: agent for agent in agents}
        self.agent_names = names
        self.strategy = strategy
        self.detector = detector
        self.history: list[Message] = []
        self.records: list[TurnRecord] = []

    def post(self, text: str) -> list[Message]:
        """Handle one human message and return the agents' replies (possibly none)."""
        if not text or not text.strip():
            raise ValueError("Message text is empty")

        message = Message(HUMAN, text.strip())
        self.history.append(message)
        history_before = list(self.history)

        bids: dict[str, float] = {}

        def get_bids() -> dict[str, float]:
            if not bids:
                for name, agent in self.agents.items():
                    bids[name] = max(0.0, min(1.0, agent.bid(message, history_before)))
            return dict(bids)

        turn = Turn(
            message=message,
            agent_names=self.agent_names,
            addressee=self.detector(message.text, self.agent_names),
            recent_speakers=[r for rec in self.records for r in rec.speakers],
            get_bids=get_bids,
        )
        speakers = self.strategy.choose(turn)

        unknown = [s for s in speakers if s not in self.agents]
        if unknown:
            raise ValueError(f"Strategy chose unknown agents: {unknown}")

        replies = [Message(name, self.agents[name].reply(message, history_before)) for name in speakers]
        self.history.extend(replies)
        self.records.append(
            TurnRecord(
                message=message,
                addressee=turn.addressee,
                bids=dict(bids),
                speakers=list(speakers),
                strategy=self.strategy.name,
                replies=[reply.text for reply in replies],
            )
        )
        return replies
