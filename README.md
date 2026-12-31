![Tests](https://github.com/Nathani21/floor-control/actions/workflows/tests.yml/badge.svg)

# floor-control

**Who speaks next when several AI agents share one chat?** A floor controller for multi-agent conversations: it decides which agent answers, or whether nobody should, so agents stop talking over each other.

**Live demo:** https://floor-control-nathani.onrender.com

Pick a strategy, then try:
- **no-control** + `hello everyone`: all three agents answer at once (the problem)
- **bidding** + `my python api has a bug`: only Marcus, the engineer, answers
- **bidding** + `nice weather`: nobody takes the floor
- **bidding** + `Felix, what about my python code?`: Felix answers because he was named

> The demo runs on Render's free tier, which sleeps after 15 minutes without visitors. The first visit can take about a minute to wake it up. The page reconnects by itself if the connection drops.

![The chat routing each message to the right agent, with live bids and metrics](docs/screenshot.png)

The public demo uses offline mock agents, so it costs nothing to run and never calls an AI model. Real LLM agents (through OpenRouter) work when you run it locally with your own key.

## The problem

When several AI agents share a conversation, each one decides on its own whether to reply. One message triggers a burst of overlapping, repetitive answers. Humans avoid this with cues like eye contact and pauses; agents have none.

This is the **dining philosophers problem** with a conversation instead of forks: the floor is a shared resource that only one agent should hold at a time, without deadlock (nobody ever speaks) or starvation (someone never gets a turn).

## Features

- **Part 1, a central referee:** six strategies that pick the next speaker: no control, round-robin, addressee-first, bidding, fair bidding and random backoff
- **Part 2, no referee:** each agent decides for itself in simulated time, with realistic reaction, typing-visibility and writing delays, under six protocols borrowed from network engineering (CSMA, collision detection, backoff)
- **Part 3, agents replying to each other:** a discussion simulator that shows livelock and starvation appearing, and a fix for each
- **Web chat** with live bids, a floor highlight and metrics, one private session per visitor
- **Real LLM agents** through OpenRouter, with keyword bids by default so the free quota lasts
- **Experiment runners** for all three parts that write CSV results and Markdown tables, with timing sweeps
- **Metrics:** routing accuracy, overlap (collisions), silence errors, unwanted replies, waiting time, wasted work, fairness (Gini) and redundancy
- 350 tests, run on every pull request

## Run it locally

Needs Python 3.13.

Windows (PowerShell):

```
git clone https://github.com/Nathani21/floor-control.git
cd floor-control
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
uvicorn app.main:app --reload
```

macOS / Linux:

```
git clone https://github.com/Nathani21/floor-control.git
cd floor-control
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000.

**With real LLM agents:** copy `.env.example` to `.env`, add your OpenRouter key, then run `uvicorn app.main:app --reload --env-file .env` and switch **Agents** to *LLM (OpenRouter)*. Free OpenRouter models allow 50 requests a day without credits; with keyword bids, each answered message costs one request.

## Run the tests and experiments

```
python -m pytest                                   # 350 tests
python -m experiments.run                          # Part 1: central referee, 6 strategies
python -m experiments.part2                        # Part 2: no referee, 6 protocols
python -m experiments.part2 --sweep sense-delay    # how results change with the typing delay
python -m experiments.discuss                      # Part 3: agents replying to each other, 4 rules
```

Results go to `results/` as CSV and Markdown. Add `--help` to any runner for its options.

## How it works

**Part 1: a central referee.** Every human message goes to a floor controller first. It checks whether an agent was addressed by name (`Marcus, …`, `@Julia`, `…, Felix?`), asks each agent for a bid between 0 and 1 (how much it wants to answer), and a strategy decides who may speak. Most strategies grant the floor to one agent or to nobody; this is the classic *waiter* solution to dining philosophers, where a referee who sees everything can rule out collisions. Two strategies deliberately don't: no-control lets everyone answer (the baseline), and random-backoff lets agents whose random delays land within 50 ms of each other both speak.

**Part 2: no referee.** Each agent notices a message after its own reaction time, may wait (backoff), may listen first ("is someone already typing?"), writes for a few seconds, and may give up halfway if it sees that someone else started first. Others only see "Marcus is typing" a short *sense delay* after he starts. Two agents who start within that window can't know about each other, which is exactly how collisions happen on Ethernet.

**Part 3: agents replying to each other.** One human message opens a discussion, and after every reply the other agents compete for the floor again. If two overlap, both stop when they see each other, then try again. How they wait decides what goes wrong:

- **Livelock:** if everyone waits the same fixed time, two agents that collided once start together again, stop together again, and so on. Everyone is busy and nobody speaks.
- **Starvation:** if keener agents always try sooner, the discussion flows, but the least keen agent keeps being passed over.

```
floorcontrol/   pure logic: strategies, controller, the no-referee engine, discussions, metrics, scoring
app/            FastAPI server, WebSocket chat page, OpenRouter client and LLM agents
experiments/    scripted scenarios, topics and the three experiment runners
tests/          350 tests
```

## Results

All results use offline mock agents, so they are free and repeatable (seed 42).

**Part 1: central referee** (specialist agents, 5 scenarios, 3 runs)

| Strategy | Accuracy | Overlap | Silence errors | Unwanted replies |
|---|---|---|---|---|
| addressee-first | 76% | 0% | 0 | 21 |
| bidding | 66% | 0% | 30 | 0 |
| fair-bidding | 66% | 0% | 30 | 0 |
| random-backoff | 66% | 0% | 30 | 0 |
| round-robin | 59% | 0% | 0 | 21 |
| no-control | 0% | 100% | 0 | 21 |

Every strategy that grants the floor to one agent removes overlap entirely; no-control keeps it, by design. Random-backoff can collide in principle, but with keyword bids only one agent usually qualifies, so it shows 0% here. The remaining errors are about *who* should answer: keyword bids stay silent on open questions, while round-robin and addressee-first answer small talk.

**Part 2: no referee** (generalist agents who all want to answer, 4 scenarios, 20 runs, sense delay 0.3 s)

| Protocol | Collisions | Avg wait | Wasted replies per run |
|---|---|---|---|
| free-for-all | 46% | 2.87 s | 0 |
| listen-first | 40% | 2.86 s | 0 |
| listen-and-yield | 0% | 3.22 s | 15.8 |
| random-backoff | 0% | 3.54 s | 4.5 |
| bid-backoff | 0% | 3.57 s | 13.2 |
| central-waiter | 0% | 4.02 s | 0 |

There is no free lunch. Listening alone barely helps, because the blind spot is too wide. Giving up when someone else started first removes collisions but wastes work (for a real model, tokens paid for and thrown away). Backoff cuts that waste but costs time. The referee wastes nothing but is the slowest.

**Sense-delay sweep:** with instant visibility (0 s), listening first is enough (0% collisions). At 0.1 s, 0.3 s and 1 s, listen-first collides 18%, 40% and 46% of the time, while the referee's average wait grows from 3.49 s to 5.32 s.

**Part 3: agents replying to each other** (3 generalist agents, 8 topics, 100 runs, up to 12 replies, sense delay 0.3 s)

| Rule | Livelocked | Starved someone | Replies | Collisions | Seconds per reply |
|---|---|---|---|---|---|
| fixed-retry | 100% | 0% | 0.2 | 19.0 | 3.13 |
| random-retry | 0% | 29.5% | 12.0 | 15.3 | 4.66 |
| bid-first | 0.1% | 59.6% | 12.0 | 11.5 | 5.63 |
| bid-aging | 0% | 0.2% | 12.0 | 9.6 | 5.02 |

*Livelocked* means nobody got the floor for 30 s. *Starved* means an agent that wanted to speak was passed over 5 or more times in a row. Replies and collisions are per discussion.

Random waiting with a range that doubles after each collision (Ethernet's exponential backoff) breaks the livelock, but someone is still starved by bad luck in about 3 discussions in 10. Letting keener agents go first doubles that. Aging, where an agent's bid grows each time it is passed over, almost removes starvation. Livelock doesn't need a slow signal either: with a 0.05 s sense delay, fixed-retry still locks up in 85% of discussions.

### Honest limits

- Part 2 runs in simulated time; the timing values are assumptions, which is why the sweeps are included
- Part 3 assumes agents always have more to say on the topic, and that fixed-retry agents wait exactly the same time. Real agents have some natural jitter, so treat its 100% as the worst case
- Who "should" answer each scripted message is my own judgement
- Redundancy is measured by word overlap, a simple stand-in for meaning
- Mock agents use keyword rules; real LLM runs are limited by the free API quota

## Roadmap

- A live timeline in the chat showing typing, collisions and yields
- Real model delays measured and used in the simulations
- A small live run with real LLM agents

## Credits

Built by Nathan ([@Nathani21](https://github.com/Nathani21)) as a proposed final-year Computer Science project, planned and reviewed PR by PR with AI assistance (Claude) and automated reviews by CodeRabbit. Inspired by Dijkstra's dining philosophers problem and Ethernet's CSMA/CD.

## License

[MIT](LICENSE)
