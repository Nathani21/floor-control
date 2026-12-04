# floor-control

A floor controller for multi-agent LLM chat: it decides which AI speaks next, or none, so agents stop talking over each other.

When several AI agents share one conversation, every agent replies to every message at once. This project treats the conversational floor as a shared resource, like the forks in the dining philosophers problem, and compares strategies for handing it out: round-robin, addressee-first, bidding, fair bidding and CSMA-style random backoff.

Graduation project. Work in progress.

## License

MIT
