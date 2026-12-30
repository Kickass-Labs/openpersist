"""Calls of functions that run in the background. The session goes on while they run, and tells the model of each result
once, when there is a good moment. `Conversation` decides when that is; this knows what is running and what is done."""


class Background:
    def __init__(self):
        self.running: dict[str, dict] = {}  # calls that have no result yet, by call id
        self._finished: dict[str, str] = {}  # what the model has not been told yet, by call id

    def start(self, call: dict) -> None:
        self.running[call["call_id"]] = call

    def finish(self, call_id: str, output: str) -> None:
        call = self.running.pop(call_id)
        # By name and arguments, because several may run, and the call itself may be long gone from the prompt.
        self._finished[call_id] = f"{call['name']}({call['arguments']}) has finished. Its result:\n{output}"

    def take(self) -> dict[str, str]:
        """What to tell the model now, by call id. It is not given again."""
        news, self._finished = self._finished, {}
        return news

    def drop(self, call_id: str | None) -> None:
        """The client deleted this call, or the model was told of it before the session was restored."""
        self.running.pop(call_id, None)
        self._finished.pop(call_id, None)
