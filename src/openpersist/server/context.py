"""What the model is shown: instructions, goal, notes and the last few frames.

The prompt only ever grows at the end, so the model server can reuse its cache, until trimming replaces
the oldest frames with notes. The prompt then changes near the start and its cache is rebuilt once.
"""

from dataclasses import dataclass

from openpersist.actions import INSTRUCTIONS

NOTE_REQUEST = (
    "Do not act now. In one sentence of at most 40 words, note what you have seen so far that matters "
    "for the task and is not already in the notes."
)


@dataclass
class Turn:
    image: str  # data URL
    text: str  # what else happened just before this frame, such as the result of an action
    answer: str = ""


class Context:
    def __init__(self, goal: str, max_frames: int = 6, keep_frames: int = 2, max_notes: int = 20):
        if not 0 < keep_frames < max_frames:
            raise ValueError("keep_frames must be above 0 and below max_frames")
        self.goal = goal
        self.max_frames, self.keep_frames, self.max_notes = max_frames, keep_frames, max_notes
        self.notes: list[str] = []
        self.turns: list[Turn] = []
        self._opening = self._write_opening()
        self._pending: list[str] = []

    def _write_opening(self) -> str:
        notes = "\n".join(f"- {n}" for n in self.notes) or "- none"
        return f"Task: {self.goal}\nNotes on what happened earlier:\n{notes}"

    def tell(self, text: str) -> None:
        """Adds a line that the model sees with the next frame."""
        self._pending.append(text)

    def remember(self, note: str) -> None:
        """Adds a note while a saved session is rebuilt, before its first frame."""
        self._add_note(note)
        self._opening = self._write_opening()

    def _add_note(self, note: str) -> None:
        """A repeat moves to the end, so that one action tried again and again can't push out the rest."""
        self.notes = [n for n in self.notes if n != note][1 - self.max_notes :] + [note]

    def change_goal(self, goal: str) -> None:
        """Rewrites the task at the top too, which costs one rebuild of the cache. The model follows the top."""
        self.goal = goal
        self._opening = self._write_opening()
        self.tell(f"The user changed the task. The task is now: {goal}")

    def add_frame(self, image: str) -> None:
        self.turns.append(Turn(image, "\n".join(self._pending)))
        self._pending.clear()

    def add_answer(self, answer: str) -> None:
        self.turns[-1].answer = answer

    def drop_unanswered(self) -> None:
        """Takes back the last frame after a failed decision, keeping what was said beside it."""
        text = self.turns.pop().text
        if text:
            self._pending.insert(0, text)

    @property
    def is_full(self) -> bool:
        return len(self.turns) >= self.max_frames

    @property
    def should_trim(self) -> bool:
        """True a little before the context is full, so that the note can be written while the session runs."""
        return len(self.turns) >= max(self.keep_frames + 1, self.max_frames - 2)

    def messages(self) -> list[dict]:
        messages = [{"role": "system", "content": INSTRUCTIONS}]
        for i, turn in enumerate(self.turns):
            texts = [t for t in (self._opening if i == 0 else "", turn.text) if t]
            content = [{"type": "text", "text": t} for t in texts]
            content.append({"type": "image_url", "image_url": {"url": turn.image}})
            messages.append({"role": "user", "content": content})
            if turn.answer:
                messages.append({"role": "assistant", "content": turn.answer})
        return messages

    def note_messages(self) -> list[dict]:
        """Asks for a note on everything up to the last answered frame."""
        return self.messages() + [{"role": "user", "content": NOTE_REQUEST}]

    def trim(self, note: str) -> bool:
        """Drops all but the last frames. What was said beside a dropped frame moves into the notes.

        Returns whether the note was new. A repeat is skipped, or a quiet screen would push out older notes.
        """
        dropped, self.turns = self.turns[: -self.keep_frames], self.turns[-self.keep_frames :]
        for turn in dropped:
            for line in filter(None, turn.text.split("\n")):
                self._add_note(line)
        is_new = bool(note) and note not in self.notes
        if is_new:
            self._add_note(note)
        self._opening = self._write_opening()
        return is_new
