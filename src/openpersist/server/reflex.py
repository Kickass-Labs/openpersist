"""Remembers what the model said is so in each picture, and answers for it when the same comes back.

A model that watches says at each look which of a few things are so. It isn't shown what it said before, so the same
picture gets the same answer, and asking again only costs time. Three things can happen with a new picture:

- `Known`: it looks like one that the model judged, everywhere. That answer holds again.
- `Likely`: the same, except in spots that keep changing without changing the answer, such as a clock. It can be acted on
  at once, but the model still has to look: what it waits for may be in one of these spots.
- `None`: something is new, and only the model can tell.

It compares pictures and nothing else, so it never judges something that the model has not seen.
"""

import io
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

WIDEST = 320  # pixels to which a picture is made smaller. In one of 1280, a dot still is one of these
SPOT = 4  # pixels of these on each side of a spot
# Of 255, that a pixel may differ and still look the same. On a screen of 1280 x 720, another digit in small print makes 25
# to 60, and a full stop 18 to 42. A camera in an empty room makes 6 to 12, so there the model mostly has to look.
SAME = 8
MOST = 64  # looks that are remembered
OFTEN = 3  # times that a spot changed while the answer didn't, after which it doesn't count for `Likely`
# The most of the picture that may be such spots. A clock is 0.003 of it. In front of a camera with people it is far more,
# and what was left to compare made 9 of 20 wrong.
FEW = 0.02


@dataclass(eq=False)
class Look:
    picture: np.ndarray
    so: dict[str, bool]


@dataclass(frozen=True)
class Known:
    so: dict[str, bool]


@dataclass(frozen=True)
class Likely(Known):
    look: Look = field(compare=False)


class Reflexes:
    def __init__(self):
        self._about = None
        self._start((0, 0, 3))

    def about(self, what) -> None:
        """What the model was asked, and all it knew besides the picture. With anything else, nothing learned holds."""
        if what != self._about:
            self._about = what
            self._start((0, 0, 3))

    def _start(self, size: tuple) -> None:
        self._size, self._last = size, None
        self._looks: deque[Look] = deque(maxlen=MOST)
        self._changes = np.zeros((size[0] // SPOT, size[1] // SPOT), np.uint32)

    def learn(self, picture: np.ndarray, so: dict[str, bool]) -> None:
        if picture.shape != self._size:
            self._start(picture.shape)
        # The newest answer to the same picture counts.
        others = [look for look in self._looks if _differs(picture, look.picture).any()]
        look = Look(picture, dict(so))
        self._looks = deque([*others, look], MOST)
        if self._last and self._last.so == look.so:
            self._changes += _spots(_differs(picture, self._last.picture))
        self._last = look

    def forget(self, look: Look) -> None:
        self._looks = deque((known for known in self._looks if known is not look), MOST)

    def recall(self, picture: np.ndarray) -> Known | None:
        if picture.shape != self._size:
            return None
        often = self._changes >= OFTEN
        some = often.any() and often.mean() <= FEW
        likely = []
        for look in reversed(self._looks):
            differs = _differs(picture, look.picture)
            if not differs.any():
                return Known(look.so)
            if some and not (_spots(differs) & ~often).any():
                likely.append(look)
        if likely and all(look.so == likely[0].so for look in likely):
            return Likely(likely[0].so, likely[0])
        return None


def read(picture: bytes) -> np.ndarray:
    """A JPEG or PNG, made smaller."""
    with Image.open(io.BytesIO(picture)) as image:
        scale = min(1, WIDEST / max(image.size))
        width, height = (max(SPOT, round(side * scale / SPOT) * SPOT) for side in image.size)
        image.draft("RGB", (2 * width, 2 * height))
        return np.asarray(image.convert("RGB").resize((width, height), Image.Resampling.BOX))


def _differs(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.maximum(a, b) - np.minimum(a, b) > SAME


def _spots(differs: np.ndarray) -> np.ndarray:
    """The spots in which any pixel differs."""
    height, width, colours = differs.shape
    return differs.reshape(height // SPOT, SPOT, width // SPOT, SPOT * colours).any(axis=(1, 3))
