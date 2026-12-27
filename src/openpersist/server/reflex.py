"""Remembers what the model said is so in each picture, and answers for it when the same comes back.

A model that watches says at each look which of a few things are so. It isn't shown what it said before, so the same
picture gets the same answer, and asking again only costs time. Three things can happen with a new picture:

- `Known`: it looks like one that the model judged, everywhere. That answer holds again.
- `Likely`: all that the screens had in common each time that something was so, is there again. The rest may differ: a
  clock, a counter, a list. It can be acted on at once, but the model still has to look: what it waits for may be in the
  rest.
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
TIMES = 2  # that something has to have become so, before what these times had in common says anything
SHARE = 0.9  # of the looks in which it was so, that have to agree on a spot. The others were caught between two screens
ODD = 0.05  # of the looks in which it was not so, that may still have all of it, for the same reason
LEAST = 0.1  # of the picture has to be in common. Two looks at different screens agree on 0.004


@dataclass(eq=False)
class Look:
    picture: np.ndarray
    so: dict[str, bool]
    times: set[int] = field(default_factory=set)  # which times it was so. The answer changed in between
    refutes: bool = False  # it was `Likely` to be otherwise


@dataclass(frozen=True)
class Common:
    """What the pictures have in common in which the same is so."""

    so: dict[str, bool]
    picture: np.ndarray
    spots: np.ndarray  # where they agree

    def fits(self, picture: np.ndarray) -> bool:
        return not (_spots(_differs(picture, self.picture)) & self.spots).any()


@dataclass(frozen=True)
class Known:
    so: dict[str, bool]


@dataclass(frozen=True)
class Likely(Known):
    pass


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
        self._size, self._last, self._times = size, None, 0
        self._looks: deque[Look] = deque(maxlen=MOST)
        self._commons: list[Common] = []

    def learn(self, picture: np.ndarray, so: dict[str, bool], guess: Likely | None = None) -> None:
        """`guess` is what was acted on, if the model looked only then."""
        if picture.shape != self._size:
            self._start(picture.shape)
        if self._last != so:
            self._times += 1
        self._last = dict(so)
        look = Look(picture, dict(so), {self._times}, guess is not None and guess.so != so)
        others = []
        for old in self._looks:
            if _differs(picture, old.picture).any():
                others.append(old)
            elif old.so == so:
                look.times |= old.times
                look.refutes |= old.refutes
        # The newest answer to the same picture counts.
        self._looks = deque([*others, look], MOST)
        self._commons = [c for so in self._answers() if (c := self._common(so))]

    def _answers(self) -> list[dict[str, bool]]:
        """In which something is so. Nothing has to happen at once when nothing is."""
        answers = []
        for look in self._looks:
            if any(look.so.values()) and look.so not in answers:
                answers.append(look.so)
        return answers

    def _common(self, so: dict[str, bool]) -> Common | None:
        """If it tells the pictures in which this is so from the others."""
        looks = [look for look in self._looks if look.so == so]
        others = [look for look in self._looks if look.so != so]
        if not others or len(set().union(*(look.times for look in looks))) < TIMES:
            return None
        some = np.stack([look.picture for look in looks[:: len(looks) // 16 + 1]])  # all of them take 0.1 s
        middle = np.sort(some, axis=0)[len(some) // 2]
        agree = sum((~_spots(_differs(look.picture, middle))).astype(int) for look in looks)
        common = Common(so, middle, agree >= SHARE * len(looks))
        if common.spots.mean() < LEAST:
            return None
        odd = [look for look in others if common.fits(look.picture)]
        return None if len(odd) > ODD * len(others) or any(look.refutes for look in odd) else common

    def recall(self, picture: np.ndarray) -> Known | None:
        if picture.shape != self._size:
            return None
        for look in reversed(self._looks):
            if not _differs(picture, look.picture).any():
                return Known(look.so)
        likely = [common for common in self._commons if common.fits(picture)]
        return Likely(likely[0].so) if len(likely) == 1 else None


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
