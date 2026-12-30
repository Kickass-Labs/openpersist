"""Each disturbance of evals/survives.py, with each of our clients, and with openpersist beside an agent."""

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).parent.parent / "evals"))
import survives

SHORT = [case for case in survives.CASES if case is not survives.away_for_long]
OVER_WEBRTC = [survives.speech_while_away, survives.stop_during_five_calls]


@pytest.mark.parametrize(
    ("client", "transport", "cases"),
    [
        ("python", "websocket", SHORT),
        ("web", "websocket", SHORT),
        ("beside", "websocket", SHORT),
        ("python", "webrtc", OVER_WEBRTC),
    ],
)
async def test_a_session_survives(client, transport, cases):
    gate = asyncio.Semaphore(4)  # they mostly wait
    results = await asyncio.gather(*(survives.run(case, client, transport, gate) for case in cases))
    went_wrong = {case.__name__: what for case, (ok, what) in zip(cases, results, strict=True) if not ok}
    assert not went_wrong
