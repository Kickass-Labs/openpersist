"""Does the voice of `openpersist up` say what it is told, on this computer? The speech model that comes with it listens.

    python evals/aloud.py                       # downloads both, about 0.9 GB, unless `openpersist up` has already
    python evals/aloud.py --voice supertonic-3

It says one sentence with each of the ten voices, one at double speed, and one in some other languages.
It fails if more than one word in five is heard as another one in English, or a language comes out silent. Without a
person who listens, it can't tell whether a voice sounds good.
"""

import argparse
import asyncio
import sys
import time
from pathlib import Path

from writing import words, wrong

from openpersist.server import fetch, local
from openpersist.server.engine import EngineError
from openpersist.server.voice import RATE, VOICES, Voice
from openpersist.server.words import Words

SENTENCE = "The hotel in Lisbon costs eighty four dollars and two cents."
OTHERS = {
    "ar": "صباح الخير، كيف حالك اليوم؟",
    "cs": "Dobré ráno, jak se dnes máte?",
    "de": "Guten Morgen, wie geht es Ihnen heute?",
    "es": "Buenos días, ¿cómo está usted hoy?",
    "fa": "صبح بخیر، امروز حال شما چطور است؟",
    "fr": "Bonjour, comment allez-vous aujourd'hui ?",
    "hi": "सुप्रभात, आज आप कैसे हैं?",
    "it": "Buongiorno, come sta oggi?",
    "ko": "안녕하세요, 오늘 기분이 어떠세요?",
    "pt": "Bom dia, como você está hoje?",
    "ru": "Доброе утро, как у вас дела сегодня?",
    "uk": "Доброго ранку, як у вас справи сьогодні?",
    "zh": "早上好，你今天怎么样？",
}


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--voice", choices=local.VOICES, default=local._best_voice())
    p.add_argument(
        "--folder", type=Path, default=local.folder(), help="where `openpersist up` keeps its downloads"
    )
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # Windows can't write some of these words otherwise
    fetcher = fetch.Fetcher()
    aloud = local.speech_model(local.VOICES[a.voice], a.folder, fetcher)
    written = local.speech_model(local.EARS["nemotron-3.5"], a.folder, fetcher)
    voice, ears = Voice("", a.voice, folder=str(aloud)), Words("", "ears", folder=str(written))
    failed = []

    async def hear(text: str, name: str, language: str, speed: float = 1) -> str:
        began = time.perf_counter()
        sound = await voice.say(text, name, language, speed)
        took, seconds = time.perf_counter() - began, len(sound) / 2 / RATE
        following = ears.follow(RATE, language=language)
        following.hear(sound + bytes(RATE))
        following.end(0.5)
        heard = await following.now()
        print(f"{name} {language} {speed:g}x  {seconds:.1f} s, made in {took:.1f} s: {heard}", flush=True)
        if not 0.5 < seconds * speed < 15:
            failed.append(f"{name} {language}: {seconds:.1f} s long")
        return heard

    print(a.voice)
    for name, speed in [*((name, 1) for name in VOICES), ("F1", 2)]:
        heard = words(await hear(SENTENCE, name, "en", speed))
        if wrong(words(SENTENCE), heard) > len(words(SENTENCE)) / 5:
            failed.append(f"{name} at {speed}x: heard {' '.join(heard)!r}")
    for language, text in OTHERS.items():
        try:
            await hear(text, "F1", language)
        except EngineError as e:
            print(f"{language}: {e}")
            if a.voice != "supertonic-3":
                failed.append(language)
    if failed:
        raise SystemExit("Wrong: " + "; ".join(failed))
    print("All right")


if __name__ == "__main__":
    asyncio.run(main())
