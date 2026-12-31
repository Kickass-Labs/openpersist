"""Makes the wav files in voice/. Only needed for new words.

python voice.py vits-piper-en_US-ljspeech-high
"""

import sys
import wave
from pathlib import Path

import numpy as np
import sherpa_onnx
from job import clips

RATE = 16_000


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    piper = sherpa_onnx.OfflineTtsVitsModelConfig(
        model=str(next(folder.glob("*.onnx"))),
        tokens=str(folder / "tokens.txt"),
        data_dir=str(folder / "espeak-ng-data"),
    )
    voice = sherpa_onnx.OfflineTts(
        sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(vits=piper))
    )
    out = Path(__file__).parent / "voice"
    out.mkdir(exist_ok=True)
    for name, text in clips().items():
        made = voice.generate(text, speed=1.0)
        sound = np.array(made.samples)
        loud = np.flatnonzero(np.abs(sound) > 0.01)  # the length of the file is the length of the words
        sound = sound[loud[0] : loud[-1] + 1]
        at = np.arange(0, len(sound) - 1, made.sample_rate / RATE)
        sound = np.interp(at, np.arange(len(sound)), sound)
        with wave.open(str(out / f"{name}.wav"), "wb") as file:
            file.setparams((1, 2, RATE, 0, "NONE", ""))
            file.writeframes((sound / np.abs(sound).max() * 0.7 * 32767).astype("<i2").tobytes())
