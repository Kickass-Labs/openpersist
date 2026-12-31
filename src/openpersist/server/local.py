"""`openpersist up`: the service and a model on this computer, with nothing else to install or start.

A model that Ollama, LM Studio, vLLM or llama.cpp already offers here is used where it is; platforms.py finds it.
Otherwise the model runs in a llama.cpp of our own, which has ready-made programs for Windows, macOS and Linux. The
first start downloads that and the model. Sessions are saved in one file.
"""

import argparse
import asyncio
import ctypes
import importlib.util
import logging
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import zipfile
from collections.abc import Awaitable, Callable, Coroutine
from contextlib import AbstractAsyncContextManager, asynccontextmanager, suppress
from dataclasses import dataclass
from functools import partial
from math import inf
from pathlib import Path

import httpx

from openpersist import agents
from openpersist.listed import LISTED
from openpersist.server import fetch, platforms, relay
from openpersist.server.app import Service
from openpersist.server.door import door
from openpersist.server.engine import CONTEXT, ENOUGH, EngineError, LlamaCpp, ModelServer, Starting, http_to
from openpersist.server.platforms import Found, Problem
from openpersist.server.store import FileStore
from openpersist.server.voice import Voice
from openpersist.server.words import TinyWords, Words

log = logging.getLogger(__name__)

BUILD = "b13636"  # of llama.cpp; the one that our tests with real models used
RELEASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}"
# Its files, with their size and SHA-256. They are here because GitHub only answers 60 questions about releases an hour
# for a whole office or VPN. The workflow "up" prints them for another BUILD.
PROGRAMS = {
    f"llama-{BUILD}-bin-macos-arm64.tar.gz": (
        17_904_741,
        "a594ef242938f86ce41a4bab8c958d1a3256e3db94d207e63050c40370c064b4",
    ),
    f"llama-{BUILD}-bin-ubuntu-vulkan-x64.tar.gz": (
        29_495_405,
        "3bf050c0099229be0faef2627cf56e345a7c101e05122d2d0cc6abb7c1c19b7c",
    ),
    f"llama-{BUILD}-bin-ubuntu-vulkan-arm64.tar.gz": (
        24_923_981,
        "600d60ae26529885c207fda6146c8db98d0602ef1191fbedf8343d926e3bcd52",
    ),
    f"llama-{BUILD}-bin-win-vulkan-x64.zip": (
        31_155_240,
        "53b2798a10f5a336992037d8801986596dfb0050c068c7cfff16e9ee789596eb",
    ),
    f"llama-{BUILD}-bin-win-cpu-arm64.zip": (
        15_588_206,
        "a9e37fcdfeb81cc3ec3ef8737c7503f2e3716f079943f0acefbaad35c88ce798",
    ),
    f"llama-{BUILD}-bin-win-cuda-12.4-x64.zip": (
        409_745_269,
        "4fe46c186de34e3cbaa6388fa358d7e5dfb065726079c7313e07e6f11b176509",
    ),
    f"llama-{BUILD}-bin-win-cuda-13.5-x64.zip": (
        241_016_395,
        "53e9978f461657c3b3623b2e5e9886f7825e7ee841f779ee500d4cc8003f6a4b",
    ),
    f"llama-{BUILD}-bin-win-cuda-13.5-arm64.zip": (
        228_073_308,
        "775bb57827f21e93ac7586c36db13c7b298924ad7e356523f9b38597661f6872",
    ),
    "cudart-llama-bin-win-cuda-12.4-x64.zip": (
        391_443_627,
        "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
    ),
    "cudart-llama-bin-win-cuda-13.5-x64.zip": (
        426_314_199,
        "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
    ),
    "cudart-llama-bin-win-cuda-13.5-arm64.zip": (
        278_821_062,
        "f89e7b2457f627d052dd99f42205ddfd01964454809754cdc649cffc74320dca",
    ),
}
ROOM = 3  # GB beside the model's own that the fast way takes, with some to spare
BESIDE = 1.5  # GB beside the model's own that it needs at least
# At once. The model answers them in turn; more than one is for programs that were just restarted.
SESSIONS = 4
WAKES_IN, PAUSE = 300, 3  # seconds that a sleeping model server has to start, and between asking it
SPARE = 1  # GB that stay free on the disk after a model was downloaded; the speech model needs some of it
SILENCE = 120  # seconds until the model is asked again; without a good card, one picture can take a minute


@dataclass(frozen=True)
class Model:
    weights: str | Path  # on Hugging Face, as llama.cpp takes it, or a file that is already here
    download: int  # GB, roughly
    hears: bool | None  # None: llama.cpp says so once it runs
    memory: int | None = None  # GB that belong on the graphics card, if it isn't all of the download
    flags: tuple[str, ...] = ()  # what llama.cpp needs for this model alone
    thoughts: int = 0  # tokens that it may think before each answer
    helper: float = 0  # GB of the small model that guesses its next words

    @property
    def size(self) -> float:
        """The GB of it that the graphics card should hold."""
        if isinstance(self.weights, Path):
            return self.weights.stat().st_size / 1e9
        return self.memory or self.download


MODELS = {
    name: Model(
        about["weights"],
        about["download"],
        about["hears"],
        about.get("memory"),
        tuple(about.get("flags", ())),
        about.get("thoughts", 0),
        about.get("helper", 0),
    )
    for name, about in LISTED.items()
}


@dataclass(frozen=True)
class SpeechModel:
    folder: str  # as sherpa-onnx publishes it
    repository: str  # on Hugging Face, where its maker has the files one by one; unpacking them took a minute
    commit: str
    files: dict[str, tuple[int, str]]  # with their size and SHA-256
    language: str = ""  # TinyASR has to be told, and is on GitHub

    def url(self, name: str) -> str:
        if self.language:
            return f"https://raw.githubusercontent.com/{self.repository}/{self.commit}/{name}"
        return fetch.on_hub(self.repository, self.commit, name)

    @property
    def size(self) -> int:
        return sum(size for size, _ in self.files.values())


def _tiny(language: str, languages: str, size: int, sha256: str) -> SpeechModel:
    """TinyASR in one of its packs. A language is in the pack where it had the fewest wrong words."""
    files = {
        f"models/{languages}.tzf.gz": (size, sha256),
        "models/silero_vad.onnx.gz": (
            1_936_861,
            "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13",
        ),
        "web/tinyasr-relaxed.wasm": (
            881_201,
            "02f5b68c069a71596817992adfdfeb1657e979b39fdb9463c48ecbef7acf1e1d",
        ),
    }
    commit = "c2e03f26442ab2e4b9e14c3919a85eede2f86d84"
    return SpeechModel(f"tinyasr-{languages}", "dkaraush/tinyasr", commit, files, language)


FR_DE = "fr-de", 32_274_593, "bad824503ae2250abab9004e36e863746e540209e01200a2294314e185a6b226"

# What writes speech down, so that every model gets it as text. The first two are NVIDIA's, the others Telegram's.
EARS = {
    "nemotron-3.5": SpeechModel(  # finds out by itself which of 28 languages is spoken
        "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11",
        "csukuangfj2/sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11",
        "ab43d895f5985b1bbab8b6eac8607fcdc05343f3",
        {
            "tokens.txt": (131_440, "729cc103155bafa785f9cd45746cd41cabe97eab7182fc04d594129587958f8a"),
            "joiner.int8.onnx": (
                9_504_438,
                "4101c7c679a0bc30483794b27a059e34e79232aa2068d78d51231a22c8b0d7ce",
            ),
            "decoder.int8.onnx": (
                14_978_075,
                "19f9c98fc6d0a2c33a65a43b36fdb2e914c26c0aa9764be3aebc502a1e982fb0",
            ),
            "encoder.int8.onnx": (
                657_601_403,
                "012e9321373af99021415e0b0eb3ec827b4be3153be6f30d9b448fe65e896e68",
            ),
        },
    ),
    "fastconformer": SpeechModel(  # English only, and lighter
        "sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-80ms-int8",
        "csukuangfj/sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-80ms-int8",
        "3fafd319033af1c552e7bc8394f7258afdce91b0",
        {
            "tokens.txt": (11_896, "1071e9646744a026b734cea4182291d9889e330a9d94a4f0d6c6e934f3d9533d"),
            "joiner.int8.onnx": (
                1_408_182,
                "67f4291dc170fd06b3695a8511f5199fd5965ee3c77cfbd59afc10e145f173f2",
            ),
            "decoder.int8.onnx": (
                3_955_863,
                "76eec598da07c204747a859a723b99077ef0bbdc19ef4b3f51eb43275662475d",
            ),
            "encoder.int8.onnx": (
                131_507_579,
                "8b982c67b45e3b735d3fee49a4fea525b3149b450ba437f4c8a933f4aa6744c0",
            ),
        },
    ),
    "tinyasr-en": _tiny(
        "en", "en-ru-uk", 33_400_935, "5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53"
    ),
    "tinyasr-es": _tiny(
        "es", "en-es-it-pt", 32_201_841, "7f2dcfcf16abd076769291aff538afa48ae08697c1ec69b90c7b9896f28b2e20"
    ),
    "tinyasr-fr": _tiny("fr", *FR_DE),
    "tinyasr-de": _tiny("de", *FR_DE),
}


# What says the answers aloud. Pokka is Apache 2.0, and its voices are CC0 or CC BY. Supertonic is made by Supertone. Its
# license, OpenRAIL-M, allows commercial use and forbids harmful uses.
VOICES = {
    "pokka-mini": SpeechModel(  # 14 languages
        "pokka-mini-1.1-q8",
        "bgub/pokka",
        "1d01f1defb43f71f35869675f0dd00be3a366ed1",
        {
            "pokka-mini-q8/assets/LICENSES.md": (
                1_729,
                "d5898d84283c4c819a9fd378bc82f52bda6e7d1181421c2a082b26755b1969c5",
            ),
            "pokka-mini-q8/assets/READINGS-LICENSES.txt": (
                2_691,
                "8b7ba498bd23943bc21c371ff73086cb40c43b8261a3012d3488975e7a368b53",
            ),
            "pokka-mini-q8/assets/en_gb.json.gz": (
                1_425_942,
                "d428710d59953a0025471750112ba8c60f2e9c355d6127cc3341d49097242a55",
            ),
            "pokka-mini-q8/assets/en_pos.bin.gz": (
                1_217_674,
                "bc01b62dbef62ebc5620f0b43671598dd4b2543bba663fc7e4ff4c46a21f5327",
            ),
            "pokka-mini-q8/assets/en_us.json.gz": (
                1_347_651,
                "321b89f9cb51f374bee52c06d29a12af8bace6319266568d37c61185163f99b0",
            ),
            "pokka-mini-q8/assets/fr_ipa.json.gz": (
                1_087_353,
                "48d90776a0cbcf27e947a4a48f24c73117ae3a2aba37d53ea1568740a9e3dae9",
            ),
            "pokka-mini-q8/assets/ru_stress.json.gz": (
                2_319_790,
                "c90d5eb5144d828b1ba92b423ead39d18c765eef3060e3345f5afb5688539901",
            ),
            "pokka-mini-q8/assets/zh_phrases.json.gz": (
                1_803_247,
                "b96fcd897a3e9c58260b51afbac017f6c9994fb1e1851205fc45f6a199a97837",
            ),
            "pokka-mini-q8/config.json": (
                1_687,
                "315296e750449ce832c087687698a7d61ffd7b29407d9e45d9b91c1812931cdf",
            ),
            "pokka-mini-q8/frontend-pin.json": (
                22_034,
                "a3079a793bba5eaf3c02d3e2b0283503d0d7a0dc83861bd37286e7e7d1cd40b1",
            ),
            "pokka-mini-q8/model.safetensors": (
                151_480_484,
                "67bc4bab4f51d418e4252bb4cdacfe4f68e52df6de38977519cc12731d7d869c",
            ),
            "pokka-mini-q8/tokenizer-v5.json": (
                961_201,
                "631b948cc618319785a833f1d210b2d4c4278e7a2690cc0d559578e771036b46",
            ),
            "pokka-mini-q8/voices/ATTRIBUTION.md": (
                7_961,
                "17b1ce618419fe2aa438b66138e4d65997b3bfd3c0bc01f5ea571c72f81e836a",
            ),
            "pokka-mini-q8/voices/presets/ar.safetensors": (
                8_624,
                "7cd2e8bf1fd64ee7e47c80219743727228f167bb92a3137eaad19eb292c3b87d",
            ),
            "pokka-mini-q8/voices/presets/cs.safetensors": (
                8_600,
                "5d13434450fb7aec5ecc6e247b5f42595e785e9e1e0914864de981dba593e779",
            ),
            "pokka-mini-q8/voices/presets/de.safetensors": (
                8_064,
                "ae3b7cd063d6e46017d70959df4f44ddc490850fa3519c76105e3f3490f08949",
            ),
            "pokka-mini-q8/voices/presets/en-au-m.safetensors": (
                8_608,
                "55945123010e36f855275dfdda94ac04ca15f609497daad2ef555a25b3fef396",
            ),
            "pokka-mini-q8/voices/presets/en-gb-f.safetensors": (
                8_608,
                "a751f195ef83bce4785d766a00def0a60134a8dc4699115de21ad01098ae3497",
            ),
            "pokka-mini-q8/voices/presets/en-gb-m.safetensors": (
                8_608,
                "4c4d727291d330dc415f79d0b247a0d00ca6677477eb75eb9fc30677f5159f1f",
            ),
            "pokka-mini-q8/voices/presets/en-gb-m2.safetensors": (
                8_608,
                "151a3a720d9350896836b28ef1ecafd3e61956b8bc072d43d31fbe1b6c9925b1",
            ),
            "pokka-mini-q8/voices/presets/en-gb-m3.safetensors": (
                6_296,
                "bf5104d9a2a7984f06797330b73848f049da648324b34b21afc5704e338b7d2c",
            ),
            "pokka-mini-q8/voices/presets/en-intl-f.safetensors": (
                8_608,
                "46e70765937a0d45d8a5e59133f45fec5f53676e48c603828c97f83a7b5c13b8",
            ),
            "pokka-mini-q8/voices/presets/en-intl-m.safetensors": (
                8_616,
                "2882f57827e82754390c290779cac03889acde3407a97132f44e582796eab0b5",
            ),
            "pokka-mini-q8/voices/presets/en-us-f.safetensors": (
                8_608,
                "be449ded6dae9556589dde9accdc56328596982e68df619246ee73a526fd2989",
            ),
            "pokka-mini-q8/voices/presets/en-us-f2.safetensors": (
                8_616,
                "b47676c4fb205cb32ae8b869f8787d30d54c2ded50cd62e2a0730eb6b257ab5a",
            ),
            "pokka-mini-q8/voices/presets/en-us-m.safetensors": (
                7_112,
                "c6087d75fbc9541d9a7697be533c83bc1f32cb2960104d879ecab9a6cdc207f5",
            ),
            "pokka-mini-q8/voices/presets/en-us-m2.safetensors": (
                8_616,
                "602350dde103ab48ba053445220bbbf92c23f1a3854cf4f312ee56c93b738247",
            ),
            "pokka-mini-q8/voices/presets/es-m.safetensors": (
                8_624,
                "9ab9640f3fac9adf05f9907c8b01f0c81a928f1fac09db6e4378f669cabfc6f1",
            ),
            "pokka-mini-q8/voices/presets/es.safetensors": (
                8_624,
                "287ce6401fcf41cd360a6396a89200ef327c99a036b8200f37f299bf1df0113c",
            ),
            "pokka-mini-q8/voices/presets/fa.safetensors": (
                8_568,
                "a833a0831d6aead58444c5a7dd1129a2ea5dec3543ac988719a14bff5df32ee4",
            ),
            "pokka-mini-q8/voices/presets/fr.safetensors": (
                8_056,
                "a58e1569d61615b6ee6ae48aa056803d665b25b8410e0bbcf7aaa403a100d006",
            ),
            "pokka-mini-q8/voices/presets/hi-m.safetensors": (
                8_584,
                "e64ce90eedf07c4950ccc3dd25dc087e1619e18a4f05e0ba82c3fad12e0a6d56",
            ),
            "pokka-mini-q8/voices/presets/hi.safetensors": (
                8_592,
                "143362e6ece2635639f54adcc57bd1920c9fe2497087d3bccb70d70b7a67762b",
            ),
            "pokka-mini-q8/voices/presets/it.safetensors": (
                8_616,
                "679f524fe0769eb3428b3fc3ad2fe53ce3591c514bb44804a65a704597390140",
            ),
            "pokka-mini-q8/voices/presets/ja-f.safetensors": (
                8_616,
                "5329c32d0710a25a4c457f90adb0cb001a443514fc9cad785f3f3724ceac2c0f",
            ),
            "pokka-mini-q8/voices/presets/ja.safetensors": (
                8_624,
                "8f2c217fc7eee69649d3f1cc82cb0aa01ac18f4c01e96ca7f800b06b128bdce1",
            ),
            "pokka-mini-q8/voices/presets/ko-f.safetensors": (
                7_344,
                "92e967f29a475d6794d9d37f1828f2fa189dc04b0da66957182defb7d3fd5459",
            ),
            "pokka-mini-q8/voices/presets/ko.safetensors": (
                8_616,
                "25680205d3c3cdc4ff418db7b933719a036a5147e675441df437c59316688881",
            ),
            "pokka-mini-q8/voices/presets/pt.safetensors": (
                8_624,
                "aa40e47ef166b881b024610d92178f53052787a0915748ae0533231f1c4d0fee",
            ),
            "pokka-mini-q8/voices/presets/ru-f.safetensors": (
                8_624,
                "2f5ef3e780ac2237c9b8bbee7a078979db67bf267f956a0d16363f615a2fd3c6",
            ),
            "pokka-mini-q8/voices/presets/ru.safetensors": (
                8_616,
                "dfd2c49b874690cab695c092841577facddf1063d36a2c009642852f34d17783",
            ),
            "pokka-mini-q8/voices/presets/uk.safetensors": (
                8_584,
                "535c1d68a21f67aa22550fc5009871597b36f57b7b258ac15d2e036ee54f4099",
            ),
            "pokka-mini-q8/voices/presets/zh.safetensors": (
                8_584,
                "ac9671f4f53fc58dc59d0d48b495043d9fea882678dc3a10547a15b78a501b2f",
            ),
            "pokka-mini-q8/voices/voices.json": (
                19_620,
                "59790571d77d2a0755769f8ffa9c86dd56fbc0e2f5da89b153944ced31081058",
            ),
        },
    ),
    "supertonic-3": SpeechModel(  # 31 languages
        "sherpa-onnx-supertonic-3-tts-int8-2026-05-11",
        "csukuangfj2/sherpa-onnx-supertonic-3-tts-int8-2026-05-11",
        "cca5a0e6c96e1d2c720986bf7e75fcc81dee3ae4",
        {
            "tts.json": (8_253, "42078d3aef1cd43ab43021f3c54f47d2d75ceb4e75f627f118890128b06a0d09"),
            "voice.bin": (517_168, "67d5209b0ee8ce6c74105ffbe12fe6a7628aea3b4ba2fcb308a4a67938a93ce8"),
            "unicode_indexer.bin": (
                262_144,
                "8402ca48e5189a8950138580b0fff64db6f072f24ac07cd54ba8b2fbb9883b30",
            ),
            "duration_predictor.int8.onnx": (
                3_700_147,
                "c3eb91414d5ff8a7a239b7fe9e34e7e2bf8a8140d8375ffb14718b1c639325db",
            ),
            "text_encoder.int8.onnx": (
                36_416_150,
                "c7befd5ea8c3119769e8a6c1486c4edc6a3bc8365c67621c881bbb774b9902ff",
            ),
            "vocoder.int8.onnx": (
                25_991_073,
                "e923d60f53f95eb1ce235f1dc33ec56d9c057823c96fa6f8acf98f32b0da6152",
            ),
            "vector_estimator.int8.onnx": (
                78_400_833,
                "20cd86fa5c6effedfda0e7cffe5b0569ca401c440a0c3a1d72bf39286c0db3fd",
            ),
        },
    ),
}


def find(name: str) -> tuple[str, Model] | None:
    """One of ours by its name, or a .gguf file by its path. Gives what programs call it, and the model."""
    if name in MODELS:
        return name, MODELS[name]
    file = Path(name).expanduser()
    if file.suffix == ".gguf" and file.is_file():
        # Not where a link leads: Hugging Face keeps links side by side, and the files elsewhere under other names.
        return file.stem, Model(file.absolute(), 0, hears=None)
    return None


BIG, MIDDLE = 15, 7.5  # GB; NVIDIA cards sold with 16 and 8 say a little less


@dataclass(frozen=True)
class Computer:
    system: str  # Windows, Darwin or Linux
    arm: bool
    gpu: str = ""  # the name of an NVIDIA card, or Apple's chip
    memory: float = 0  # GB that the GPU can use; 0 if we can't tell
    cuda: tuple[int, ...] = ()  # the newest version that the driver takes
    free: float = 0  # GB of the memory that nothing else uses now

    def model(self) -> str:
        """The best model that leaves room for what else is open."""
        # A Mac's memory is for everything that runs, and not only for the model.
        big, middle = (24, 16) if self.system == "Darwin" else (BIG, MIDDLE)
        if self.memory >= big:
            return "gemma-4-12b"
        return "gemma-4-e4b" if self.memory >= middle else "gemma-4-e2b"

    def fits(self, size: float) -> bool:
        """Whether a model of this many GB can answer soon. An unknown card is taken for a small one."""
        memory = (
            self.memory / 2 if self.system == "Darwin" else self.memory
        )  # a Mac shares it with everything
        return size + BESIDE <= (memory or 8)

    def files(self) -> list[str]:
        """The files of llama.cpp that this computer needs, the program itself first."""
        arch = "arm64" if self.arm else "x64"
        if self.system == "Darwin":
            if not self.arm:
                raise Problem("Macs with an Intel chip are too slow for this.")
            return [f"llama-{BUILD}-bin-macos-arm64.tar.gz"]
        if self.system == "Windows":
            if self.cuda >= (12, 4):
                name = f"bin-win-cuda-{'13.5' if self.cuda >= (13, 5) or self.arm else '12.4'}-{arch}.zip"
                return [f"llama-{BUILD}-{name}", f"cudart-llama-{name}"]
            if self.arm:
                return [f"llama-{BUILD}-bin-win-cpu-arm64.zip"]
            return [f"llama-{BUILD}-bin-win-vulkan-x64.zip"]  # cards from AMD and Intel, or none
        return [f"llama-{BUILD}-bin-ubuntu-vulkan-{arch}.tar.gz"]


def this_computer() -> Computer:
    system, arm = platform.system(), platform.machine().lower() in ("arm64", "aarch64")
    if system == "Darwin":
        memory = int(_output("sysctl", "-n", "hw.memsize") or 0) / 2**30
        return Computer(
            system, arm, _output("sysctl", "-n", "machdep.cpu.brand_string"), memory, free=memory / 2
        )
    cards = _output(
        "nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"
    )
    if not cards:
        return Computer(system, arm)
    # With several cards, llama.cpp shares the model between them. The first one is enough to choose by.
    name, memory, free = cards.splitlines()[0].rsplit(",", 2)
    said = re.search(r"CUDA[\w ]*Version\s*:\s*(\d+)\.(\d+)", _output("nvidia-smi"))
    cuda = (int(said[1]), int(said[2])) if said else ()
    return Computer(system, arm, name.strip(), float(memory) / 1024, cuda, float(free) / 1024)


def _output(*command: str) -> str:
    try:
        done = subprocess.run(
            command, check=False, capture_output=True, text=True, errors="replace", timeout=20
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


def folder() -> Path:
    """Where downloads and saved sessions go, unless told otherwise."""
    home = Path.home()
    match platform.system():
        case "Windows":
            return Path(os.environ.get("LOCALAPPDATA") or home / "AppData/Local") / "openpersist"
        case "Darwin":
            return home / "Library/Application Support/openpersist"
    return Path(os.environ.get("XDG_DATA_HOME") or home / ".local/share") / "openpersist"


# llama.cpp


def llama_server(computer: Computer, home: Path, fetcher: fetch.Fetcher) -> Path:
    """The program that runs the model: ours if it was downloaded before, or else a new download."""
    wanted = computer.files()
    kind = re.sub(r"\W+", "-", re.sub(r"\.\d+", "", wanted[0].partition("-bin-")[2]))
    place = home / "llama.cpp" / f"{BUILD}-{kind}"
    if not place.exists():
        place.parent.mkdir(parents=True, exist_ok=True)
        # This stays when the download is stopped, so that the next start goes on from there.
        archives = place.with_name("unfinished-" + place.name)
        size = max(0, sum(PROGRAMS[name][0] for name in wanted) - _size(archives))
        print(f"Downloading llama.cpp, which runs the model ({size / 1e6:.0f} MB)", flush=True)
        with tempfile.TemporaryDirectory(dir=place.parent) as unfinished:
            unpacked = Path(unfinished) / "unpacked"
            unpacked.mkdir()
            for name in wanted:
                file = fetch.File(f"{RELEASE}/{name}", *PROGRAMS[name], name)
                _unpack(fetcher.get(file, archives / name), unpacked)
            unpacked.rename(place)  # only now, so that a download that broke off is not taken for a whole one
        shutil.rmtree(archives, ignore_errors=True)
    name = "llama-server.exe" if computer.system == "Windows" else "llama-server"
    program = next(place.rglob(name), None)
    if program is None:
        raise Problem(f"{place} has no {name}. Delete that folder and try again.")
    return program


def _see_that_it_runs(program: Path, computer: Computer) -> None:
    """Says what a bare Linux lacks before a download of several GB, and not after it. Without Vulkan, llama.cpp would
    leave the graphics card alone and say nothing."""
    if computer.system != "Linux":
        return
    try:
        said = subprocess.run(
            [program, "--list-devices"],
            check=False,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        log.info("llama.cpp was not asked for its devices: %r", e)
        return
    if "libgomp" in said.stderr and said.returncode:
        raise Problem("llama.cpp needs two small packages: sudo apt install libgomp1 libvulkan1")
    if (
        computer.gpu
        and said.returncode == 0
        and "(none)" in said.stdout
        and not os.environ.get("LLAMA_ARG_DEVICE")
    ):
        raise Problem(
            f"The {computer.gpu} can't be used yet, because Vulkan doesn't find it: sudo apt install libvulkan1\n"
            "If that is there already, `openpersist docs problems` says what else it can be."
        )


def speech_model(model: SpeechModel, home: Path, fetcher: fetch.Fetcher) -> Path:
    """The folder of a model that writes speech down, downloaded if it isn't here yet."""
    place = home / "speech" / model.folder
    if not place.exists():
        unfinished = place.with_name("unfinished-" + model.folder)
        for name, about in model.files.items():
            fetcher.get(fetch.File(model.url(name), *about, name), unfinished / name)
        unfinished.rename(place)
    return place


def _unpack(archive: Path, to: Path) -> None:
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            z.extractall(to)
    else:
        with tarfile.open(archive) as t:
            t.extractall(to, filter="data")


# Gemma 4 looks back over a short window in most of its layers, and llama.cpp keeps no more than that. So it reads
# about 1,000 tokens again for every answer, unless it is told to keep everything. On an RTX 4080 a call then began
# after 0.12 s instead of 0.3 s, for 2 GB more. Half the precision for what is kept saves another 2 GB.
FAST = ["--swa-full", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]


# Gemma 4 comes with a small model that guesses the next few words, and the big one only checks them, all at once. On an RTX 4080 a click took 0.22 s instead of 0.36. llama.cpp finds the file beside the model's.
HELPED = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4"]


def helps(computer: Computer, model: Model) -> bool:
    """Whether to load the small model too. We only measured it on NVIDIA cards, and it needs room beside the rest."""
    card = computer.system != "Darwin" and bool(computer.gpu)
    return card and bool(model.helper) and computer.free >= _fast_from(model) + model.helper


def _fast_from(model: Model) -> float:
    """The GB that have to be free for it."""
    return model.size + ROOM


def reads_ahead(computer: Computer, model: Model) -> bool:
    """Whether reading each picture as it arrives is worth it, if nobody said. It keeps an RTX 4080 busy for a fifth of
    the time, but a laptop for most of it."""
    big = computer.system != "Darwin" and bool(computer.gpu) and computer.memory >= BIG
    return big and computer.free >= _fast_from(model)


def command(program: Path | str, model: Model, port: int, free: float, helped: bool = False) -> list[str]:
    if isinstance(model.weights, Path):
        eyes = next(iter(sorted(model.weights.parent.glob("*mmproj*.gguf"))), None)
        if eyes is None:
            raise Problem(f"To see, {model.weights.name} needs its mmproj file in the same folder.")
        files = ["-m", str(model.weights), "--mmproj", str(eyes)]
    else:
        files = ["-hf", model.weights]
    return [
        *(str(program), *files, "--host", "127.0.0.1", "--port", str(port), "--jinja"),
        *model.flags,
        # The second place is for writing down speech. In the only one, that would make the model forget the session.
        *("--ctx-size", str(CONTEXT), "--parallel", "2", "--kv-unified"),
        *(FAST if free >= _fast_from(model) else []),
        *(HELPED if helped else []),
        *("--cache-ram", "0"),  # it would keep old prompts in the computer's own memory, up to 8 GB
        "--no-ui",
    ]


def _ends_with_us(process: subprocess.Popen) -> None:
    """On Windows, a program that is ended from outside can't stop what it started: the model would stay on the graphics
    card. Windows ends all programs of a job when the last handle to it is gone, and that goes with us."""
    if sys.platform != "win32":
        return
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = ctypes.c_void_p
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    kernel.SetInformationJobObject.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    kernel.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    job = kernel.CreateJobObjectW(None, None)  # never closed by us
    limits = _JobLimits(flags=0x2000)  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not (
        job
        and kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
        and kernel.AssignProcessToJobObject(job, int(process._handle))
    ):
        log.warning("The model may outlive this program: Windows error %s", ctypes.get_last_error())


class _JobLimits(ctypes.Structure):
    """JOBOBJECT_EXTENDED_LIMIT_INFORMATION"""

    _fields_ = [
        ("times", ctypes.c_int64 * 2),
        ("flags", ctypes.c_uint32),
        ("working_set", ctypes.c_size_t * 2),
        ("processes", ctypes.c_uint32),
        ("affinity", ctypes.c_size_t),
        ("classes", ctypes.c_uint32 * 2),
        ("io", ctypes.c_uint64 * 6),
        ("memory", ctypes.c_size_t * 4),
    ]


class ModelProcess:
    """llama.cpp, started again if it stops."""

    def __init__(self, command: list[str], url: str, home: Path):
        self.command, self.url = command, url
        self.log, self.weights = home / "model.log", _weights(home)
        self._process: subprocess.Popen | None = None

    def _start(self) -> None:
        with self.log.open("wb") as out:
            self._process = subprocess.Popen(
                self.command,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                env=os.environ | {"LLAMA_CACHE": str(self.weights)},
            )
        _ends_with_us(self._process)

    async def ready(self) -> None:
        """Starts it, and waits until the model is loaded. Says how the download goes."""
        self.weights.mkdir(parents=True, exist_ok=True)
        before, shown, waited = _size(self.weights), 0.0, 0
        self._start()
        async with http_to(self.url) as http:
            while True:
                with suppress(httpx.HTTPError):
                    if (await http.get("/health", timeout=5)).status_code == 200:
                        return
                if self._process.poll() is not None:
                    if (
                        HELPED[0] in self.command
                    ):  # its file can't be downloaded now, or the card is fuller than it said
                        print("Starting again without the small model that makes answers faster.", flush=True)
                        at = self.command.index(HELPED[0])
                        self.command = self.command[:at] + self.command[at + len(HELPED) :]
                        self._start()
                        continue
                    raise Problem(f"The model could not be started:\n{self.last_words()}")
                await asyncio.sleep(1)
                waited += 1
                if waited % 10 == 0 and (now := _size(self.weights) - before) > shown:
                    shown = now
                    print(f"  {shown / 1e9:.1f} GB downloaded", flush=True)

    async def keep_running(self) -> None:
        while True:
            await asyncio.sleep(1)
            if self._process.poll() is not None:
                print(f"The model stopped, so it is started again. {self.log} says why.", flush=True)
                self.log.replace(self.log.with_name("model-stopped.log"))
                self._start()
                await asyncio.sleep(5)  # so that one that can't run is not started all the time

    def stop(self) -> None:
        if self._process and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(10)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()

    async def answers(self) -> bool:
        async with http_to(self.url) as http:
            with suppress(httpx.HTTPError):
                return (await http.get("/health", timeout=5)).is_success
        return False

    def last_words(self) -> str:
        last = self.log.read_text(encoding="utf-8", errors="replace").splitlines()[-8:]
        return "\n".join([*last, f"More in {self.log}"])


def _weights(home: Path) -> Path:
    return Path(os.environ.get("LLAMA_CACHE") or home / "models")


def _is_here(model: Model, place: Path) -> bool:
    """Whether llama.cpp has downloaded it before. It keeps each model as Hugging Face's own tools do."""
    repository, kind = model.weights.split(":")
    snapshots = place / f"models--{repository.replace('/', '--')}" / "snapshots"
    parts = list(snapshots.glob(f"*/**/*{kind}-*-of-*.gguf"))  # a big one comes in several files
    whole = parts and len({file.name for file in parts}) == int(parts[0].stem.rpartition("-")[2])
    return bool(whole) or any(snapshots.glob(f"*/**/*{kind}.gguf"))


def _helper_is_here(model: Model, place: Path) -> bool:
    repository = model.weights.split(":")[0]
    return any(place.glob(f"models--{repository.replace('/', '--')}/snapshots/*/mtp-*.gguf"))


def _size(place: Path) -> int:
    total = 0
    for file in place.rglob("*"):
        if file.name.endswith(fetch.PARTLY):  # it has its full size from the beginning
            total += fetch.so_far(file)
            continue
        with suppress(OSError):  # a file that was just renamed
            total += 0 if file.is_symlink() or file.is_dir() else file.stat().st_size
    return total


def _begun(place: Path) -> int:
    """The bytes that are there of downloads that were stopped."""
    return sum(fetch.so_far(file) for file in place.rglob("*" + fetch.PARTLY))


def _see_that_it_fits(model: Model, place: Path) -> None:
    """Says that the disk is too full before a download of several GB, and not at the end of it."""
    begun = _size(place / f"models--{model.weights.split(':')[0].replace('/', '--')}") / 1e9
    disk = next(folder for folder in (place, *place.parents) if folder.exists())
    needed, free = max(0, model.download - begun) + SPARE, shutil.disk_usage(disk).free / 1e9
    if free >= needed:
        return
    full = f"this model needs {needed:.0f} GB, and {free:.1f} GB is free at {disk}."
    if sys.platform == "darwin":  # it makes room by itself, but doesn't say how much
        print(f"The disk may be too full: {full}", flush=True)
        return
    raise Problem(
        f"The disk is too full: {full} Make room, take a smaller one from `openpersist models`, or name a folder on"
        " another disk with --folder."
    )


def _go_before_others() -> None:
    """On a busy Windows computer, finding speech would fall far behind the sound: Silero uses four threads there that
    wait for each other, and has no setting for that. This service needs little time, but at once. The model server
    that it starts keeps the usual priority."""
    if sys.platform == "win32":
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x8000)  # above normal; if it fails, all goes on


def _in_use(port: int) -> bool:
    with socket.socket() as s:
        if os.name == "posix":  # there, a port that was closed a moment ago counts as in use without this
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return True
    return False


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# The command


@asynccontextmanager
async def serving(
    engine: ModelServer,
    port: int,
    home: Path,
    origins: list[str],
    ears: Words | None = None,
    voice: Voice | None = None,
):
    """The service on this computer, with one model.

    `ears` writes speech down, so that the model reads what is said instead of hearing it. It may still be on its way:
    what is said until then is written down once it is there. Gives the task that waits for it.
    """
    home.mkdir(parents=True, exist_ok=True)
    engine.silence, store = SILENCE, FileStore(home / "sessions.db")
    engine.voice = voice

    async def listen() -> None:
        if not ears:
            return
        by_itself, engine.ears, engine.hears = engine.hears, ears, False
        try:
            await ears.loaded()
        except EngineError as e:
            # Typed programs work without it, and it is tried again at the next start.
            print(f"The speech model could not be had, so the model has to hear by itself: {e}", flush=True)
            engine.ears, engine.hears = None, by_itself
            await ears.close()

    async def speak() -> None:
        if voice:
            try:
                await voice.loaded()
            except EngineError as e:  # sessions are told too, once one asks for speech
                print(f"The voice could not be had, so answers come in text only: {e}", flush=True)
                engine.voice = None
                await voice.close()

    await store.open()
    listening, speaking = asyncio.create_task(listen()), asyncio.create_task(speak())
    await asyncio.sleep(0)  # so that the first session already knows of it
    try:
        entry = door(os.environ.get("SERVER_KEY", ""))
        async with Service([engine], store, entry, SESSIONS, origins=origins).serve("127.0.0.1", port):
            yield listening
    finally:
        listening.cancel()
        speaking.cancel()
        await asyncio.gather(listening, speaking, return_exceptions=True)
        await engine.close()
        for helper in filter(None, (engine.ears, engine.voice)):
            await helper.close()
        await store.close()


@asynccontextmanager
async def running(
    name: str,
    port: int,
    home: Path,
    program: Path | str,
    origins: list[str],
    free: float = 0,
    ears: Words | None = None,
    voice: Voice | None = None,
    ahead: bool = False,
    reflexes: bool = False,
    helped: bool = False,
    fetcher: fetch.Fetcher | None = None,
):
    """The service with a model in our own llama.cpp, ready to take sessions. With `ahead`, the model reads new pictures
    before anyone asks for an answer, which only always helps if llama.cpp keeps everything that it has read."""
    home.mkdir(parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{_free_port()}"
    name, model = find(name)
    port_of_model = int(url.rsplit(":", 1)[1])
    process = ModelProcess(command(program, model, port_of_model, inf if ahead else free, helped), url, home)
    engine = LlamaCpp(url, name)
    engine.hears, engine.context, engine.ahead = bool(model.hears), CONTEXT, ahead
    engine.thoughts, engine.reflexes = model.thoughts, reflexes
    try:
        # The port first: if another one is running already, this says so before a long download.
        async with serving(engine, port, home, origins, ears, voice) as listening:
            if fetcher and _missing(model, helped, _weights(home)):
                await _bring(fetcher, model, helped, _weights(home))
            await process.ready()
            if model.hears is None:  # someone's own file, which may be any model
                await listening
                [about] = await platforms.at(url)
                engine.hears = bool(about.hears and not engine.ears)
                try:
                    await _try(engine, about)
                except Problem as e:
                    if not await process.answers():  # its own last words say more than that
                        raise Problem(f"The model stopped while it was tried:\n{process.last_words()}") from e
                    raise
            again = asyncio.create_task(process.keep_running())
            try:
                yield listening
            finally:
                again.cancel()
    finally:
        process.stop()


def _missing(model: Model, helped: bool, place: Path) -> bool:
    if isinstance(model.weights, Path):
        return False
    return not _is_here(model, place) or (helped and not _helper_is_here(model, place))


async def _bring(fetcher: fetch.Fetcher, model: Model, helped: bool, place: Path) -> None:
    """Downloads a model. llama.cpp would too, but over one connection, and without saying how long it takes. So it
    still does when this can't."""
    try:
        await asyncio.to_thread(fetch.model, fetcher, model.weights, helped, place)
    except fetch.Stopped:
        raise
    except (fetch.Failed, httpx.HTTPError, OSError, KeyError, ValueError) as e:
        print(f"llama.cpp downloads the model instead, which may take longer: {e}", flush=True)


async def _try(engine: ModelServer, model: Found) -> None:
    if model.lacks:
        raise Problem(f"{engine.model} {model.lacks}. `openpersist models` lists what works here.")
    print(f"Trying {engine.model}: it gets two pictures and has to call a function.", flush=True)
    try:
        await _once_awake(lambda: platforms.try_out(engine, model.hears))
    except (Problem, Starting) as e:
        raise Problem(f"{engine.model} can't be used. {e} `openpersist models` lists others.") from e
    if engine.always_thinks:
        print(f"{engine.model} always thinks first, so it answers later than others.", flush=True)


async def _once_awake(ask: Callable[[], Awaitable]):
    """Asks a model server until it is there. A rented GPU that sleeps when nobody uses it needs minutes to start."""
    until, told = time.monotonic() + WAKES_IN, False
    while True:
        try:
            return await ask()
        except (httpx.TimeoutException, httpx.HTTPStatusError, Starting):
            if time.monotonic() > until:
                raise
            if not told:
                print("The model server is still starting. That can take a few minutes.", flush=True)
            told = True
            await asyncio.sleep(PAUSE)


# Models that are here already


def best(found: list[Found], computer: Computer) -> list[Found]:
    """Those that can be taken without asking: the ones that hear first, and of these the largest that fits."""
    fitting = [model for model in found if model.known and not model.lacks and computer.fits(model.size)]
    return sorted(fitting, key=lambda model: (not model.hears, -model.size))


async def borrow(name: str, at: str, computer: Computer) -> ModelServer | None:
    """Connects to a model that another program here offers, or a server elsewhere, and sees that it works.

    None if nothing suitable is there, and one of our own can be started instead.
    """
    key = os.environ.get("ENGINE_KEY", "") if at else ""  # it is for that server, and no other
    if at:
        if "://" not in at:
            raise Problem(f"Write the address with https:// in front: https://{at}")
        try:
            found = await _once_awake(lambda: platforms.at(at, key))
        except (httpx.HTTPError, httpx.InvalidURL, ValueError) as e:
            raise Problem(f"No model server could be reached at {at}: {e or type(e).__name__}") from e
    else:
        found, _ = await platforms.here()
    if name:
        candidates = [model for model in found if name in (model.name, model.name.removesuffix(":latest"))]
    elif at:
        usable = [model for model in found if not model.lacks] or found
        candidates = usable if len(usable) == 1 else []
    else:
        candidates = best(found, computer)
    must = at or (name and not find(name))
    if not candidates and must:
        names = [model.name for model in found if not model.lacks] + [*MODELS] * (not at)
        some = ", ".join(names[:20]) + ", ..." * (len(names) > 20)
        wrong = f"There is no model {name}" if name else "Say which model with --model"
        raise Problem(f"{wrong}. {at or 'This computer'} has {some or 'none that can be used'}.")
    for model in candidates:
        engine = platforms.connect(model, key)
        try:
            if not model.lacks:
                print(f"Found {model.name} in {model.platform}{f' at {at}' if at else ''}.", flush=True)
            await _try(engine, model)
            return engine
        except Problem as e:
            await engine.close()
            if must:
                raise
            print(e, flush=True)
    return None


def _best_voice() -> str:
    """Pokka gets amounts and names right that Supertonic doesn't, but isn't made for every computer."""
    return "pokka-mini" if importlib.util.find_spec("pokka") else "supertonic-3"


def _speech(kind: type, name: str, home: Path, fetcher: fetch.Fetcher, after: threading.Event):
    """What writes speech down, or speaks. It is downloaded if it isn't here, once `after` is set: the model goes
    first."""
    model = (EARS | VOICES).get(name)
    if model is None:
        return None
    needs_wasm = kind is Words and model.language
    if needs_wasm and not importlib.util.find_spec("wasmtime"):
        raise Problem(f'{name} needs more: uv tool install "openpersist[tinyasr]"')
    package = "pokka" if name.startswith("pokka") else "sherpa_onnx"
    if not needs_wasm and not importlib.util.find_spec(package):
        if kind is Words:
            print("Nothing can write speech down on this computer, so the model has to hear by itself.")
        else:
            print("Nothing can speak on this computer, so answers come in text only.")
        return None

    def get() -> Path:
        if not (home / "speech" / model.folder).exists():
            after.wait()
        return speech_model(model, home, fetcher)

    if needs_wasm:
        return TinyWords("", name, get=get, language=model.language)
    return kind("", name, get=get)


def _speech_downloads(a: argparse.Namespace) -> list[tuple[float, str]]:
    """The GB and what they are for, of those that aren't here yet."""
    downloads = []
    for name, purpose in ((a.ears, "what writes speech down"), (a.voice, "a voice")):
        model = (EARS | VOICES).get(name)
        if model and not (a.folder / "speech" / model.folder).exists():
            here = _size(a.folder / "speech" / f"unfinished-{model.folder}")
            downloads.append((max(0, model.size - here) / 1e9, purpose))
    return downloads


def _said(downloads: list[tuple[float, str]]) -> str:
    if not downloads:
        return ""
    return f" This downloads about {sum(d[0] for d in downloads):.1f} GB, once: {' and '.join(d[1] for d in downloads)}."


async def up(a: argparse.Namespace) -> None:
    fetcher, model_is_here = fetch.Fetcher(), threading.Event()
    try:
        await _up(a, fetcher, model_is_here)
    finally:
        fetcher.stop()
        model_is_here.set()  # whoever waits for it goes on, and then stops too


async def _up(a: argparse.Namespace, fetcher: fetch.Fetcher, model_is_here: threading.Event) -> None:
    if _in_use(a.port):  # said before anything is downloaded
        raise Problem(
            f"Port {a.port} is in use, perhaps by another `openpersist up`. Stop that one, or add --port {a.port + 1}."
        )
    if a.at.startswith(("ws://", "wss://")):
        return await _stand_beside(a)
    _go_before_others()
    computer = this_computer()
    chosen = a.model or computer.model()
    ours = None if a.at else find(chosen)
    ears = partial(_speech, Words, a.ears, a.folder, fetcher, model_is_here)
    voice = partial(_speech, Voice, a.voice, a.folder, fetcher, model_is_here)
    # Our own model is taken if it was downloaded before, and then what else is here, also under the same name.
    if ours is None or (ours[1].download and not _is_here(ours[1], _weights(a.folder))):
        engine = await borrow(a.model or "", a.at, computer)
        if engine:
            if engine.context and engine.context < ENOUGH:
                print(
                    f"It was started with room for {engine.context:,} tokens, so it forgets sooner in a long session."
                    f" {ENOUGH:,} are better.",
                    flush=True,
                )
            if not engine.hears and a.ears == "none":
                print("It takes no sound. Leave out --ears to have speech written down for it.", flush=True)
            engine.ahead, engine.reflexes = bool(a.ahead) and engine.keeps_prompts, a.reflexes
            if a.ahead and not engine.ahead:
                print("--ahead does nothing here: it needs llama.cpp or vLLM.", flush=True)
            if downloads := _speech_downloads(a):
                print(_said(downloads).strip(), flush=True)
            service = serving(engine, a.port, a.folder, a.origin, ears(), voice())
            return await _serve(service, a.port, engine.model, model_is_here, bool(downloads))
    name, model = ours
    if computer.gpu:
        print(f"{computer.gpu}, {computer.memory:.0f} GB")
    else:
        print("No NVIDIA card found. Another card is used if it can be; without one, answers take very long.")
    new = model.download and not _is_here(model, _weights(a.folder))
    if new:
        _see_that_it_fits(model, _weights(a.folder))
    program = a.llama_server
    if not program:
        program = await asyncio.to_thread(llama_server, computer, a.folder, fetcher)
        await asyncio.to_thread(_see_that_it_runs, program, computer)
    helped = helps(computer, model)
    downloads = []
    if new:
        here = _begun(_weights(a.folder) / f"models--{model.weights.split(':')[0].replace('/', '--')}") / 1e9
        downloads.append((max(0, model.download - here), "the model itself"))
    if helped and not _helper_is_here(model, _weights(a.folder)):
        downloads.append((model.helper, "a small one that makes its answers faster"))
    downloads += (speech := _speech_downloads(a))
    print(f"Starting {name}.{_said(downloads)}", flush=True)
    needed = _fast_from(model)
    if computer.system != "Darwin" and computer.free < needed <= computer.memory:  # on a Mac we only guess
        print(
            f"Answers will start later than they could: {computer.free:.0f} GB of the graphics memory is free, and"
            f" {needed:.0f} would be better. Close other programs and start again to change that.",
            flush=True,
        )
    ahead = reads_ahead(computer, model) if a.ahead is None else a.ahead
    session = running(
        chosen,
        a.port,
        a.folder,
        program,
        a.origin,
        computer.free,
        ears(),
        voice(),
        ahead,
        a.reflexes,
        helped,
        fetcher,
    )
    await _serve(session, a.port, name, model_is_here, bool(speech))


async def _stand_beside(a: argparse.Namespace) -> None:
    """The agent is here, and openpersist with the model is on another computer."""
    key = os.environ.get("OPENPERSIST_KEY", "")
    try:
        server = await asyncio.to_thread(agents.ask, a.at, key, a.model or "")
    except agents.Problem as e:
        raise Problem(str(e).replace("OPENPERSIST_SERVER", "the address")) from None
    async with relay.relaying(server.ws, a.port, key, a.origin):
        print(
            f"\nReady at ws://127.0.0.1:{a.port} with {server.model} at {server.ws}. Ctrl+C stops it.",
            flush=True,
        )
        await asyncio.Event().wait()


async def _serve(
    service: AbstractAsyncContextManager,
    port: int,
    name: str,
    model_is_here: threading.Event,
    speech_later: bool,
) -> None:
    async with service as listening:
        model_is_here.set()
        if not speech_later:
            await listening
        print(f"\nReady at ws://127.0.0.1:{port} with the model {name}. Ctrl+C stops it.", flush=True)
        if os.environ.get("SERVER_KEY"):
            print("Programs need the same key, in OPENPERSIST_KEY.", flush=True)
        if not listening.done():
            print(
                "It already takes text and pictures. What writes speech down is still on its way.", flush=True
            )
            await listening
            print("It takes speech too now.", flush=True)
        await asyncio.Event().wait()


async def list_models(home: Path) -> None:
    """Prints which models can be used on this computer, which can't and why, and what to type."""
    computer = this_computer()
    found, notes = await platforms.here()
    if computer.gpu:
        print(f"This computer: {computer.gpu}, {computer.memory:.0f} GB\n")
    rows, others = [], best(found, computer)
    for model in others + [m for m in found if not m.lacks and not m.known]:
        senses = "sees, hears, calls functions" if model.hears else "sees, calls functions"
        rows.append((model.name, model.platform, senses if model.known else "tried when you start it"))
    for name, model in MODELS.items():
        here = _is_here(model, _weights(home))
        if not here and any(name == m.name and not m.lacks for m in found):
            continue  # that one is taken
        if computer.fits(model.size) or name == computer.model():
            senses = "sees, hears, calls functions" if model.hears else "sees, calls functions"
            # Nobody has to download another one if there is one that works.
            best_one = ", suits this computer best" * (name == computer.model() and (here or not others))
            rows.append(
                (name, "downloaded" if here else f"{model.download} GB to download", senses + best_one)
            )
    print("You can use:")
    _print_table(rows)
    if unfit := [(m.name, m.platform, m.lacks) for m in found if m.lacks]:
        print("\nYou can't use:")
        _print_table(unfit)
    if large := [m for m in found if not m.lacks and m.known and not computer.fits(m.size)]:
        print("\nToo large to answer soon on this computer, as far as we can tell:")
        _print_table([(m.name, m.platform, f"{m.size:.0f} GB") for m in large])
    for note in notes:
        print(f"\n{note}")
    print(
        "\nStart one with `openpersist up --model NAME`. Without --model, the best one that is here is taken."
    )


def _print_table(rows: list[tuple[str, ...]]) -> None:
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    for row in rows:
        print("  " + "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip())


def models(arguments: list[str]) -> None:
    p = argparse.ArgumentParser(
        prog="openpersist models",
        description="List the models that can be used on this computer: those that Ollama, LM Studio, vLLM or "
        "llama.cpp has here, and those that openpersist can download.",
    )
    p.add_argument("--folder", type=Path, default=folder(), help="where `openpersist up` keeps its downloads")
    asyncio.run(list_models(p.parse_args(arguments).folder))


async def _until_stopped(work: Coroutine) -> None:
    """A closed terminal window and a plain `kill` stop it as Ctrl+C does. Otherwise the model would stay in memory."""
    for name in ("SIGTERM", "SIGHUP"):
        kind = getattr(signal, name, None)  # Windows has no SIGHUP
        if (
            kind and signal.getsignal(kind) is not signal.SIG_IGN
        ):  # as `nohup` has it, to go on without a window
            with suppress(NotImplementedError):  # Windows
                asyncio.get_running_loop().add_signal_handler(kind, asyncio.current_task().cancel)
    await work


def main(arguments: list[str]) -> None:
    p = argparse.ArgumentParser(
        prog="openpersist up", description="Run openpersist and a model on this computer."
    )
    p.add_argument(
        "--model",
        metavar="MODEL",
        help="instead of the best one that is here: a name from `openpersist models`, or a .gguf file that you have",
    )
    p.add_argument(
        "--at",
        default="",
        metavar="URL",
        help="use a model that runs elsewhere, such as https://gpu.example.com; ENGINE_KEY is its key, if it has one."
        " With wss://live.example.com, use the whole openpersist there, with OPENPERSIST_KEY, and stay connected",
    )
    p.add_argument(
        "--ears",
        choices=[*EARS, "none"],
        default=next(iter(EARS)),
        help="what writes down speech for the model: nemotron-3.5 knows 28 languages, fastconformer is lighter and"
        " knows English only, and tinyasr is the smallest, for the language in its name. With none, the model hears by itself, if it can",
    )
    p.add_argument(
        "--voice",
        choices=[*VOICES, "none"],
        default=_best_voice(),
        help="what says answers aloud for apps that ask for speech: pokka-mini knows 14 languages, supertonic-3 31",
    )
    p.add_argument(
        "--ahead",
        action=argparse.BooleanOptionalAction,
        help="let the model read each new picture at once, so that answers start sooner. Keeps the graphics card"
        " busier. On if you leave it out and an NVIDIA card with 16 GB or more has room for it",
    )
    p.add_argument(
        "--reflexes",
        action="store_true",
        help="for functions marked with openpersist.once: when a screen comes back that the model has judged, act at once"
        " instead of asking it again. An experiment",
    )
    p.add_argument(
        "--port", type=int, default=8080, help="where your program connects; 8080 if you leave it out"
    )
    p.add_argument("--folder", type=Path, default=folder(), help="for downloads and saved sessions")
    p.add_argument("--llama-server", metavar="PROGRAM", help="your own llama-server, instead of a download")
    p.add_argument(
        "--origin",
        action="append",
        default=[],
        help="a web page that may connect, such as http://localhost:3000",
    )
    a = p.parse_args(arguments)
    if a.llama_server and not shutil.which(a.llama_server):
        p.error(f"there is no program {a.llama_server}")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        door(os.environ.get("SERVER_KEY", ""))  # a key that is no good is said before a long download
    except ValueError as e:
        p.error(str(e))
    try:
        asyncio.run(_until_stopped(up(a)))
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("Stopped.")
    except (Problem, fetch.Failed) as e:
        sys.exit(str(e))
    except httpx.HTTPError as e:
        sys.exit(f"The download failed: {type(e).__name__} {e}. Try again.")
    except OSError as e:
        sys.exit(f"Could not start: {e}")
