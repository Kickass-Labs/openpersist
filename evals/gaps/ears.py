"""Writes speech down at the address where OpenAI's transcription is, for agents that need a server for it.

With Whisper on the processor, about 0.6 s for a sentence. Freefall's Parakeet heard only "Wait" in "Wait, the
other one". Runs in a Python environment with faster-whisper.

    python ears.py 9450 /parts/whisper
"""

import email
import io
import json
import sys
import wave
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from faster_whisper import WhisperModel

port, models = sys.argv[1:]
whisper = WhisperModel("base.en", device="cpu", compute_type="int8", cpu_threads=2, download_root=models)


def heard(sound: bytes) -> str:
    with wave.open(io.BytesIO(sound)) as file:
        samples = np.frombuffer(file.readframes(file.getnframes()), np.int16).astype(np.float32) / 32768
        if (rate := file.getframerate()) != 16_000:
            places = np.arange(0, len(samples), rate / 16_000)
            samples = np.interp(places, np.arange(len(samples)), samples).astype(np.float32)
    return "".join(s.text for s in whisper.transcribe(samples, language="en", beam_size=1)[0]).strip()


class Ears(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def do_GET(self):  # Opensky asks first whether its whisper-server is there
        body = b'{"status":"ok"}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        size = int(self.headers["Content-Length"])
        head = f"Content-Type: {self.headers['Content-Type']}\r\n\r\n".encode()
        form = email.message_from_bytes(head + self.rfile.read(size), policy=HTTP)
        words = heard(next(p for p in form.iter_parts() if p.get_filename()).get_payload(decode=True))
        print(words, flush=True)
        body = json.dumps({"text": words}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


whisper.transcribe(np.zeros(16000, np.float32))  # so that the first words don't wait for it
print("ready", flush=True)
ThreadingHTTPServer(("127.0.0.1", int(port)), Ears).serve_forever()
