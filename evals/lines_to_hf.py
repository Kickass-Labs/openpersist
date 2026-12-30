"""How fast a model file arrives from Hugging Face over one connection, and over several at once.

python evals/lines_to_hf.py
"""

import subprocess
import time

FILE = "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-UD-Q4_K_XL.gguf"
THERE = subprocess.check_output(
    ["curl", "-sfI", "-o", "/dev/null", "-w", "%{redirect_url}", FILE], text=True
)  # asked once: Hugging Face refuses many questions in a second
MB = 400  # for each way


def fetch(ways: int, start: int) -> float:
    """MB a second. Each try takes another part of the file, so that nothing on the way still has it."""
    part, began = MB * 1_000_000 // ways, time.perf_counter()
    lines = [
        subprocess.Popen(
            ["curl", "-sfL", "-r", f"{start + n * part}-{start + (n + 1) * part - 1}", "-o", "-", THERE],
            stdout=subprocess.DEVNULL,
        )
        for n in range(ways)
    ]
    if any(line.wait() for line in lines):
        raise SystemExit("A download failed.")
    return MB / (time.perf_counter() - began)


for n, ways in enumerate((1, 4, 8, 1, 4, 8)):
    print(f"{ways} at once: {fetch(ways, n * MB * 1_000_000):.0f} MB/s", flush=True)
