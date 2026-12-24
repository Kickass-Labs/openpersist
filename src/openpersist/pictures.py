"""Pictures for WebRTC, which needs PyAV; the rest of openpersist passes them on as they are."""

import base64
import io
from fractions import Fraction

import av

WIDEST = 1280  # pixels
SPOTS = (80, 45)


def read(picture: bytes, widest: float = WIDEST) -> av.VideoFrame:
    """A JPEG or PNG as a frame of video, at most so many pixels wide or high."""
    with av.open(io.BytesIO(picture)) as file:
        frame = next(file.decode(video=0))
    scale = min(1, widest / max(frame.width, frame.height))
    width, height = (max(2, round(side * scale / 2) * 2) for side in (frame.width, frame.height))
    return frame.reformat(width, height, "yuv420p", dst_colorspace="ITU601", dst_color_range="MPEG")


def smaller(url: str, most: int) -> str:
    """The picture in a data URL, as a JPEG of at most so many letters."""
    if len(url) <= most:
        return url
    data, widest = base64.b64decode(url.partition(",")[2]), WIDEST
    while True:
        frame = read(data, widest)
        for coarse in (4, 8, 14):
            if len(made := jpeg(frame, coarse=coarse)) <= most:
                return made
        widest *= 0.75


def jpeg(frame: av.VideoFrame, full_range: bool = False, coarse: int = 3) -> str:
    """As a data URL. `coarse` goes from 2 for the sharpest picture to 31 for the smallest."""
    frame = frame.reformat(
        format="yuvj420p",
        src_colorspace="ITU709" if full_range else "ITU601",  # the two go together in Chromium
        dst_colorspace="ITU601",
        src_color_range="JPEG" if full_range else "MPEG",
        dst_color_range="JPEG",
    )
    frame.pts, frame.time_base = 0, Fraction(1, 25)
    encoder = av.CodecContext.create("mjpeg", "w")
    encoder.width, encoder.height, encoder.pix_fmt = frame.width, frame.height, "yuvj420p"
    encoder.time_base = frame.time_base
    encoder.options = {"qmin": str(coarse), "qmax": str(coarse)}
    data = b"".join(bytes(packet) for packet in [*encoder.encode(frame), *encoder.encode(None)])
    return f"data:image/jpeg;base64,{base64.b64encode(data).decode()}"


def spots(frame: av.VideoFrame) -> bytes:
    """How bright the picture is in each of a few thousand places."""
    width, height = SPOTS
    # Called the same on both sides, so that the numbers stay as they are.
    small = frame.reformat(
        width, height, interpolation="AREA", src_color_range="JPEG", dst_color_range="JPEG"
    )
    plane = small.planes[0]
    rows, line = memoryview(plane), plane.line_size
    return b"".join(rows[y * line : y * line + width] for y in range(height))
