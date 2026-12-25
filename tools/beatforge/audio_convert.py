"""Audio import without ffmpeg.

libsndfile (bundled in the `soundfile` wheels on every platform) decodes WAV,
FLAC, Ogg Vorbis/Opus, AIFF and, since 1.1, MP3, and encodes Ogg Vorbis. That
covers what most users import, so the desktop app can work on a machine with
no ffmpeg; formats libsndfile cannot read (AAC/M4A, video containers) still
need ffmpeg.

Two kinds of MP3 are converted from their audio frames alone (`mp3_frames`):
those libsndfile gives up on, because padding or a tag it does not skip fails
the whole file, and those it stops reading early, because it guessed the length.
"""
from __future__ import annotations

from pathlib import Path

#: Frames per block: bounds memory on long files.
BLOCK = 1 << 18
#: What libsndfile reads, by `mp3_frames.container`'s names.
READABLE = ("WAV", "FLAC", "Ogg", "AIFF")


class ConversionError(RuntimeError):
    """A file that could not be converted. The message is for the user; `cause`
    is the decoder's own error, `source` a description of the file with no names
    in it (`mp3_frames.describe`)."""

    def __init__(self, message: str, cause: str = "", source: str = ""):
        super().__init__(message)
        self.cause, self.source = cause, source


class _DecodeError(Exception):
    """libsndfile could not open or read the source (not: write the output)."""


def _why(e: BaseException, src: Path) -> str:
    """The error without the path of the file, which it may quote or escape."""
    text = str(e)
    for p in (repr(str(src)), str(src)):
        text = text.replace(p, "the file")
    return text.strip() or type(e).__name__


def _transcode(src: Path, out: Path, quality: float) -> dict:
    import soundfile as sf
    try:
        fin = sf.SoundFile(str(src))
    except sf.LibsndfileError as e:
        raise _DecodeError(_why(e, src)) from e
    with fin:
        sr, ch, done = fin.samplerate, min(fin.channels, 2), 0
        with sf.SoundFile(str(out), "w", samplerate=sr, channels=ch,
                          format="OGG", subtype="VORBIS") as fout:
            try:
                fout.compression_level = 1.0 - quality
            except Exception:                    # noqa: BLE001 — older soundfile
                pass
            while True:
                try:
                    block = fin.read(BLOCK, dtype="float32", always_2d=True)
                except sf.LibsndfileError as e:
                    raise _DecodeError(f"{_why(e, src)} (while reading, "
                                       f"{done / sr:.0f} s or more into the song)") from e
                if not len(block):
                    break
                if block.shape[1] > 2:
                    block = block[:, :2]
                fout.write(block)
                done += len(block)
    return {"seconds": round(done / sr, 3) if sr else 0.0, "samplerate": sr,
            "channels": ch}


def to_ogg(src, out, quality: float = 0.6) -> dict:
    """Write `src` to `out` as Ogg Vorbis. Returns {seconds, samplerate,
    channels, method}; `quality` is libsndfile's VBR quality (0..1).

    `method` is "direct", or "frames" for an MP3 that only converted, or only
    converted in full, from its audio frames; `cause` and `source` then say what
    was wrong with it.
    Raises ConversionError when the file cannot be decoded."""
    src, out = Path(src), Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    whole = out.with_name(out.name + ".whole.part")
    frames = out.with_name(out.name + ".frames.mp3")
    try:
        try:
            info = {**_transcode(src, part, quality), "method": "direct"}
        except _DecodeError as e:
            info = _from_frames(src, frames, part, quality, str(e))
        else:
            cause = _cut_short(src, info["seconds"])
            if cause:
                try:
                    info = _from_frames(src, frames, whole, quality, cause)
                    whole.replace(part)
                except ConversionError:
                    pass                         # what there is beats an error
        part.replace(out)
        return info
    finally:
        for p in (part, whole, frames):
            p.unlink(missing_ok=True)


def _cut_short(src: Path, seconds: float) -> str:
    """Why an MP3 that converted without an error did not convert in full; ""
    when it did, or when it is not an MP3 that can be put right."""
    from . import mp3_frames
    if src.suffix.lower() != ".mp3":
        return ""
    data = src.read_bytes()
    if mp3_frames.container(data):
        return ""
    s = mp3_frames.scan(data)
    if not s.usable or seconds > s.seconds - 1.0:
        return ""
    return f"only {seconds:.0f} s of {s.seconds:.0f} s were read"


def _from_frames(src: Path, frames: Path, part: Path, quality: float, cause: str) -> dict:
    """Convert only the MP3 frames of a file libsndfile failed on with `cause`."""
    from . import mp3_frames
    data = src.read_bytes()
    kind = mp3_frames.container(data)
    if kind:
        source = mp3_frames.describe(data)
        raise ConversionError(
            f"the file is {kind}, but it is damaged or of an unusual type" if kind in READABLE else
            f"the file is {kind}, which the built-in converter does not read", cause, source)
    s = mp3_frames.scan(data)
    source = mp3_frames.describe(data, s)
    if not s.usable:
        raise ConversionError(
            "no MP3 audio was found in it" if not s.frames else
            "too much of the file is not MP3 audio of one format", cause, source)
    frames.write_bytes(mp3_frames.rebuild(data, s))
    try:
        return {**_transcode(frames, part, quality), "method": "frames",
                "cause": cause, "source": source}
    except _DecodeError as e:
        raise ConversionError("its MP3 audio could not be decoded",
                              f"{cause}; audio frames alone: {e}", source) from e
