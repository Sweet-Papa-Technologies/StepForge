"""What is inside an audio file that would not convert, and an MP3's audio
frames without everything else in the file.

MP3 has no container: a file is a run of frames, and tags or padding are simply
more bytes before, between or after them. Players skip those. libsndfile's
decoder (mpg123) gives up after 1024 bytes that are not a frame and then fails
the whole file with "Unspecified internal error", so a song with some padding
after its last frame could not be imported at all (issue #30).

It also has no length. A Xing header (a first frame that holds the frame count
instead of audio) is optional; without one libsndfile guesses from the bitrate
of the first frame, and `soundfile` stops reading there. `rebuild` therefore
always writes a header with the real count.

Nothing here returns text from a file's tags: `describe` ends up in bug reports.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

#: kbit/s by bitrate index, Layer III: MPEG-1, then MPEG-2 and 2.5.
_KBPS_1 = (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320)
_KBPS_2 = (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160)
#: Hz by the header's version bits (3 = MPEG-1, 2 = MPEG-2, 0 = MPEG-2.5).
_RATES = {3: (44100, 48000, 32000), 2: (22050, 24000, 16000), 0: (11025, 12000, 8000)}
_VERSIONS = {3: "MPEG-1", 2: "MPEG-2", 0: "MPEG-2.5"}

#: Frames in a row that must agree before the first one counts as audio, and
#: before audio counts as resumed after a gap. Two bytes of any picture or
#: padding can look like a frame header; a chain of them does not.
FIRST_RUN, NEXT_RUN = 4, 2

#: Leaving out known tags and zero bytes, the part of the file that has to be
#: audio of one format. Below it this is not a song with some junk in it, and keeping
#: "the frames that fit" would silently drop music.
MIN_AUDIO = 0.8

_TAGS = ((b"TAG", "ID3v1"), (b"APETAGEX", "APE"), (b"LYRICSBEGIN", "Lyrics3"), (b"ID3", "ID3v2"))


@dataclass
class Scan:
    """The frames of one MP3 (all of one version, sample rate and mono/stereo)."""
    size: int
    id3v2: int = 0                                  # bytes of ID3v2 at the start
    version: int | None = None
    rate: int = 0
    mono: bool = False
    frames: int = 0
    kbps: set = field(default_factory=set)
    spans: list = field(default_factory=list)       # (start, end) of audio
    gaps: list = field(default_factory=list)        # (start, length, what) after the ID3v2 tag
    unknown: int = 0                                # bytes in them that are no tag and not zero
    xing: int = 0                                   # length of the Xing header frame, 0 = none
    encoder: str = ""

    @property
    def audio_bytes(self) -> int:
        return sum(e - s for s, e in self.spans)

    @property
    def seconds(self) -> float:
        per_frame = 1152 if self.version == 3 else 576
        return self.music_frames * per_frame / self.rate if self.rate else 0.0

    @property
    def music_frames(self) -> int:
        return self.frames - bool(self.xing)

    @property
    def usable(self) -> bool:
        """Enough of the file is audio of one format to convert just that."""
        return self.music_frames > 0 and self.audio_bytes >= MIN_AUDIO * (self.audio_bytes + self.unknown)

    def add_gap(self, start: int, data: bytes) -> None:
        what, nonzero = _what(data), len(data) - data.count(0)
        self.gaps.append((start, len(data), what))
        if what in ("zeros", "other data"):
            self.unknown += nonzero


def _header(b: bytes, i: int):
    """(frame length, (version, rate, mono), kbit/s) of a Layer III header at i."""
    if i + 4 > len(b) or b[i] != 0xFF or b[i + 1] & 0xE0 != 0xE0:
        return None
    version, layer = (b[i + 1] >> 3) & 3, (b[i + 1] >> 1) & 3
    k, r = b[i + 2] >> 4, (b[i + 2] >> 2) & 3
    if version == 1 or layer != 1 or k in (0, 15) or r == 3:
        return None
    rate = _RATES[version][r]
    kbps = (_KBPS_1 if version == 3 else _KBPS_2)[k]
    length = (144 if version == 3 else 72) * kbps * 1000 // rate + ((b[i + 2] >> 1) & 1)
    return length, (version, rate, b[i + 3] >> 6 == 3), kbps


def _run(b: bytes, i: int, key, n: int) -> bool:
    """n frames of one format follow each other from i (fewer if the file ends)."""
    for _ in range(n):
        h = _header(b, i)
        if h is None or (key is not None and h[1] != key):
            return False
        key, i = h[1], i + h[0]
        if i >= len(b):
            return i == len(b)
    return True


def _id3v2_size(b: bytes, i: int) -> int:
    """Length of an ID3v2 tag at i, 0 when there is none."""
    h = b[i:i + 10]
    if len(h) < 10 or h[:3] != b"ID3" or max(h[6:10]) > 127:
        return 0
    footer = 10 if h[5] & 0x10 else 0
    return 10 + (h[6] << 21 | h[7] << 14 | h[8] << 7 | h[9]) + footer


def _what(chunk: bytes) -> str:
    """The kind of bytes in a gap: known tags, zeros, or "other data". Zeros
    may come with the rest of the frame they cut off."""
    found = [name for mark, name in _TAGS if mark in chunk]
    if found:
        return "+".join(found)
    return "zeros" if chunk.count(0) >= 0.8 * len(chunk) else "other data"


def scan(b: bytes) -> Scan:
    s = Scan(size=len(b))
    i = 0
    while (n := _id3v2_size(b, i)) and i + n <= len(b):
        i += n
    s.id3v2 = i
    key, gap = None, i                              # gap: end of the last audio
    while i < len(b):
        h = _header(b, i)
        synced = key is not None and i == gap
        ok = h is not None and i + h[0] <= len(b) and (
            h[1] == key if synced else _run(b, i, key, FIRST_RUN if key is None else NEXT_RUN))
        if not ok:
            # A tag inside the file is stepped over whole: cover art is full of
            # bytes that look like the start of a frame.
            tag = _id3v2_size(b, i) if i == gap else 0
            i = b.find(b"\xff", i + tag if tag else i + 1)
            if i < 0:
                break
            continue
        if key is None:
            key = h[1]
            s.version, s.rate, s.mono = key
            first = b[i:i + h[0]]
            at = _xing_at(s.version, s.mono)
            if first[at:at + 4] in (b"Xing", b"Info") or first[36:40] == b"VBRI":
                s.xing = h[0]
            m = re.search(rb"(?:LAME|Lav[cf]|GOGO)[0-9A-Za-z.]{0,8}", first)
            s.encoder = m.group().decode("ascii") if m else ""
        if i > gap:
            s.add_gap(gap, b[gap:i])
        if s.spans and s.spans[-1][1] == i:
            s.spans[-1] = (s.spans[-1][0], i + h[0])
        else:
            s.spans.append((i, i + h[0]))
        s.frames += 1
        s.kbps.add(h[2])
        i += h[0]
        gap = i
    if gap < len(b):
        s.add_gap(gap, b[gap:])
    return s


def _xing_at(version: int, mono: bool) -> int:
    """Where a Xing header starts in its frame: after the header and side info."""
    return 4 + ((17 if mono else 32) if version == 3 else (9 if mono else 17))


def rebuild(b: bytes, s: Scan) -> bytes:
    """The audio frames back to back, behind a Xing header with their number.

    The file's own header is kept when it has one, with the count corrected:
    it also says how much silence the encoder put around the song, which the
    decoder removes."""
    audio = b"".join(b[start:end] for start, end in s.spans)
    at = _xing_at(s.version, s.mono)
    head, music = bytearray(audio[:s.xing]), audio[s.xing:]
    has_count = head[at:at + 4] in (b"Xing", b"Info") and head[at + 7] & 1
    if not has_count:
        # A silent frame like the first one, at a bitrate that has room for the
        # fields (index 5: 64 kbit/s, 40 for MPEG-2), without a checksum.
        h = bytes([music[0], music[1] | 1, 5 << 4 | music[2] & 0x0C, music[3]])
        head = bytearray(h + bytes(_header(h, 0)[0] - 4))
        head[at:at + 8] = b"Info\0\0\0\1"
    head[at + 8:at + 12] = s.music_frames.to_bytes(4, "big")
    if head[at + 7] & 2:
        head[at + 12:at + 16] = (len(head) + len(music)).to_bytes(4, "big")
    return bytes(head) + music


# --------------------------------------------------------------------------- #
# Descriptions, for error messages and bug reports
# --------------------------------------------------------------------------- #

def container(b: bytes) -> str | None:
    """What the first bytes say the file is, whatever its name says. None when
    they say nothing (an MP3 often does not say either: see `scan`)."""
    if not b:
        return "an empty file"
    if not b[:65536].strip(b"\0"):
        return "nothing but zeros (not downloaded or copied completely)"
    if b[4:8] == b"ftyp":
        return "MP4/M4A (AAC or ALAC)"
    if b[:4] == b"RIFF" and b[8:12] == b"WAVE":
        return "WAV"
    for mark, name in ((b"fLaC", "FLAC"), (b"OggS", "Ogg"), (b"FORM", "AIFF"),
                       (b"\x30\x26\xb2\x75", "WMA"), (b"\x1a\x45\xdf\xa3", "WebM/Matroska"),
                       (b"MAC ", "Monkey's Audio"), (b"wvpk", "WavPack")):
        if b.startswith(mark):
            return name
    if b[0] == 0xFF and b[1:2] and b[1] & 0xF6 == 0xF0:
        return "AAC (ADTS)"
    if b[:64].lstrip().lower().startswith((b"<!doctype", b"<html")):
        return "a web page"
    return None


def describe(b: bytes, s: Scan | None = None) -> str:
    """One line about the file: format, encoder, and where the bytes that are
    not audio are. No file name and nothing out of its tags."""
    size = f"{len(b)} bytes"
    kind = container(b)
    if kind:
        return f"{kind}, {size}"
    s = s or scan(b)
    if not s.frames:
        at = s.id3v2 if s.id3v2 < len(b) else 0
        tag = f", ID3v2 tag {s.id3v2} bytes" if s.id3v2 else ""
        return f"no MP3 audio found, {size}{tag}, data starts {b[at:at + 8].hex()}"
    rates = f"{min(s.kbps)}" if len(s.kbps) == 1 else f"{min(s.kbps)}-{max(s.kbps)}"
    parts = [f"MP3 {_VERSIONS[s.version]} {s.rate} Hz {'mono' if s.mono else 'stereo'} {rates} kbps",
             size, f"{s.music_frames} frames ({s.seconds:.1f} s)",
             s.encoder or "encoder not named", "Xing header" if s.xing else "no Xing header"]
    if s.id3v2:
        parts.append(f"ID3v2 tag {s.id3v2} bytes")
    end = s.spans[-1][1]
    lead = [g for g in s.gaps if g[0] < s.spans[0][0]]
    tail = [g for g in s.gaps if g[0] >= end]
    inside = [g for g in s.gaps if g not in lead and g not in tail]
    for where, gaps in (("before the audio", lead), ("after the audio", tail)):
        parts += [f"{n} bytes {where} ({what})" for _, n, what in gaps]
    if inside:
        at, n, what = max(inside, key=lambda g: g[1])
        parts.append(f"{len(inside)} gap{'s' if len(inside) > 1 else ''} inside the audio "
                     f"(largest {n} bytes at {at}, {what})")
    return ", ".join(parts)
