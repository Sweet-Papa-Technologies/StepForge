"""ffmpeg-free audio import (beatforge.audio_convert)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from beatforge import mp3_frames
from beatforge.audio_convert import ConversionError, to_ogg

TOOLS = Path(__file__).resolve().parents[2]


def tone(path, sr=44100, seconds=1.5, channels=2, subtype="PCM_16", fmt="WAV"):
    t = np.arange(int(sr * seconds)) / sr
    y = 0.3 * np.sin(2 * np.pi * 440 * t)
    sf.write(str(path), np.stack([y] * channels, axis=1), sr, format=fmt, subtype=subtype)


def test_wav_and_flac_become_readable_ogg(tmp_path):
    for fmt, sub in (("WAV", "PCM_16"), ("FLAC", "PCM_16")):
        src = tmp_path / f"in.{fmt.lower()}"
        tone(src, fmt=fmt, subtype=sub)
        info = to_ogg(src, tmp_path / f"{fmt}.ogg")
        y, sr = sf.read(str(tmp_path / f"{fmt}.ogg"))
        assert sr == 44100 and y.shape[1] == 2
        assert abs(len(y) / sr - 1.5) < 0.05 and info["seconds"] == 1.5
        assert not (tmp_path / f"{fmt}.ogg.part").exists()


def test_more_than_two_channels_are_folded_to_stereo(tmp_path):
    tone(tmp_path / "six.wav", channels=6)
    assert to_ogg(tmp_path / "six.wav", tmp_path / "six.ogg")["channels"] == 2


def test_cli_reports_json_and_fails_cleanly(tmp_path):
    tone(tmp_path / "a.wav")
    run = lambda *a: subprocess.run([sys.executable, "-m", "beatforge", "to-ogg", *a],
                                    cwd=TOOLS, capture_output=True, text=True,
                                    env={"PYTHONPATH": str(TOOLS), "PATH": ""})
    ok = run("--in", str(tmp_path / "a.wav"), "--out", str(tmp_path / "a.ogg"))
    assert ok.returncode == 0 and json.loads(ok.stdout.splitlines()[-1])["ok"] is True
    bad = run("--in", str(tmp_path / "missing.wav"), "--out", str(tmp_path / "b.ogg"))
    assert bad.returncode == 1 and json.loads(bad.stdout.splitlines()[-1])["ok"] is False


# --------------------------------------------------------------------------- #
# MP3s that libsndfile gives up on (issue #30)
# --------------------------------------------------------------------------- #

SECONDS = 6.0
RATE = 44100


def encode(path, mode, channels=2, rate=RATE):
    """MP3 frames and nothing else: no tags, and no Xing header to say how long
    the song is. Common in older rips. Quiet first, so that a variable bitrate
    starts somewhere else than its average."""
    t = np.arange(int(rate * SECONDS)) / rate
    y = 0.3 * np.sin(2 * np.pi * (300 + 40 * t) * t) + 0.1 * np.random.default_rng(1).standard_normal(len(t)) * (t > 1)
    sf.write(str(path), np.stack([y] * channels, axis=1), rate, format="MP3",
             subtype="MPEG_LAYER_III", bitrate_mode=mode, compression_level=0.5)
    data = path.read_bytes()
    s = mp3_frames.scan(data)
    assert s.xing and len(s.spans) == 1 and abs(s.seconds - SECONDS) < 0.2
    assert (len(s.kbps) == 1) == (mode == "CONSTANT")
    return data[s.spans[0][0] + s.xing:s.spans[0][1]], data


@pytest.fixture(scope="module")
def mp3(tmp_path_factory):
    return encode(tmp_path_factory.mktemp("cbr") / "in.mp3", "CONSTANT")[0]


def lag(a, b):
    """How many samples later the same recording is in b than in a. Not a plain
    comparison: the Ogg encoder never writes the same noise twice."""
    n = 5 * RATE
    return min(range(600), key=lambda k: np.square(a[:n:7] - b[k:k + n:7]).sum())


def convert(tmp_path, data, name="song.mp3"):
    (tmp_path / name).write_bytes(data)
    info = to_ogg(tmp_path / name, tmp_path / "out.ogg")
    return info, sf.read(str(tmp_path / "out.ogg"))[0]


def id3v2(n, fill=b"\0"):
    size = bytes([n >> 21 & 127, n >> 14 & 127, n >> 7 & 127, n & 127])
    return b"ID3\3\0\0" + size + fill * n


ID3V1 = b"TAG" + b"A Secret Title".ljust(30, b"\0") + bytes(95)
LYRICS3 = b"LYRICSBEGIN" + b"la la la " * 400 + b"003611LYRICS200"
# No 0xFF: with one, the decoder may take the noise for a frame and carry on.
NOISE = bytes(np.random.default_rng(3).integers(0, 255, 4096, dtype=np.uint8))


@pytest.mark.parametrize("tail, what", [
    (bytes(4096), "4096 bytes after the audio (zeros)"),
    (bytes(4096) + ID3V1, "4224 bytes after the audio (ID3v1)"),
    (LYRICS3 + ID3V1, "bytes after the audio (ID3v1+Lyrics3)"),
    (NOISE, "4096 bytes after the audio (other data)"),
], ids=["zeros", "zeros+id3v1", "lyrics3+id3v1", "noise"])
def test_an_mp3_with_padding_or_tags_after_the_audio_converts(tmp_path, mp3, tail, what):
    """libsndfile alone fails these with "Unspecified internal error", after
    decoding every second of the song."""
    clean, want = convert(tmp_path, mp3)
    assert clean["method"] == "direct" and "cause" not in clean
    info, got = convert(tmp_path, mp3 + tail)
    assert info["method"] == "frames"
    assert info["cause"].startswith("Unspecified internal error.")
    assert what in info["source"] and "no Xing header" in info["source"]
    # With a length to go by, the decoder also drops its own delay of 529 samples.
    assert lag(got, want) == 529 and len(got) == len(want) - 529


@pytest.mark.parametrize("hole", [bytes(5000), bytes(300_000), NOISE],
                         ids=["zeros", "many zeros", "noise"])
def test_a_hole_inside_the_audio_is_skipped(tmp_path, mp3, hole):
    k = len(mp3) // 2
    info, got = convert(tmp_path, mp3[:k] + hole + mp3[k:])
    assert info["method"] == "frames" and "1 gap inside the audio" in info["source"]
    assert abs(len(got) / RATE - SECONDS) < 0.2 and np.abs(got).max() > 0.2


@pytest.mark.parametrize("channels, rate", [(2, 44100), (1, 44100), (2, 22050), (1, 16000)])
def test_a_variable_bitrate_mp3_without_a_header_is_not_cut_short(tmp_path, channels, rate):
    """libsndfile guesses the length from the first frame's bitrate and reports
    no error: this 6-second song became a 1-second one."""
    frames, _ = encode(tmp_path / "in.mp3", "VARIABLE", channels, rate)
    info, got = convert(tmp_path, frames)
    assert abs(len(got) / rate - SECONDS) < 0.2, info
    # and with junk behind it, which libsndfile alone never gets to
    info, got = convert(tmp_path, frames + bytes(4096))
    assert abs(len(got) / rate - SECONDS) < 0.2, info


def test_a_song_that_imported_before_still_does_if_the_second_attempt_fails(tmp_path, monkeypatch):
    frames, _ = encode(tmp_path / "in.mp3", "VARIABLE")
    monkeypatch.setattr(mp3_frames, "rebuild", lambda b, s: b"\xff not an MP3")
    info, got = convert(tmp_path, frames)
    assert info["method"] == "direct" and len(got) > 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["in.mp3", "out.ogg", "song.mp3"]


def test_the_files_own_header_keeps_the_song_in_place(tmp_path):
    """It says how much silence the encoder added in front. Losing it would move
    the music against the file ffmpeg or a game makes of the same MP3."""
    _, whole = encode(tmp_path / "in.mp3", "CONSTANT")
    direct, want = convert(tmp_path, whole)
    k = len(whole) - 2000
    info, got = convert(tmp_path, whole[:k] + bytes(5000) + whole[k:])
    assert direct["method"] == "direct" and info["method"] == "frames"
    assert lag(got, want) == 0


def test_tags_libsndfile_skips_itself_are_left_to_it(tmp_path, mp3):
    info, _ = convert(tmp_path, id3v2(3000) + mp3 + ID3V1)
    assert info["method"] == "direct"


def test_a_picture_in_a_tag_is_not_taken_for_audio(mp3):
    # A whole MP3 inside a tag is the worst case of "looks like frames".
    tag = id3v2(len(mp3[:20_000])).replace(bytes(20_000), mp3[:20_000])
    s = mp3_frames.scan(tag + mp3 + tag + mp3)
    assert mp3_frames.rebuild(tag + mp3 + tag + mp3, s).endswith(mp3 + mp3)
    assert s.id3v2 == len(tag) and [g[2] for g in s.gaps] == ["ID3v2"]


@pytest.mark.parametrize("data, says", [
    (b"\0\0\0\x20ftypM4A " + bytes(500) + NOISE, "MP4/M4A (AAC or ALAC)"),
    (b"RIFF\0\0\0\0WAVE" + NOISE, "WAV"),
    (b"<!DOCTYPE html><title>404</title>", "a web page"),
    (bytes(9000), "not downloaded"),
    (b"", "an empty file"),
], ids=["m4a", "wav", "html", "zeros", "empty"])
def test_a_file_that_is_not_what_its_name_says_is_named(tmp_path, data, says):
    with pytest.raises(ConversionError) as e:
        convert(tmp_path, data)
    assert says in str(e.value) and says in e.value.source and e.value.cause
    # libsndfile's words for "not a format I know"; the file does exist
    assert "does not exist" not in str(e.value)


def test_a_file_that_is_mostly_something_else_fails_instead_of_losing_music(tmp_path, mp3):
    with pytest.raises(ConversionError) as e:
        convert(tmp_path, mp3 + NOISE * (len(mp3) // len(NOISE)))
    assert "too much of the file" in str(e.value)
    with pytest.raises(ConversionError) as e:
        convert(tmp_path, NOISE * 5)
    assert "no MP3 audio was found" in str(e.value) and "no MP3 audio found" in e.value.source


def test_failures_leave_nothing_behind_and_name_nothing(tmp_path, mp3):
    """The description goes into bug reports: no tag text, no file name."""
    k = len(mp3) // 2
    name = "A Secret Title.mp3"
    info, _ = convert(tmp_path, mp3[:k] + bytes(5000) + mp3[k:] + ID3V1, name)
    assert sorted(p.name for p in tmp_path.iterdir()) == [name, "out.ogg"]
    (tmp_path / "out.ogg").unlink()
    with pytest.raises(ConversionError) as e:
        convert(tmp_path, NOISE, name)
    assert [p.name for p in tmp_path.iterdir()] == [name]
    said = json.dumps([info, str(e.value), e.value.cause, e.value.source])
    assert "Secret" not in said and str(tmp_path) not in said


def test_the_cli_reports_what_was_wrong_with_the_file(tmp_path, mp3):
    def run(data):
        (tmp_path / "a.mp3").write_bytes(data)
        r = subprocess.run([sys.executable, "-m", "beatforge", "to-ogg", "--in", str(tmp_path / "a.mp3"),
                            "--out", str(tmp_path / "a.ogg")], cwd=TOOLS, capture_output=True, text=True)
        return r.returncode, json.loads(r.stdout.splitlines()[-1])
    code, ok = run(mp3 + bytes(4096))
    assert code == 0 and ok["ok"] and ok["method"] == "frames" and "zeros" in ok["source"]
    code, bad = run(NOISE)
    assert code == 1 and not bad["ok"] and bad["cause"] and "4096 bytes" in bad["source"]
