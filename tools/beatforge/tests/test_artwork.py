"""Artwork in the charts the engine writes (serialize.write_song_folder)."""
import os

import pytest
import simfile

from beatforge import config
from beatforge.adapters.stepmania import serialize

ANALYSIS = {"bpm": 120.0, "offset": 0.0, "duration_s": 60.0, "sections": []}


@pytest.fixture
def song(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ARTWORK_DIR", tmp_path / "artwork")
    audio = tmp_path / "song.ogg"
    audio.write_bytes(b"ogg")
    out = tmp_path / "stepmania" / "song"

    def write():
        serialize.write_song_folder({"title": "T", "artist": "A", "music": "song.ogg"}, ANALYSIS, {},
                                    str(audio), out, formats=("ssc", "sm"))
        tags = {(sf.banner or "", sf.background or "")
                for sf in (simfile.open(str(out / f"song.{x}")) for x in ("ssc", "sm"))}
        assert len(tags) == 1, "both formats name the same artwork"
        return tags.pop()
    write.out, write.waiting = out, tmp_path / "artwork" / "song"
    return write


def test_no_artwork_leaves_the_tags_empty(song):
    assert song() == ("", "")


@pytest.mark.parametrize("ext", serialize.IMAGE_EXTS + serialize.VIDEO_EXTS + ("JPG",))
def test_every_format_survives_generating_again(song, ext):
    song()
    (song.out / f"song-bg.{ext}").write_bytes(b"x")
    want_banner = ""
    if ext.lower() in serialize.IMAGE_EXTS:
        (song.out / f"song-banner.{ext}").write_bytes(b"x")
        want_banner = f"song-banner.{ext}"
    for _ in range(2):
        assert song() == (want_banner, f"song-bg.{ext}")


def test_artwork_picked_before_generating_is_in_the_first_chart(song):
    song.waiting.mkdir(parents=True)
    (song.waiting / "song-banner.jpg").write_bytes(b"banner")
    (song.waiting / "song-bg.mp4").write_bytes(b"bg")
    assert song() == ("song-banner.jpg", "song-bg.mp4")
    assert (song.out / "song-bg.mp4").read_bytes() == b"bg"
    assert not song.waiting.exists()
    assert song() == ("song-banner.jpg", "song-bg.mp4")


def test_waiting_artwork_replaces_older_files(song):
    song.out.mkdir(parents=True)
    (song.out / "song-bg.png").write_bytes(b"old")
    song.waiting.mkdir(parents=True)
    (song.waiting / "song-bg.mp4").write_bytes(b"new")
    assert song() == ("", "song-bg.mp4")
    assert not (song.out / "song-bg.png").exists()


def test_of_two_files_the_one_the_chart_named_is_kept(song):
    song()
    for name, age in (("song-bg.jpg", 100), ("song-bg.mp4", 200)):
        (song.out / name).write_bytes(b"x")
        os.utime(song.out / name, (age, age))
    assert song() == ("", "song-bg.mp4"), "nothing named yet: the newest"
    os.utime(song.out / "song-bg.jpg", (300, 300))
    assert song() == ("", "song-bg.mp4"), "named by the chart it replaces"


def test_another_songs_artwork_is_not_taken(song):
    song.out.mkdir(parents=True)
    for name in ("song-bg-old.png", "song_2-bg.png", "song-banner.txt"):
        (song.out / name).write_bytes(b"x")
    assert song() == ("", "")
