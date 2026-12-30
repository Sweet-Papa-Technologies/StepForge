"""What a song is called in its simfile (config.track_meta)."""
import json

import pytest

from beatforge import config
from beatforge.adapters.stepmania import adapter


@pytest.fixture
def saved(tmp_path, monkeypatch):
    path = tmp_path / "song_meta.json"
    monkeypatch.setattr(config, "SONG_META_PATH", path)
    return path


def test_the_saved_name_wins(saved, monkeypatch):
    monkeypatch.setitem(config.TRACK_META, "s", ("Registered", "Someone"))
    assert config.track_meta("s") == ("Registered", "Someone")
    saved.write_text(json.dumps({"s": {"title": "밤편지", "artist": "아이유"}}), encoding="utf-8")
    assert config.track_meta("s") == ("밤편지", "아이유")
    assert adapter._track_meta("s", {}) == {"title": "밤편지", "artist": "아이유", "music": "s.ogg"}


def test_the_apps_export_folder_name_is_not_the_engines_concern(saved):
    saved.write_text(json.dumps({"s": {"title": "T", "artist": "A", "folder": "A - T"}}), encoding="utf-8")
    assert config.track_meta("s") == ("T", "A")


def test_an_unnamed_song_gets_its_file_name_and_no_artist(saved):
    assert config.track_meta("my_new_song") == ("My New Song", "")


@pytest.mark.parametrize("text", ["{ not json", "[]", '{"my_song": null}', '{"my_song": "x"}'])
def test_a_damaged_file_never_stops_a_chart(saved, text):
    saved.write_text(text)
    assert config.track_meta("my_song") == ("My Song", "")
