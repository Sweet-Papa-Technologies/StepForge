//! What a song is called: its title and artist, and the folder it is exported to.
//!
//! Kept in `build/song_meta.json`, beside `packs.json`: user data, which an app
//! update leaves alone. (Up to beta 12 names were appended to the engine's
//! `config.py`, which an update replaces; `adopt_legacy` saves those first.)
//! The engine reads the same file (`config.track_meta`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use lofty::file::TaggedFileExt;
use lofty::probe::Probe;
use lofty::tag::Accessor;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SongMeta {
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub artist: String,
    /// Folder name in a game or an export; blank = the song's base, as it was for
    /// every song before beta 14 (see `installs::folder_of`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub folder: String,
}

fn named(title: &str, artist: &str) -> SongMeta {
    SongMeta { title: title.into(), artist: artist.into(), folder: String::new() }
}

/// Track id -> what it is called.
pub type Names = BTreeMap<String, SongMeta>;

pub fn path(root: &Path) -> PathBuf {
    root.join("build/song_meta.json")
}

/// The saved names. A missing file is no names; a damaged one is an error, so
/// that saving one song never throws the others away.
pub fn load(root: &Path) -> Result<Names, String> {
    let p = path(root);
    match std::fs::read_to_string(&p) {
        Ok(t) => serde_json::from_str(&t).map_err(|e| format!("{} is damaged: {e}", p.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Names::new()),
        Err(e) => Err(format!("could not read {}: {e}", p.display())),
    }
}

fn store(root: &Path, names: &Names) -> Result<(), String> {
    let p = path(root);
    let dir = p.parent().ok_or("no build folder")?;
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let tmp = dir.join("song_meta.json.tmp");
    let text = serde_json::to_string_pretty(names).map_err(|e| e.to_string())?;
    std::fs::write(&tmp, text).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, &p).map_err(|e| e.to_string())
}

/// One line, trimmed: a pasted value must not break a simfile.
fn clean(s: &str) -> String {
    s.split(|c: char| c.is_control()).map(str::trim).filter(|p| !p.is_empty()).collect::<Vec<_>>().join(" ")
}

/// Save a song's title and artist, and with `folder` its folder name (already
/// made safe). Without, it keeps the one it has.
pub fn save(root: &Path, id: &str, title: &str, artist: &str, folder: Option<&str>) -> Result<SongMeta, String> {
    let mut meta = SongMeta { title: clean(title), artist: clean(artist), folder: String::new() };
    if id.trim().is_empty() {
        return Err("no song given".into());
    }
    if meta.title.is_empty() {
        return Err("a song needs a title".into());
    }
    let mut names = load(root)?;
    let had = names.get(id).map(|m| m.folder.as_str()).unwrap_or_default();
    meta.folder = folder.unwrap_or(had).to_string();
    names.insert(id.to_string(), meta.clone());
    store(root, &names)?;
    Ok(meta)
}

/// Forget what these songs are called.
pub fn forget(root: &Path, ids: &[&str]) -> Result<(), String> {
    let mut names = load(root)?;
    let before = names.len();
    names.retain(|id, _| !ids.contains(&id.as_str()));
    if names.len() == before {
        return Ok(());
    }
    store(root, &names)
}

/// The marker beta 12 and earlier wrote above the names they added to config.py.
const LEGACY_MARKER: &str = "# --- Registered from StepForge Desktop ---";

/// Names an earlier version saved in the workspace's config.py, moved to
/// `song_meta.json`. Must run before an update replaces that file. A name
/// already saved here wins.
pub fn adopt_legacy(root: &Path) -> Result<usize, String> {
    let Ok(src) = std::fs::read_to_string(root.join("tools/beatforge/config.py")) else {
        return Ok(0);
    };
    let Some(at) = src.find(LEGACY_MARKER) else { return Ok(0) };
    let mut names = load(root)?;
    let before = names.len();
    for line in src[at..].lines() {
        if let Some((id, meta)) = legacy_line(line.trim()) {
            names.entry(id).or_insert(meta);
        }
    }
    let added = names.len() - before;
    if added > 0 {
        store(root, &names)?;
    }
    Ok(added)
}

/// `TRACK_META['id'] = ('Title', 'Artist')`, with the escapes it was written with.
fn legacy_line(line: &str) -> Option<(String, SongMeta)> {
    let parts = python_strings(line.strip_prefix("TRACK_META[")?);
    match parts.as_slice() {
        [id, title, artist] if !title.is_empty() => {
            Some((id.clone(), named(title, artist)))
        }
        _ => None,
    }
}

/// The quoted strings in a line of Python, unescaped.
pub fn python_strings(s: &str) -> Vec<String> {
    let (mut out, mut cur, mut quote) = (Vec::new(), String::new(), None);
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        match quote {
            None if c == '\'' || c == '"' => quote = Some(c),
            None => {}
            Some(_) if c == '\\' => cur.extend(chars.next()),
            Some(q) if c == q => {
                out.push(std::mem::take(&mut cur));
                quote = None;
            }
            Some(_) => cur.push(c),
        }
    }
    out
}

/// What to call an audio file: its own tags, and its file name for what they
/// leave out. A suggestion, for the user to correct.
pub fn suggest(file: &Path) -> SongMeta {
    let stem = file.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let tags = read_tags(file).unwrap_or_default();
    let guess = from_file_name(stem);
    if tags.title.is_empty() {
        // The artist the file states beats one guessed from its name.
        let artist = if tags.artist.is_empty() { guess.artist } else { tags.artist };
        return named(&guess.title, &artist);
    }
    tags
}

fn read_tags(file: &Path) -> Option<SongMeta> {
    let tagged = Probe::open(file).ok()?.guess_file_type().ok()?.read().ok()?;
    let find = |get: &dyn Fn(&lofty::tag::Tag) -> Option<String>| {
        tagged.primary_tag().into_iter().chain(tagged.tags()).filter_map(get).map(|s| clean(&s)).find(|s| !s.is_empty())
    };
    Some(named(
        &find(&|t| t.title().map(|s| s.to_string())).unwrap_or_default(),
        &find(&|t| t.artist().map(|s| s.to_string())).unwrap_or_default(),
    ))
}

/// `01 - Artist - Song_Name` -> Artist, Song Name.
pub fn from_file_name(stem: &str) -> SongMeta {
    let spaced = stem.replace('_', " ");
    let name = spaced.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut rest = name.as_str();
    // A track number: "01 - ", "3. ", "07 ". Not "99 Luftballons" or "7 rings".
    let digits = rest.chars().take_while(char::is_ascii_digit).count();
    if (1..=2).contains(&digits) {
        let after = &rest[digits..];
        let cut = after
            .strip_prefix(" - ")
            .or_else(|| after.strip_prefix(". "))
            .or_else(|| after.strip_prefix(' ').filter(|_| rest.starts_with('0')));
        if let Some(r) = cut.filter(|r| !r.trim().is_empty()) {
            rest = r.trim();
        }
    }
    let parts = rest.split_once(" - ").or_else(|| rest.split_once(" – "));
    match parts {
        Some((a, t)) if !a.trim().is_empty() && !t.trim().is_empty() => {
            named(t.trim(), a.trim())
        }
        _ => named(if rest.is_empty() { "Song" } else { rest }, ""),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("bf-meta-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }
    fn m(title: &str, artist: &str) -> SongMeta {
        named(title, artist)
    }

    #[test]
    fn names_survive_a_round_trip_and_stay_on_one_line() {
        let d = tmp("round");
        save(&d, "a", " Don't \"Stop\"\nNow ", "봄; Day", None).unwrap();
        save(&d, "b", "Two", "", None).unwrap();
        let n = load(&d).unwrap();
        assert_eq!(n["a"], m("Don't \"Stop\" Now", "봄; Day"));
        assert_eq!(n["b"], m("Two", ""));
        assert!(save(&d, "a", "  ", "x", None).is_err(), "a title is required");
        assert!(!std::fs::read_to_string(path(&d)).unwrap().contains("folder"), "as beta 13 writes it");
        // A folder name stays until another is given.
        save(&d, "a", "T", "A", Some("A - T")).unwrap();
        save(&d, "a", "New", "A", None).unwrap();
        assert_eq!(load(&d).unwrap()["a"].folder, "A - T");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_damaged_file_is_never_overwritten() {
        let d = tmp("damaged");
        std::fs::create_dir_all(d.join("build")).unwrap();
        std::fs::write(path(&d), "{ not json").unwrap();
        assert!(save(&d, "a", "T", "A", None).is_err());
        assert_eq!(std::fs::read_to_string(path(&d)).unwrap(), "{ not json");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn names_saved_by_beta_12_are_adopted_once() {
        let d = tmp("legacy");
        std::fs::create_dir_all(d.join("tools/beatforge")).unwrap();
        let line = "TRACK_META['don_t'] = ('Don\\'t (Stop)', 'A \\\\ B')";
        std::fs::write(
            d.join("tools/beatforge/config.py"),
            format!("TRACK_META['fm2_x'] = ('Shipped', 'Us')\n\n{LEGACY_MARKER}\n{line}\nTRACK_META['mine'] = ('Old', '')\n"),
        )
        .unwrap();
        save(&d, "mine", "New", "Me", None).unwrap();
        assert_eq!(adopt_legacy(&d).unwrap(), 1);
        let n = load(&d).unwrap();
        assert_eq!(n["don_t"], m("Don't (Stop)", "A \\ B"));
        assert_eq!(n["mine"], m("New", "Me"), "a newer name wins");
        assert!(!n.contains_key("fm2_x"), "names the engine ships are not the user's");
        assert_eq!(adopt_legacy(&d).unwrap(), 0);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_file_name_gives_a_sensible_first_guess() {
        assert_eq!(from_file_name("BTS - Spring Day"), m("Spring Day", "BTS"));
        assert_eq!(from_file_name("01 - NewJeans - Ditto"), m("Ditto", "NewJeans"));
        assert_eq!(from_file_name("03. some_song"), m("some song", ""));
        assert_eq!(from_file_name("07 Intro"), m("Intro", ""));
        assert_eq!(from_file_name("99 Luftballons"), m("99 Luftballons", ""));
        assert_eq!(from_file_name("7 rings"), m("7 rings", ""));
        assert_eq!(from_file_name("아이유 - 밤편지"), m("밤편지", "아이유"));
        assert_eq!(from_file_name("01"), m("01", ""));
        assert_eq!(from_file_name("___").title, "Song");
    }

    /// A one-second WAV with a LIST/INFO chunk.
    fn wav(info: &[(&str, &str)]) -> Vec<u8> {
        let mut list = b"INFO".to_vec();
        for (k, v) in info {
            let mut b = v.as_bytes().to_vec();
            b.push(0);
            list.extend(k.as_bytes());
            list.extend((b.len() as u32).to_le_bytes());
            if b.len() % 2 == 1 {
                b.push(0);
            }
            list.extend(b);
        }
        let data = vec![0u8; 16000];
        let mut body = b"WAVEfmt ".to_vec();
        body.extend(16u32.to_le_bytes());
        body.extend([1, 0, 1, 0]);
        body.extend(8000u32.to_le_bytes());
        body.extend(16000u32.to_le_bytes());
        body.extend([2, 0, 16, 0]);
        body.extend(b"data");
        body.extend((data.len() as u32).to_le_bytes());
        body.extend(data);
        if !info.is_empty() {
            body.extend(b"LIST");
            body.extend((list.len() as u32).to_le_bytes());
            body.extend(list);
        }
        let mut out = b"RIFF".to_vec();
        out.extend((body.len() as u32).to_le_bytes());
        out.extend(body);
        out
    }

    #[test]
    fn tags_beat_the_file_name_which_fills_the_gaps() {
        let d = tmp("tags");
        let f = d.join("Wrong - Name.wav");
        std::fs::write(&f, wav(&[("INAM", "Real Title"), ("IART", "Real Artist")])).unwrap();
        assert_eq!(suggest(&f), m("Real Title", "Real Artist"));
        std::fs::write(&f, wav(&[("IART", "Real Artist")])).unwrap();
        assert_eq!(suggest(&f), m("Name", "Real Artist"));
        std::fs::write(&f, wav(&[])).unwrap();
        assert_eq!(suggest(&f), m("Name", "Wrong"));
        std::fs::write(&f, "not audio").unwrap();
        assert_eq!(suggest(&f), m("Name", "Wrong"));
        let _ = std::fs::remove_dir_all(&d);
    }
}
