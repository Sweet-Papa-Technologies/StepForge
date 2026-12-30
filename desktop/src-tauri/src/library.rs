//! Song packs, game installation and per-song artwork.
//!
//! A StepMania "pack" is just a folder of song folders under the game's `Songs`
//! directory, so installing is a recursive copy to `<Songs>/<Pack>/<Song>/`.
//! Pack membership is app-side metadata (the engine has no concept of it) and
//! lives in `build/packs.json`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Where the library keeps its audio. A song is in the library when either
/// folder holds an audio file of its name.
pub const TRACK_DIRS: [&str; 2] = ["public/assets/tracks", "assets/tracks"];
const AUDIO_EXTS: [&str; 6] = ["ogg", "wav", "mp3", "flac", "m4a", "aac"];

/// Every audio file in the library's folders.
pub fn audio_files(root: &Path) -> Vec<PathBuf> {
    let is_audio = |p: &Path| {
        let ext = p.extension().and_then(|s| s.to_str()).map(str::to_lowercase);
        p.is_file() && ext.is_some_and(|e| AUDIO_EXTS.contains(&e.as_str()))
    };
    TRACK_DIRS
        .iter()
        .filter_map(|d| std::fs::read_dir(root.join(d)).ok())
        .flat_map(|rd| rd.flatten().map(|e| e.path()))
        .filter(|p| is_audio(p))
        .collect()
}

/// The base of every song in the library.
pub fn song_bases(root: &Path) -> BTreeSet<String> {
    audio_files(root).iter().filter_map(|p| p.file_stem()?.to_str().map(String::from)).collect()
}

/// `base` -> pack name. Songs with no entry are unfiled.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Packs {
    #[serde(default)]
    pub assignments: BTreeMap<String, String>,
}

impl Packs {
    /// Songs filed under `pack`, sorted for a stable install order.
    pub fn songs_in(&self, pack: &str) -> Vec<String> {
        let mut v: Vec<String> = self
            .assignments
            .iter()
            .filter(|(_, p)| p.as_str() == pack)
            .map(|(s, _)| s.clone())
            .collect();
        v.sort();
        v
    }
}

pub fn packs_path(root: &Path) -> PathBuf {
    root.join("build/packs.json")
}

pub fn load_packs(root: &Path) -> Packs {
    std::fs::read_to_string(packs_path(root))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default()
}

pub fn save_packs(root: &Path, p: &Packs) -> Result<(), String> {
    let path = packs_path(root);
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    std::fs::write(path, serde_json::to_string_pretty(p).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())
}

/// The packs, without songs that are no longer in the library. Up to beta 13 a
/// song could only be removed by deleting its file, which left its pack entry
/// (and its charts) behind, and "Install pack" brought it back.
pub fn packs_in_library(root: &Path) -> Packs {
    let songs = song_bases(root);
    let mut p = load_packs(root);
    p.assignments.retain(|base, _| songs.contains(base));
    p
}

/// Forget which pack a song is in.
pub fn unfile(root: &Path, base: &str) -> Result<(), String> {
    let mut p = load_packs(root);
    match p.assignments.remove(base) {
        Some(_) => save_packs(root, &p),
        None => Ok(()),
    }
}

/// The game's `Songs` directory. Mirrors `tools/chartbench/itg_paths.py` so the
/// app and the harness agree, and honours the same env override.
///
/// macOS:   ~/Library/Application Support/ITGmania/Songs
/// Windows: %APPDATA%\ITGmania\Songs
/// Linux:   $XDG_DATA_HOME/Songs, else ~/.itgmania/Songs
pub fn default_songs_dir() -> Option<PathBuf> {
    if let Ok(env) = std::env::var("BEATFORGE_ITG_SONGS") {
        if !env.trim().is_empty() {
            return Some(PathBuf::from(env));
        }
    }
    let home = home_dir()?;
    if cfg!(target_os = "macos") {
        return Some(home.join("Library/Application Support/ITGmania/Songs"));
    }
    if cfg!(target_os = "windows") {
        let base = std::env::var("APPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|_| home.join("AppData/Roaming"));
        return Some(base.join("ITGmania").join("Songs"));
    }
    let xdg = std::env::var("XDG_DATA_HOME").ok().map(PathBuf::from);
    Some(xdg.unwrap_or_else(|| home.join(".itgmania")).join("Songs"))
}

fn home_dir() -> Option<PathBuf> {
    std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .ok()
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty())
}

/// Candidate install roots we know how to detect, for the Settings hint.
pub fn detect_song_dirs() -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Some(home) = home_dir() else { return out };
    let candidates: Vec<PathBuf> = if cfg!(target_os = "macos") {
        vec![
            home.join("Library/Application Support/ITGmania/Songs"),
            home.join("Library/Application Support/StepMania 5/Songs"),
            home.join("Library/Application Support/StepMania 5.1/Songs"),
        ]
    } else if cfg!(target_os = "windows") {
        let base = std::env::var("APPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|_| home.join("AppData/Roaming"));
        vec![
            base.join("ITGmania/Songs"),
            base.join("StepMania 5/Songs"),
            base.join("StepMania 5.1/Songs"),
        ]
    } else {
        let xdg = std::env::var("XDG_DATA_HOME").ok().map(PathBuf::from);
        let root = xdg.unwrap_or_else(|| home.clone());
        vec![
            home.join(".itgmania/Songs"),
            home.join(".stepmania-5.1/Songs"),
            root.join("itgmania/Songs"),
        ]
    };
    for c in candidates {
        if c.is_dir() {
            out.push(c);
        }
    }
    out
}

/// The engine's own working files in an emitted song folder: the run report,
/// per-difficulty design notes, critic and QA scores, preview images and the
/// assist-click tracks the app's player uses. The app reads them from `build/`;
/// a game never does. Copied into a game they cost about 5 MB per song.
pub fn is_work_file(name: &str) -> bool {
    matches!(name, "report.json" | ".saberforge_payload.json")
        || [".assist.ogg", ".design.json", ".critic.json", ".qa.json", ".notefield.png"]
            .iter()
            .any(|suffix| name.ends_with(suffix))
}

/// The engine's own working folders in an emitted song folder: `polisher/`,
/// where the polish stage keeps the chart as the model wrote it, its notes on
/// the song and its report (about 2.5 MB per song, and two more copies of the
/// simfiles). The app opens the report from `build/`; a game never does.
pub fn is_work_dir(name: &str) -> bool {
    name == "polisher"
}

/// Copy an emitted song folder to where a game (or a person) will use it:
/// the charts, the music and the artwork, without the engine's working files
/// and folders. Working files an older version copied into `dest` are
/// removed, so installing a song again also cleans it up.
pub fn copy_song_folder(src: &Path, dest: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dest)?;
    for e in std::fs::read_dir(src)? {
        let e = e?;
        let from = e.path();
        let to = dest.join(e.file_name());
        if from.is_dir() {
            if !is_work_dir(&e.file_name().to_string_lossy()) {
                copy_song_folder(&from, &to)?;
            }
        } else if !is_work_file(&e.file_name().to_string_lossy()) {
            std::fs::copy(&from, &to)?;
        }
    }
    for e in std::fs::read_dir(dest)? {
        let e = e?;
        if e.path().is_file() && is_work_file(&e.file_name().to_string_lossy()) {
            std::fs::remove_file(e.path())?;
        }
    }
    Ok(())
}

/// Rewrite (or insert) a `#TAG:value;` in a simfile.
///
/// STEPFORGE's serializer picks up `<base>-banner.png` / `<base>-bg.png` on its
/// next run, but patching the emitted file directly means artwork applies to the
/// charts you already have without paying for a regeneration.
pub fn set_simfile_tag(path: &Path, tag: &str, value: &str) -> Result<(), String> {
    let src = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let needle = format!("#{tag}:");
    let out = if let Some(i) = src.find(&needle) {
        let rest = &src[i + needle.len()..];
        let end = value_end(rest).ok_or("malformed simfile tag")?;
        format!("{}{}{}{}", &src[..i], needle, value, &rest[end..])
    } else {
        // Insert after the title line, or at the top if there isn't one.
        let anchor = src.find("#TITLE:").map(|i| src[i..].find(';').map(|j| i + j + 1).unwrap_or(0));
        let at = anchor.unwrap_or(0);
        format!("{}\n#{tag}:{value};{}", &src[..at], &src[at..])
    };
    std::fs::write(path, out).map_err(|e| e.to_string())
}

/// A `#TAG`'s value in a simfile, as it is written there. None when it has none.
pub fn simfile_tag(path: &Path, tag: &str) -> Option<String> {
    let src = std::fs::read_to_string(path).ok()?;
    let rest = src.split_once(&format!("#{tag}:"))?.1;
    Some(rest[..value_end(rest)?].trim().to_string()).filter(|v| !v.is_empty())
}

/// Where a tag's value stops: the first `;` that is not escaped.
fn value_end(rest: &str) -> Option<usize> {
    let mut escaped = false;
    for (i, c) in rest.char_indices() {
        match c {
            _ if escaped => escaped = false,
            '\\' => escaped = true,
            ';' => return Some(i),
            _ => {}
        }
    }
    None
}

/// Free text as a simfile value: `:`, `;` and `\` end or alter one, and `//`
/// starts a comment.
pub fn escape_value(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if matches!(c, ':' | ';' | '\\') || (c == '/' && s.contains("//")) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// Write tags (values already escaped) into the simfiles of an emitted folder.
///
/// The Polisher keeps copies of them in `polisher/`, and tells a chart edited by
/// hand from its own by comparing the two, so all of them change together.
/// Returns how many files in `dir` itself were changed.
pub fn set_tags(dir: &Path, tags: &[(&str, &str)]) -> Result<usize, String> {
    let mut n = 0;
    for sub in ["", "polisher", "polisher/base"] {
        for f in simfiles_in(&dir.join(sub)) {
            for (tag, value) in tags {
                set_simfile_tag(&f, tag, value)?;
            }
            n += usize::from(sub.is_empty());
        }
    }
    Ok(n)
}

/// Write a song's title and artist into its charts (see `set_tags`).
pub fn set_song_names(dir: &Path, title: &str, artist: &str) -> Result<usize, String> {
    set_tags(dir, &[("TITLE", &escape_value(title)), ("ARTIST", &escape_value(artist))])
}

/// Was this folder's chart made by StepForge? (Its simfiles say so.) Asked
/// before touching a folder inside a game.
pub fn is_stepforge_song(dir: &Path) -> bool {
    let files = simfiles_in(dir);
    !files.is_empty()
        && files.iter().all(|f| std::fs::read_to_string(f).is_ok_and(|s| s.contains("StepForge")))
}

/// Every simfile in a song folder.
pub fn simfiles_in(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            match p.extension().and_then(|s| s.to_str()) {
                Some("ssc") | Some("sm") => out.push(p),
                _ => {}
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("bf-lib-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn replaces_existing_tag() {
        let d = tmp("tag");
        let f = d.join("a.ssc");
        std::fs::write(&f, "#TITLE:x;\n#BANNER:old.png;\n#BPMS:0=120;\n").unwrap();
        set_simfile_tag(&f, "BANNER", "new.png").unwrap();
        let s = std::fs::read_to_string(&f).unwrap();
        assert!(s.contains("#BANNER:new.png;"));
        assert!(!s.contains("old.png"));
        assert!(s.contains("#BPMS:0=120;"), "other tags must survive");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn names_reach_every_simfile_and_nothing_else_changes() {
        let d = tmp("names");
        std::fs::create_dir_all(d.join("polisher/base")).unwrap();
        let body = "#TITLE:my_song;\n#ARTIST:beatforge;\n#CREDIT:StepForge;\n#BPMS:0=120;\n#NOTES:\n0000\n;\n";
        let files = ["my_song.ssc", "my_song.sm", "polisher/my_song.ssc", "polisher/base/my_song.ssc"];
        for f in files {
            std::fs::write(d.join(f), body).unwrap();
        }
        assert!(is_stepforge_song(&d));
        assert_eq!(set_song_names(&d, "Re: Stop; Go", "AC//DC \\ 봄").unwrap(), 2);
        // Again, over a value that now holds escaped separators.
        assert_eq!(set_song_names(&d, "A;B", "C").unwrap(), 2);
        for f in files {
            let want = body.replace("my_song;", "A\\;B;").replace("beatforge", "C");
            assert_eq!(std::fs::read_to_string(d.join(f)).unwrap(), want, "{f}");
        }
        assert_eq!(escape_value("Re: AC//DC \\ 1/2"), "Re\\: AC\\/\\/DC \\\\ 1\\/2");
        assert_eq!(escape_value("Plain 1/2"), "Plain 1/2");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn inserts_missing_tag_after_title() {
        let d = tmp("ins");
        let f = d.join("a.ssc");
        std::fs::write(&f, "#TITLE:x;\n#BPMS:0=120;\n").unwrap();
        set_simfile_tag(&f, "BACKGROUND", "bg.mp4").unwrap();
        let s = std::fs::read_to_string(&f).unwrap();
        assert!(s.contains("#BACKGROUND:bg.mp4;"));
        assert!(s.find("#TITLE:").unwrap() < s.find("#BACKGROUND:").unwrap());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn installs_into_pack_song_layout() {
        let d = tmp("install");
        // An emitted song folder…
        let src = d.join("build/stepmania/my_song");
        std::fs::create_dir_all(src.join("nested")).unwrap();
        std::fs::write(src.join("my_song.ssc"), "#TITLE:x;").unwrap();
        std::fs::write(src.join("my_song.sm"), "#TITLE:x;").unwrap();
        std::fs::write(src.join("my_song.ogg"), "audio").unwrap();
        std::fs::write(src.join("my_song-banner.png"), "png").unwrap();
        std::fs::write(src.join("nested/extra.png"), "png").unwrap();
        // …and the polish stage's folder: the chart before the polish, its report.
        std::fs::create_dir_all(src.join("polisher/base")).unwrap();
        for f in ["polisher/report.html", "polisher/my_song.ssc", "polisher/base/my_song.ssc",
                  "polisher/base/my_song.sm", "polisher/songmap.json"] {
            std::fs::write(src.join(f), "polisher").unwrap();
        }
        // …with the engine's working files beside the charts.
        for f in ["report.json", "hard.assist.ogg", "hard.design.json", "hard.critic.json",
                  "hard.qa.json", "hard.notefield.png", "nested/easy.notefield.png"] {
            std::fs::write(src.join(f), "work").unwrap();
        }

        // An older version already installed the song, working files included.
        let songs = d.join("Songs");
        let dest = songs.join("My Pack").join("my_song");
        std::fs::create_dir_all(&dest).unwrap();
        std::fs::write(dest.join("easy.assist.ogg"), "stale").unwrap();
        std::fs::write(dest.join("my_song.sm"), "stale").unwrap();

        // Copied to <Songs>/<Pack>/<Song>/ the way the game expects.
        copy_song_folder(&src, &dest).unwrap();

        for f in ["my_song.ssc", "my_song.sm", "my_song.ogg", "my_song-banner.png", "nested/extra.png"] {
            assert!(dest.join(f).is_file(), "{f} is game content");
        }
        for f in ["report.json", "hard.assist.ogg", "hard.design.json", "hard.critic.json",
                  "hard.qa.json", "hard.notefield.png", "nested/easy.notefield.png",
                  "easy.assist.ogg"] {
            assert!(!dest.join(f).exists(), "{f} is a working file");
        }
        assert!(!dest.join("polisher").exists(), "the polish stage's folder is not game content");
        assert_eq!(std::fs::read_to_string(dest.join("my_song.sm")).unwrap(), "#TITLE:x;");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn game_content_is_never_a_work_file() {
        for f in ["song.ogg", "song.ssc", "song.sm", "song-bg.png", "Info.dat", "ExpertPlus.dat",
                  "cover.jpg", "song.egg", "bg.mp4", "lyrics.lrc"] {
            assert!(!is_work_file(f), "{f}");
        }
    }

    #[test]
    fn selects_only_songs_in_the_requested_pack() {
        let mut p = Packs::default();
        p.assignments.insert("zeta".into(), "Mix A".into());
        p.assignments.insert("alpha".into(), "Mix A".into());
        p.assignments.insert("beta".into(), "Mix B".into());

        // Sorted, and scoped to the requested pack only.
        assert_eq!(p.songs_in("Mix A"), vec!["alpha".to_string(), "zeta".to_string()]);
        assert_eq!(p.songs_in("Mix B"), vec!["beta".to_string()]);
        assert!(p.songs_in("Nonexistent").is_empty());
    }

    #[test]
    fn pack_assignments_round_trip() {
        let d = tmp("packs");
        let mut p = Packs::default();
        p.assignments.insert("song_a".into(), "My Pack".into());
        save_packs(&d, &p).unwrap();
        let back = load_packs(&d);
        assert_eq!(back.assignments.get("song_a").map(String::as_str), Some("My Pack"));
        // Missing file is an empty set, not an error.
        assert!(load_packs(&d.join("nope")).assignments.is_empty());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Songs deleted by hand in an older version leave their pack entry behind.
    #[test]
    fn a_song_no_longer_in_the_library_is_in_no_pack() {
        let d = tmp("gone");
        for (dir, file) in [("public/assets/tracks", "here.ogg"), ("assets/tracks", "unconverted.MP3")] {
            std::fs::create_dir_all(d.join(dir)).unwrap();
            std::fs::write(d.join(dir).join(file), "audio").unwrap();
        }
        std::fs::write(d.join("assets/tracks/gone.txt"), "not audio").unwrap();
        let mut p = Packs::default();
        for s in ["here", "unconverted", "gone"] {
            p.assignments.insert(s.into(), "Mix".into());
        }
        save_packs(&d, &p).unwrap();
        assert_eq!(packs_in_library(&d).songs_in("Mix"), vec!["here", "unconverted"]);
        // The entry itself is kept: the file may only be missing for now.
        assert_eq!(load_packs(&d).assignments.len(), 3);
        unfile(&d, "gone").unwrap();
        unfile(&d, "never_filed").unwrap();
        assert_eq!(load_packs(&d).assignments.len(), 2);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn songs_dir_is_platform_shaped() {
        // The env override always wins, on every platform.
        std::env::set_var("BEATFORGE_ITG_SONGS", "/tmp/custom-songs");
        assert_eq!(default_songs_dir().unwrap(), PathBuf::from("/tmp/custom-songs"));
        std::env::remove_var("BEATFORGE_ITG_SONGS");

        let d = default_songs_dir().expect("a default path on every platform");
        assert!(d.ends_with("Songs"), "should point at a Songs dir, got {d:?}");
    }
}
