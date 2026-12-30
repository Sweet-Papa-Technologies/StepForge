//! Where a song's folder goes in a game, or when it is exported.
//!
//! A song is `<Songs>/<Pack>/<Folder>/`. The folder name is the user's to choose
//! (`songmeta`), as is the pack, so a song that is installed can later belong
//! somewhere else. The app therefore records where it put each song, in
//! `build/installed.json`, and moves that copy the next time it is installed.
//! It never goes looking for other copies: the same song may be in packs that
//! were made by hand.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::{library, songmeta};

/// The pack of a song that was never filed under one.
pub const DEFAULT_PACK: &str = "StepForge";
/// Long enough for `Artist - Title`, short enough for a Windows path with the
/// game's folder, the pack and a file name around it.
const MAX_CHARS: usize = 80;
/// Most file systems stop at 255 bytes for one name.
const MAX_BYTES: usize = 240;

/// `name` as a folder that can be made on Windows, macOS and Linux alike, or ""
/// when nothing of it is left. Letters of every script are kept.
pub fn safe_folder(name: &str) -> String {
    let swapped: String = name
        .chars()
        .filter_map(|c| match c {
            '/' | '\\' | '|' | ':' => Some('-'),
            '"' => Some('\''),
            '<' | '>' | '?' | '*' => None,
            c if c.is_control() => Some(' '),
            c => Some(c),
        })
        .collect();
    let one_line = swapped.split_whitespace().collect::<Vec<_>>().join(" ");
    // A leading dot hides the folder; Windows drops dots and spaces at the end.
    let start = one_line.trim_start_matches(['.', ' ']);
    let mut out = String::new();
    for c in start.chars().take(MAX_CHARS) {
        if out.len() + c.len_utf8() > MAX_BYTES {
            break;
        }
        out.push(c);
    }
    out.truncate(out.trim_end_matches(['.', ' ']).len());
    // Devices on Windows, whatever follows the dot.
    let stem = out.split('.').next().unwrap_or("").trim_end().to_uppercase();
    let numbered = ["COM", "LPT"].iter().any(|d| {
        stem.strip_prefix(d).is_some_and(|n| matches!(n, "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"))
    });
    if numbered || matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$") {
        out.insert(0, '_');
    }
    out
}

/// The folder a song is given unless the user names one: `Artist - Title`, or
/// the title alone. Numbered when another song in the library has it.
pub fn default_folder(root: &Path, base: &str, title: &str, artist: &str) -> String {
    let (title, artist) = (title.trim(), artist.trim());
    let wanted = safe_folder(&if artist.is_empty() { title.to_string() } else { format!("{artist} - {title}") });
    if wanted.is_empty() {
        return base.to_string();
    }
    let names = songmeta::load(root).unwrap_or_default();
    // A song without a saved name goes by its id (see `folder_of`).
    let of = |id: &String, m: &songmeta::SongMeta| if m.folder.is_empty() { id.to_lowercase() } else { m.folder.to_lowercase() };
    let taken: Vec<String> = names.iter().filter(|(id, _)| *id != base).map(|(id, m)| of(id, m)).collect();
    let numbered = (2..).map(|n| format!("{wanted} ({n})"));
    std::iter::once(wanted.clone()).chain(numbered).find(|f| !taken.contains(&f.to_lowercase())).unwrap_or(wanted)
}

/// The folder name of a song: the one saved, else its base, which is what every
/// song up to beta 13 is installed as. `id` is its key in `song_meta.json`.
pub fn folder_of(root: &Path, id: &str, base: &str) -> String {
    let saved = songmeta::load(root).unwrap_or_default().remove(id).map(|m| safe_folder(&m.folder));
    saved.filter(|f| !f.is_empty()).unwrap_or_else(|| base.to_string())
}

/// `<Songs>/<Pack>/<Folder>`. A pack is typed freely; one whose folder is there
/// already is used as it is.
pub fn place(songs: &Path, pack: &str, folder: &str) -> PathBuf {
    let as_typed = !pack.contains(['/', '\\']) && !pack.starts_with('.') && songs.join(pack).is_dir();
    let pack = match safe_folder(pack) {
        _ if as_typed && !pack.trim().is_empty() => pack.to_string(),
        safe if safe.is_empty() => DEFAULT_PACK.to_string(),
        safe => safe,
    };
    songs.join(pack).join(folder)
}

/// Is `dir` a copy of this song that the app made? The files in it carry the
/// song's base whatever the folder is called.
fn is_copy_of(dir: &Path, base: &str) -> bool {
    let has = |file: String| dir.join(file).is_file();
    let steps = ["ssc", "sm"].iter().any(|x| has(format!("{base}.{x}"))) && library::is_stepforge_song(dir);
    // A SaberForge map, which is only ever exported.
    steps || (has("Info.dat".into()) && ["ogg", "egg"].iter().any(|x| has(format!("{base}.{x}"))))
}

/// Both paths lead to one folder, perhaps spelled differently (`Song`, `song`).
fn same_folder(a: &Path, b: &Path) -> bool {
    matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

type Record = BTreeMap<String, Vec<PathBuf>>;

fn record_path(root: &Path) -> PathBuf {
    root.join("build/installed.json")
}
fn load_record(root: &Path) -> Record {
    std::fs::read_to_string(record_path(root)).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
}
fn remember(root: &Path, base: &str, copies: Vec<PathBuf>) -> Result<(), String> {
    // A bulk run installs songs while the user saves others.
    static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());
    let _held = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut r = load_record(root);
    if r.get(base).map_or(copies.is_empty(), |was| *was == copies) {
        return Ok(());
    }
    if copies.is_empty() {
        r.remove(base);
    } else {
        r.insert(base.into(), copies);
    }
    let p = record_path(root);
    std::fs::create_dir_all(p.parent().ok_or("no build folder")?).map_err(|e| e.to_string())?;
    std::fs::write(p, serde_json::to_string_pretty(&r).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
}

/// Every copy of the song the app put in a game and that is still there: the
/// recorded ones, and one where it would go now, `here`. Versions up to beta 13
/// kept no record.
pub fn copies(root: &Path, base: &str, here: Option<PathBuf>) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    for p in load_record(root).remove(base).unwrap_or_default().into_iter().chain(here) {
        if is_copy_of(&p, base) && !out.iter().any(|o| same_folder(o, &p)) {
            out.push(p);
        }
    }
    out
}

/// Record the copies there are, before the song's pack or folder name changes
/// and `here` no longer says where to look.
pub fn note_copies(root: &Path, base: &str, here: Option<PathBuf>) -> Result<(), String> {
    match copies(root, base, here) {
        found if found.is_empty() => Ok(()),
        found => remember(root, base, found),
    }
}

/// Drop the copies from the record that are not in the game any more.
pub fn forget_missing(root: &Path, base: &str) -> Result<(), String> {
    remember(root, base, copies(root, base, None))
}

/// Is a copy in the game's folder `songs` anywhere else than `here`, where
/// installing puts it now?
pub fn to_move(root: &Path, base: &str, songs: &Path, here: &Path) -> bool {
    copies(root, base, None).iter().any(|p| p.starts_with(songs) && p != here)
}

/// What is in the way of putting the song at `dest`, if anything is: a folder
/// that is not a copy of it.
fn occupant(dest: &Path, base: &str) -> Option<String> {
    if !dest.exists() || is_copy_of(dest, base) {
        return None;
    }
    if let Some(chart) = library::simfiles_in(dest).first() {
        let title = library::simfile_tag(chart, "TITLE").unwrap_or_default().replace('\\', "");
        return Some(if title.is_empty() { "another song".into() } else { format!("“{title}”") });
    }
    let hidden = |e: &std::fs::DirEntry| e.file_name().to_string_lossy().starts_with('.');
    let empty = dest.is_dir() && std::fs::read_dir(dest).is_ok_and(|rd| rd.flatten().all(|e| hidden(&e)));
    (!empty).then(|| "something else".into())
}

fn taken(dest: &Path, by: &str) -> String {
    let name = |p: Option<&Path>| p.and_then(Path::file_name).unwrap_or_default().to_string_lossy().into_owned();
    format!(
        "the folder “{}” in “{}” already holds {by}. Give this song another export folder name.",
        name(Some(dest)),
        name(dest.parent())
    )
}

/// Copy an emitted song folder to `dest`, unless something else is there.
pub fn export(src: &Path, dest: &Path, base: &str) -> Result<(), String> {
    if let Some(by) = occupant(dest, base) {
        return Err(taken(dest, &by));
    }
    library::copy_song_folder(src, dest).map_err(|e| e.to_string())
}

/// Put the song at `dest`, inside the game's folder `songs`, and leave no other
/// copy of it there: one installed under an earlier name or pack is moved.
pub fn install(root: &Path, songs: &Path, src: &Path, dest: &Path, base: &str) -> Result<(), String> {
    let recorded = load_record(root).remove(base).unwrap_or_default();
    // A copy that was interrupted has no chart in it yet, but it is ours.
    let unfinished = recorded.iter().any(|p| p == dest) && library::simfiles_in(dest).is_empty();
    if let Some(by) = occupant(dest, base).filter(|_| !unfinished) {
        return Err(taken(dest, &by));
    }
    let (mut old, elsewhere): (Vec<PathBuf>, Vec<PathBuf>) =
        copies(root, base, None).into_iter().partition(|p| p.starts_with(songs));
    let pack = dest.parent().ok_or("no pack folder")?;
    std::fs::create_dir_all(pack).map_err(|e| format!("could not make {}: {e}", pack.display()))?;
    if let Some(i) = old.iter().position(|p| same_folder(p, dest)) {
        // Where it already is. Only its spelling can differ.
        let was = old.remove(i);
        if was != dest {
            let _ = std::fs::rename(&was, dest);
        }
    } else if !dest.exists() {
        // Moved rather than copied anew, so what the player added goes with it.
        // Where that fails it is copied, and the old one removed below.
        if old.last().is_some_and(|was| std::fs::rename(was, dest).is_ok()) {
            old.pop();
        }
    }
    let note = |left: &[PathBuf]| {
        let all = std::iter::once(dest.to_path_buf()).chain(left.iter().cloned()).chain(elsewhere.iter().cloned());
        remember(root, base, all.collect())
    };
    note(&old)?;
    library::copy_song_folder(src, dest).map_err(|e| e.to_string())?;
    let mut left = Vec::new();
    for p in old {
        if let Err(e) = std::fs::remove_dir_all(&p) {
            left.push((p, e));
        }
    }
    note(&left.iter().map(|(p, _)| p.clone()).collect::<Vec<_>>())?;
    match left.first() {
        None => Ok(()),
        Some((p, e)) => Err(format!("it is installed, but the old copy at {} could not be removed: {e}", p.display())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("bf-inst-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("Songs")).unwrap();
        d
    }
    fn put(p: PathBuf, text: &str) {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    }
    /// A charted song in the workspace; returns its folder.
    fn charted(root: &Path, base: &str, title: &str) -> PathBuf {
        let dir = root.join("build/stepmania").join(base);
        put(dir.join(format!("{base}.ssc")), &format!("#TITLE:{title};\n#CREDIT:StepForge;\n"));
        put(dir.join(format!("{base}.ogg")), "audio");
        dir
    }
    /// Every song folder in the game, as `Pack/Folder`.
    fn in_game(root: &Path) -> Vec<String> {
        let mut v = Vec::new();
        for pack in std::fs::read_dir(root.join("Songs")).unwrap().flatten() {
            for song in std::fs::read_dir(pack.path()).unwrap().flatten() {
                v.push(format!("{}/{}", pack.file_name().to_string_lossy(), song.file_name().to_string_lossy()));
            }
        }
        v.sort();
        v
    }
    fn go(root: &Path, base: &str, pack: &str, folder: &str) -> Result<(), String> {
        let songs = root.join("Songs");
        install(root, &songs, &root.join("build/stepmania").join(base), &place(&songs, pack, folder), base)
    }

    #[test]
    fn folder_names_are_safe_everywhere() {
        for (name, want) in [
            ("BTS - Spring Day", "BTS - Spring Day"),
            ("아이유 - 밤편지", "아이유 - 밤편지"),
            ("Zoë Bäng - Où ça ñ", "Zoë Bäng - Où ça ñ"),
            ("米津玄師 - 感電", "米津玄師 - 感電"),
            ("AC/DC - T.N.T.", "AC-DC - T.N.T"),
            ("Re: Stop | \"Go\"?", "Re- Stop - 'Go'"),
            ("a<b>*c", "abc"),
            ("..\\..\\x", "-..-x"),
            ("  ..hidden  ", "hidden"),
            ("line\nbreak\tand\u{0}nul", "line break and nul"),
            ("trailing. . ", "trailing"),
            ("con", "_con"),
            ("NUL.txt", "_NUL.txt"),
            ("com1", "_com1"),
            ("COM10", "COM10"),
            ("Console", "Console"),
            ("???", ""),
            ("...", ""),
            ("", ""),
        ] {
            let got = safe_folder(name);
            assert_eq!(got, want, "{name:?}");
            assert_eq!(safe_folder(&got), got, "{name:?} is stable");
        }
        for long in ["x".repeat(300), "봄".repeat(300), "🎵".repeat(300), format!("{}. y", "x".repeat(78))] {
            let got = safe_folder(&long);
            assert!(got.chars().count() <= MAX_CHARS && got.len() <= MAX_BYTES && !got.ends_with(['.', ' ']), "{got}");
            std::fs::create_dir_all(tmp("long").join(got)).unwrap();
        }
    }

    #[test]
    fn a_new_song_is_named_after_itself_and_never_after_another() {
        let d = tmp("default");
        assert_eq!(default_folder(&d, "a", "Ditto", "NewJeans"), "NewJeans - Ditto");
        assert_eq!(default_folder(&d, "a", "Ditto", " "), "Ditto");
        assert_eq!(default_folder(&d, "a_1", "???", ""), "a_1");
        songmeta::save(&d, "a", "Ditto", "NewJeans", Some("NewJeans - Ditto")).unwrap();
        assert_eq!(default_folder(&d, "a", "Ditto", "NewJeans"), "NewJeans - Ditto", "its own name is free");
        assert_eq!(default_folder(&d, "b", "DITTO", "newjeans"), "newjeans - DITTO (2)");
        assert_eq!(folder_of(&d, "a", "a"), "NewJeans - Ditto");
        songmeta::save(&d, "old", "Old Song", "Me", None).unwrap();
        assert_eq!(folder_of(&d, "old", "old"), "old", "a song from beta 13 keeps its folder");
        assert_eq!(default_folder(&d, "c", "Old", ""), "Old (2)", "and no other song is given it");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_pack_stays_inside_the_games_folder() {
        let s = tmp("pack").join("Songs");
        assert_eq!(place(&s, "My Mix", "x"), s.join("My Mix/x"));
        assert_eq!(place(&s, "AC/DC", "x"), s.join("AC-DC/x"));
        assert_eq!(place(&s, "..", "x"), s.join("StepForge/x"));
        assert_eq!(place(&s, " ", "x"), s.join("StepForge/x"));
        if cfg!(unix) {
            std::fs::create_dir_all(s.join("What?")).unwrap();
            assert_eq!(place(&s, "What?", "x"), s.join("What?/x"), "a pack that is there keeps its name");
        }
    }

    #[test]
    fn renaming_or_moving_an_installed_song_leaves_one_copy() {
        let d = tmp("move");
        charted(&d, "song", "Song");
        go(&d, "song", "Mix", "song").unwrap();
        put(d.join("Songs/Mix/song/lyrics.lrc"), "added by the player");
        let songs = d.join("Songs");
        let moves = |pack, folder| to_move(&d, "song", &songs, &place(&songs, pack, folder));
        assert!(moves("Mix", "Me - Song") && !moves("Mix", "song"));
        assert!(!to_move(&d, "song", &d.join("Another game"), &d.join("Another game/Mix/Me - Song")));
        go(&d, "song", "Mix", "Me - Song").unwrap();
        assert_eq!(in_game(&d), ["Mix/Me - Song"]);
        go(&d, "song", "Other", "Me - Song").unwrap();
        assert_eq!(in_game(&d), ["Other/Me - Song"]);
        go(&d, "song", "Other", "me - song").unwrap();
        assert_eq!(in_game(&d), ["Other/me - song"], "also when only the case changes");
        assert!(d.join("Songs/Other/me - song/lyrics.lrc").is_file());
        assert!(d.join("Songs/Other/me - song/song.ssc").is_file(), "the files inside keep their names");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_copy_from_beta_13_is_moved_too() {
        let d = tmp("beta13");
        let src = charted(&d, "song", "Song");
        let old = d.join("Songs/Mix/song");
        library::copy_song_folder(&src, &old).unwrap();
        // What saving a new pack does first.
        note_copies(&d, "song", Some(old)).unwrap();
        go(&d, "song", "Other", "Me - Song").unwrap();
        assert_eq!(in_game(&d), ["Other/Me - Song"]);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn copies_the_app_did_not_make_or_record_are_left_alone() {
        let d = tmp("others");
        let src = charted(&d, "song", "Song");
        // The same song in a pack made by hand, and a folder that was ours and is not now.
        library::copy_song_folder(&src, &d.join("Songs/Handmade/song")).unwrap();
        go(&d, "song", "Mix", "song").unwrap();
        put(d.join("Songs/Mix/song/song.ssc"), "#TITLE:Rewritten;\n#CREDIT:Someone;\n");
        go(&d, "song", "Mix", "Me - Song").unwrap();
        assert_eq!(in_game(&d), ["Handmade/song", "Mix/Me - Song", "Mix/song"]);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn two_songs_with_one_name_never_overwrite_each_other() {
        let d = tmp("clash");
        charted(&d, "a", "First\\: One");
        charted(&d, "b", "Second");
        go(&d, "a", "Mix", "Same").unwrap();
        let e = go(&d, "b", "Mix", "Same").unwrap_err();
        assert!(e.contains("“Same”") && e.contains("“Mix”") && e.contains("“First: One”"), "{e}");
        assert!(d.join("Songs/Mix/Same/a.ssc").is_file() && !d.join("Songs/Mix/Same/b.ssc").exists());
        // In another pack it is free, and moving it back is refused without losing it.
        go(&d, "b", "Other", "Same").unwrap();
        assert!(go(&d, "b", "Mix", "Same").is_err());
        assert_eq!(in_game(&d), ["Mix/Same", "Other/Same"]);
        // Exporting is held to the same rule; again over its own copy is fine.
        let (src, dest) = (d.join("build/stepmania/b"), d.join("out/Same"));
        export(&src, &dest, "b").unwrap();
        export(&src, &dest, "b").unwrap();
        assert!(export(&d.join("build/stepmania/a"), &dest, "a").is_err());
        for f in ["Info.dat", "c.ogg", "ExpertStandard.dat"] {
            put(d.join("build/saberforge/c").join(f), f);
        }
        let map = d.join("build/saberforge/c");
        export(&map, &d.join("out/Map"), "c").unwrap();
        export(&map, &d.join("out/Map"), "c").unwrap();
        assert!(export(&map, &dest, "c").is_err() && export(&map, &d.join("out/Map"), "d").is_err());
        put(d.join("out/Notes/todo.txt"), "mine");
        assert!(export(&src, &d.join("out/Notes"), "b").is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn an_interrupted_install_can_be_repeated() {
        let d = tmp("half");
        charted(&d, "song", "Song");
        let dest = d.join("Songs/Mix/song");
        put(dest.join("song.ogg"), "aud");
        assert!(go(&d, "song", "Mix", "song").is_err(), "unknown files are not ours");
        remember(&d, "song", vec![dest]).unwrap();
        go(&d, "song", "Mix", "song").unwrap();
        let _ = std::fs::remove_dir_all(&d);
    }
}
