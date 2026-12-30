//! Deleting a song: every place the app and the engine keep something of it.
//!
//! A song is known everywhere by its base, the stem of its audio file. Beside
//! that audio there are its charts, its analysis, its name and pack, artwork
//! waiting for the first chart, and what the engine cached while charting it.
//! `data_paths` is the one list of those places: anything new that is saved per
//! song has to be added there.

use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::{installs, library, songmeta};

/// Folders that hold one folder per song, named after it.
const SONG_FOLDERS: [&str; 4] = ["build/stepmania", "build/saberforge", "build/cost", "build/artwork"];
/// Folders the songs share, where a song's files are `<base>.<something>`: its
/// analysis and reports (and, there, a folder `<base>`), the audio slices cut
/// for a model call, and the native beatmaps.
const SHARED_FOLDERS: [&str; 3] = ["build/analysis", "build/chunks", "public/maps"];

/// A base that names one entry in a folder and nothing else. Checked before
/// anything is deleted: an empty one would name the folder of every song.
pub fn check_base(base: &str) -> Result<(), String> {
    let mut parts = Path::new(base).components();
    let one_name = matches!(
        (parts.next(), parts.next()),
        (Some(std::path::Component::Normal(n)), None) if n == base
    );
    if base.trim().is_empty() || base.contains(['/', '\\']) || !one_name {
        return Err(format!("'{base}' is not the name of a song"));
    }
    Ok(())
}

/// Does a file or folder called `name` belong to the song `base`? Its name is
/// the base, or starts with the base and a dot, never just with the base:
/// `song_2.ogg` is not part of `song`. `others` are the other songs in the
/// library whose own names start that way (`song.live`).
fn belongs(name: &str, base: &str, others: &[String]) -> bool {
    let is = |b: &str| name == b || name.strip_prefix(b).is_some_and(|rest| rest.starts_with('.'));
    is(base) && !others.iter().any(|o| is(o))
}

fn entries_of(dir: &Path, base: &str, others: &[String]) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(dir) else { return Vec::new() };
    rd.flatten()
        .filter(|e| e.file_name().to_str().is_some_and(|n| belongs(n, base, others)))
        .map(|e| e.path())
        .collect()
}

/// Everything on disk that was made from or for a song, except its audio.
fn data_paths(root: &Path, base: &str, others: &[String]) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = SONG_FOLDERS.iter().map(|d| root.join(d).join(base)).collect();
    for d in SHARED_FOLDERS {
        out.extend(entries_of(&root.join(d), base, others));
    }
    out
}

/// The song's files in the library's own folders.
fn audio_paths(root: &Path, base: &str, others: &[String]) -> Vec<PathBuf> {
    library::TRACK_DIRS.iter().flat_map(|d| entries_of(&root.join(d), base, others)).collect()
}

/// Songs whose names start with this one's and a dot.
fn namesakes(root: &Path, base: &str) -> Vec<String> {
    let prefix = format!("{base}.");
    library::song_bases(root).into_iter().filter(|b| b.starts_with(&prefix)).collect()
}

/// Audio of this song that the app did not make: importing only ever writes an
/// .ogg here, so anything else was put in the library folder by hand and may be
/// the only copy there is. Shown before the song is deleted.
pub fn hand_placed(root: &Path, base: &str) -> Vec<PathBuf> {
    let ogg = |p: &Path| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("ogg"));
    let mut v: Vec<PathBuf> =
        library::audio_files(root).into_iter().filter(|p| p.file_stem().is_some_and(|s| s == base) && !ogg(p)).collect();
    v.sort();
    v
}

/// Remove a file or a whole folder. One that is not there is not an error.
/// Windows refuses while anything still has the file open, which a virus scan
/// or a player that is just closing does for a moment, so it is asked again.
fn remove_path(p: &Path) -> io::Result<()> {
    let once = || match std::fs::symlink_metadata(p) {
        Ok(m) if m.is_dir() => std::fs::remove_dir_all(p),
        Ok(_) => std::fs::remove_file(p),
        Err(e) => Err(e),
    };
    let mut tries = 0;
    loop {
        match once() {
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(_) if cfg!(windows) && tries < 8 => {
                tries += 1;
                std::thread::sleep(Duration::from_millis(150));
            }
            done => return done,
        }
    }
}

/// Delete a song and all it left behind. `ids` are the names it is saved under
/// in `song_meta.json`; `in_game` the copies in a game to remove with it, each
/// only if its charts are ours.
///
/// The audio goes last, and only once everything else is gone: it is what puts
/// a song in the library, so a song that could not be deleted completely is
/// still there to be deleted again. The error lists what could not be removed.
pub fn delete_song(root: &Path, base: &str, ids: &[&str], in_game: &[PathBuf]) -> Result<(), String> {
    check_base(base)?;
    let others = namesakes(root, base);
    let mut failed: Vec<String> = Vec::new();
    let mut remove_all = |paths: Vec<PathBuf>| {
        for p in paths {
            if let Err(e) = remove_path(&p) {
                failed.push(format!("{}: {e}", p.display()));
            }
        }
        failed.is_empty()
    };
    let ours: Vec<PathBuf> = in_game.iter().filter(|d| library::is_stepforge_song(d)).cloned().collect();
    let clean = remove_all(ours.clone()) & remove_all(data_paths(root, base, &others));
    // The last song of a pack leaves an empty folder. `remove_dir` removes only
    // an empty one: a pack with anything else in it stays.
    for pack in ours.iter().filter_map(|d| d.parent()) {
        let _ = std::fs::remove_dir(pack);
    }
    if clean {
        installs::forget_missing(root, base)?;
        library::unfile(root, base)?;
        songmeta::forget(root, ids)?;
        remove_all(audio_paths(root, base, &others));
    }
    if failed.is_empty() {
        return Ok(());
    }
    Err(format!("Could not remove:\n{}", failed.join("\n")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("bf-del-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }
    fn put(root: &Path, file: &str, text: &str) {
        let p = root.join(file);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    }
    fn files(root: &Path) -> BTreeSet<String> {
        fn walk(root: &Path, dir: &Path, out: &mut BTreeSet<String>) {
            for e in std::fs::read_dir(dir).unwrap().flatten() {
                if e.path().is_dir() {
                    walk(root, &e.path(), out);
                } else {
                    out.insert(e.path().strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/"));
                }
            }
        }
        let mut out = BTreeSet::new();
        walk(root, root, &mut out);
        out
    }

    /// Everything the app and the engine write for one song.
    fn add_song(root: &Path, base: &str) {
        for f in [
            "assets/tracks/{}.ogg",
            "public/assets/tracks/{}.ogg",
            "public/maps/{}.casual.beatmap.json",
            "build/analysis/{}.analysis.json",
            "build/analysis/{}.job_meta.json",
            "build/analysis/{}.gen/take1.wav",
            "build/analysis/{}/drums.wav",
            "build/artwork/{}/{}-banner.png",
            "build/stepmania/{}/report.json",
            "build/stepmania/{}/{}.ssc",
            "build/stepmania/{}/polisher/base/{}.ssc",
            "build/saberforge/{}/Info.dat",
            "build/cost/{}/cost_ledger.jsonl",
            "build/chunks/{}.c00.0-1000.wav",
        ] {
            put(root, &f.replace("{}", base), "#CREDIT:StepForge;");
        }
        let mut packs = library::load_packs(root);
        packs.assignments.insert(base.into(), "Mix".into());
        library::save_packs(root, &packs).unwrap();
        songmeta::save(root, base, base, "Artist", Some(base)).unwrap();
    }

    #[test]
    fn nothing_of_a_deleted_song_is_left_and_its_namesakes_are_untouched() {
        let d = tmp("all");
        // A shared file that belongs to no song.
        put(&d, "build/cost/cost-report.json", "{}");
        let neighbours = ["song_2", "song2", "my song", "song.live", "so"];
        for n in neighbours {
            add_song(&d, n);
        }
        let before = files(&d);
        add_song(&d, "song");
        assert!(files(&d).len() > before.len() + 10);

        delete_song(&d, "song", &["song"], &[]).unwrap();
        assert_eq!(files(&d), before);
        for dir in ["stepmania", "analysis", "artwork"] {
            assert!(!d.join("build").join(dir).join("song").exists(), "no empty folders either: {dir}");
        }
        let packs = library::load_packs(&d).assignments;
        let names = songmeta::load(&d).unwrap();
        assert!(!packs.contains_key("song") && !names.contains_key("song"));
        for n in neighbours {
            assert!(packs.contains_key(n) && names.contains_key(n), "{n}");
        }
        // Deleting it again is not an error.
        delete_song(&d, "song", &["song"], &[]).unwrap();
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_name_that_is_not_one_song_deletes_nothing() {
        let d = tmp("bad");
        add_song(&d, "song");
        let before = files(&d);
        for bad in ["", " ", ".", "..", "/", "a/b", "..\\x", "../song", "song/", "/song"] {
            assert!(delete_song(&d, bad, &[bad], &[]).is_err(), "{bad:?}");
        }
        #[cfg(windows)]
        assert!(delete_song(&d, "C:song", &[], &[]).is_err());
        assert_eq!(files(&d), before);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_folder_in_the_game_goes_only_if_it_is_ours() {
        let d = tmp("game");
        add_song(&d, "song");
        put(&d, "Songs/Mix/song/song.ssc", "#CREDIT:StepForge;");
        put(&d, "Songs/Other/song/song.ssc", "#CREDIT:Someone;");
        put(&d, "Songs/Mix/no_chart/readme.txt", "StepForge");
        let game: Vec<PathBuf> =
            ["Songs/Mix/song", "Songs/Other/song", "Songs/Mix/no_chart"].iter().map(|p| d.join(p)).collect();
        delete_song(&d, "song", &["song"], &game).unwrap();
        assert!(!game[0].exists());
        assert!(game[1].join("song.ssc").is_file());
        assert!(game[2].join("readme.txt").is_file());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_pack_goes_from_the_game_with_its_last_song() {
        let d = tmp("pack");
        for s in ["one", "two"] {
            add_song(&d, s);
            put(&d, &format!("Songs/Mix/{s}/{s}.ssc"), "#CREDIT:StepForge;");
        }
        add_song(&d, "three");
        put(&d, "Songs/Art/three/three.ssc", "#CREDIT:StepForge;");
        put(&d, "Songs/Art/banner.png", "png");
        let del = |s: &str, pack: &str| delete_song(&d, s, &[s], &[d.join("Songs").join(pack).join(s)]).unwrap();
        del("one", "Mix");
        assert!(d.join("Songs/Mix/two/two.ssc").is_file());
        del("two", "Mix");
        assert!(!d.join("Songs/Mix").exists() && d.join("Songs").is_dir());
        del("three", "Art");
        assert!(d.join("Songs/Art/banner.png").is_file(), "something else is in it");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A copy that stays in the game is still known, so importing the song again
    /// and installing it replaces that copy instead of adding a second one.
    #[test]
    fn the_install_record_follows_what_is_left_in_the_game() {
        let d = tmp("record");
        let songs = d.join("Songs");
        let dest = songs.join("Mix/Me - Song");
        let install = || installs::install(&d, &songs, &d.join("build/stepmania/song"), &dest, "song").unwrap();
        add_song(&d, "song");
        install();
        delete_song(&d, "song", &["song"], &[]).unwrap();
        assert_eq!(installs::copies(&d, "song", None), vec![dest.clone()]);
        add_song(&d, "song");
        install();
        delete_song(&d, "song", &["song"], &installs::copies(&d, "song", None)).unwrap();
        assert!(!dest.exists() && installs::copies(&d, "song", None).is_empty());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A song that cannot be removed completely stays in the library, says what
    /// is in the way, and can be deleted once it is not.
    #[cfg(unix)]
    #[test]
    fn a_failed_delete_keeps_the_song_and_can_be_repeated() {
        use std::os::unix::fs::PermissionsExt;
        let d = tmp("fail");
        add_song(&d, "song");
        let stuck = d.join("build/stepmania/song");
        let mode = |m| std::fs::set_permissions(&stuck, std::fs::Permissions::from_mode(m)).unwrap();
        mode(0o555);
        let e = delete_song(&d, "song", &["song"], &[]).unwrap_err();
        mode(0o755);
        assert!(e.contains("stepmania"), "{e}");
        assert!(library::song_bases(&d).contains("song"));
        assert!(songmeta::load(&d).unwrap().contains_key("song"), "it keeps its name");
        delete_song(&d, "song", &["song"], &[]).unwrap();
        assert!(!library::song_bases(&d).contains("song"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn audio_put_in_the_library_by_hand_is_pointed_out() {
        let d = tmp("hand");
        add_song(&d, "song");
        assert!(hand_placed(&d, "song").is_empty());
        put(&d, "public/assets/tracks/song.mp3", "mp3");
        put(&d, "public/assets/tracks/song_2.mp3", "mp3");
        assert_eq!(hand_placed(&d, "song"), vec![d.join("public/assets/tracks/song.mp3")]);
        let _ = std::fs::remove_dir_all(&d);
    }
}
