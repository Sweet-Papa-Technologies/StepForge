//! A song's banner and background.
//!
//! They are files beside the chart, named after the song (`<base>-banner.png`,
//! `<base>-bg.mp4`), which the chart's `#BANNER` and `#BACKGROUND` point at. A
//! song that has no chart yet has no such folder, so its artwork waits in
//! `build/artwork/<base>/` under the same names; the engine moves it in when it
//! writes the first chart (`serialize.adopt_artwork`).

use std::path::{Path, PathBuf};

use crate::library;

/// What the app takes. The engine's `serialize.IMAGE_EXTS` and `VIDEO_EXTS` are
/// the same: a format missing there is dropped when a song is charted again.
pub const IMAGE_EXTS: [&str; 4] = ["png", "jpg", "jpeg", "webp"];
pub const VIDEO_EXTS: [&str; 6] = ["mp4", "mov", "webm", "avi", "mpg", "mpeg"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Banner,
    Background,
}

impl Kind {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "banner" => Ok(Kind::Banner),
            "background" => Ok(Kind::Background),
            _ => Err("kind must be 'banner' or 'background'".into()),
        }
    }
    pub fn tag(self) -> &'static str {
        match self {
            Kind::Banner => "BANNER",
            Kind::Background => "BACKGROUND",
        }
    }
    /// What the file is called, without its extension.
    fn stem(self, base: &str) -> String {
        match self {
            Kind::Banner => format!("{base}-banner"),
            Kind::Background => format!("{base}-bg"),
        }
    }
}

fn ext_of(p: &Path) -> String {
    p.extension().and_then(|s| s.to_str()).unwrap_or("").to_lowercase()
}

pub fn is_video(p: &Path) -> bool {
    VIDEO_EXTS.contains(&ext_of(p).as_str())
}

/// The song's chart folder, once there is a chart in it. A run that failed can
/// leave the folder without one.
pub fn chart_dir(root: &Path, base: &str) -> Option<PathBuf> {
    Some(root.join("build/stepmania").join(base)).filter(|d| !library::simfiles_in(d).is_empty())
}

/// Where the song's artwork is kept now.
fn home(root: &Path, base: &str) -> PathBuf {
    chart_dir(root, base).unwrap_or_else(|| root.join("build/artwork").join(base))
}

/// Every file in `dir` that is this song's artwork of this kind.
fn files(dir: &Path, base: &str, kind: Kind) -> Vec<PathBuf> {
    let stem = kind.stem(base);
    let ours = |p: &PathBuf| {
        let ext = ext_of(p);
        p.file_stem().is_some_and(|s| s == stem.as_str())
            && (IMAGE_EXTS.contains(&ext.as_str()) || VIDEO_EXTS.contains(&ext.as_str()))
    };
    let rd = std::fs::read_dir(dir).into_iter().flatten().flatten();
    let mut v: Vec<PathBuf> = rd.map(|e| e.path()).filter(ours).collect();
    v.sort();
    v
}

/// The song's artwork. Up to beta 13 a replaced file stayed beside the new one:
/// of several, it is the one the chart names, else the newest.
pub fn find(root: &Path, base: &str, kind: Kind) -> Option<PathBuf> {
    let dir = home(root, base);
    let mut all = files(&dir, base, kind);
    if all.len() > 1 {
        let named = library::simfiles_in(&dir).iter().find_map(|f| library::simfile_tag(f, kind.tag()));
        if let Some(i) = all.iter().position(|p| p.file_name().and_then(|n| n.to_str()) == named.as_deref()) {
            return Some(all.swap_remove(i));
        }
        all.sort_by_key(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok());
    }
    all.pop()
}

/// Make `source` the song's artwork, in place of what it had, and point the
/// charts it already has at it. The source itself is only read.
pub fn set(root: &Path, base: &str, kind: Kind, source: &Path) -> Result<PathBuf, String> {
    let ext = ext_of(source);
    if !IMAGE_EXTS.contains(&ext.as_str()) && !is_video(source) {
        return Err(format!(
            "{} cannot be used as artwork. Use an image ({}){}.",
            source.file_name().unwrap_or_default().to_string_lossy(),
            IMAGE_EXTS.join(", "),
            if kind == Kind::Background { format!(" or a video ({})", VIDEO_EXTS.join(", ")) } else { String::new() }
        ));
    }
    if kind == Kind::Banner && is_video(source) {
        return Err("Banners must be images.".into());
    }
    let dir = home(root, base);
    let file = format!("{}.{ext}", kind.stem(base));
    let dest = dir.join(&file);
    // Copied under another name first: a copy that fails leaves the old artwork
    // as it was, and the source may be the very file it replaces.
    let tmp = dir.join(format!("{file}.tmp"));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let copied = std::fs::copy(source, &tmp).map_err(|e| format!("copy failed: {e}")).and_then(|_| {
        for old in files(&dir, base, kind) {
            std::fs::remove_file(&old).map_err(|e| format!("could not replace {}: {e}", old.display()))?;
        }
        std::fs::rename(&tmp, &dest).map_err(|e| e.to_string())
    });
    if copied.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    copied?;
    library::set_tags(&dir, &[(kind.tag(), &file)])?;
    Ok(dest)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("bf-art-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }
    fn put(root: &Path, file: &str, text: &str) -> PathBuf {
        let p = root.join(file);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, text).unwrap();
        p
    }
    const CHART: &str = "#TITLE:x;\n#BANNER:;\n#BACKGROUND:;\n#CREDIT:StepForge;\n";
    fn names(dir: &Path) -> Vec<String> {
        let mut v: Vec<String> =
            std::fs::read_dir(dir).unwrap().flatten().map(|e| e.file_name().into_string().unwrap()).collect();
        v.sort();
        v
    }

    #[test]
    fn artwork_set_before_generating_waits_outside_the_chart_folder() {
        let d = tmp("early");
        let png = put(&d, "art/My Banner.PNG", "png");
        let mp4 = put(&d, "art/clip.mp4", "mp4");
        // A run that failed left a folder without a chart in it.
        put(&d, "build/stepmania/song/hard.design.json", "{}");
        assert_eq!(find(&d, "song", Kind::Banner), None);
        let b = set(&d, "song", Kind::Banner, &png).unwrap();
        let g = set(&d, "song", Kind::Background, &mp4).unwrap();
        assert_eq!(b, d.join("build/artwork/song/song-banner.png"));
        assert_eq!(find(&d, "song", Kind::Banner), Some(b));
        assert_eq!(find(&d, "song", Kind::Background), Some(g));
        assert_eq!(chart_dir(&d, "song"), None, "artwork is not a chart: there is nothing to install");
        assert_eq!(std::fs::read_to_string(&png).unwrap(), "png", "the source is only read");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn replacing_artwork_leaves_one_file_and_every_chart_names_it() {
        let d = tmp("replace");
        for f in ["song.ssc", "song.sm", "polisher/song.ssc", "polisher/base/song.ssc"] {
            put(&d, &format!("build/stepmania/song/{f}"), CHART);
        }
        let dir = d.join("build/stepmania/song");
        // Left by beta 13, which kept what it replaced; and files that are not this artwork.
        for f in ["song-bg.jpg", "song-bg.mp4", "song-bg-2.png", "song_2-bg.png", "song-banner.webp"] {
            put(&dir, f, f);
        }
        let new = put(&d, "art/new.webp", "webp");
        assert_eq!(set(&d, "song", Kind::Background, &new).unwrap(), dir.join("song-bg.webp"));
        assert_eq!(
            names(&dir),
            ["polisher", "song-banner.webp", "song-bg-2.png", "song-bg.webp", "song.sm", "song.ssc", "song_2-bg.png"]
        );
        for f in ["song.ssc", "song.sm", "polisher/song.ssc", "polisher/base/song.ssc"] {
            let s = std::fs::read_to_string(dir.join(f)).unwrap();
            assert!(s.contains("#BACKGROUND:song-bg.webp;") && s.contains("#BANNER:;"), "{f}: {s}");
        }
        // Its own file, picked again.
        set(&d, "song", Kind::Background, &dir.join("song-bg.webp")).unwrap();
        assert_eq!(std::fs::read_to_string(dir.join("song-bg.webp")).unwrap(), "webp");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn of_several_files_the_one_the_chart_names_is_shown() {
        let d = tmp("several");
        put(&d, "build/stepmania/song/song.ssc", "#TITLE:x;\n#BACKGROUND:song-bg.jpg;\n");
        for f in ["song-bg.jpg", "song-bg.mp4"] {
            put(&d, &format!("build/stepmania/song/{f}"), f);
        }
        let shown = || find(&d, "song", Kind::Background).unwrap().file_name().unwrap().to_owned();
        assert_eq!(shown(), "song-bg.jpg");
        put(&d, "build/stepmania/song/song.ssc", "#TITLE:x;\n#BACKGROUND:song-bg.mp4;\n");
        assert_eq!(shown(), "song-bg.mp4");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_file_that_is_not_artwork_changes_nothing() {
        let d = tmp("wrong");
        let png = put(&d, "art/a.png", "png");
        set(&d, "song", Kind::Banner, &png).unwrap();
        for bad in ["art/a.txt", "art/a", "art/a.mp4"] {
            let p = put(&d, bad, "x");
            assert!(set(&d, "song", Kind::Banner, &p).is_err(), "{bad}");
        }
        assert!(set(&d, "song", Kind::Banner, &d.join("art/missing.png")).is_err());
        assert_eq!(names(&d.join("build/artwork/song")), ["song-banner.png"]);
        assert_eq!(std::fs::read_to_string(d.join("build/artwork/song/song-banner.png")).unwrap(), "png");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The engine picks the artwork up by its extension.
    #[test]
    fn the_engine_knows_every_format_the_app_takes() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let src = std::fs::read_to_string(root.join("tools/beatforge/adapters/stepmania/serialize.py")).unwrap();
        for (name, exts) in [("IMAGE_EXTS", &IMAGE_EXTS[..]), ("VIDEO_EXTS", &VIDEO_EXTS[..])] {
            let list = exts.iter().map(|e| format!("\"{e}\"")).collect::<Vec<_>>().join(", ");
            assert!(src.contains(&format!("{name} = ({list})")), "{name} differs in serialize.py");
        }
    }
}
