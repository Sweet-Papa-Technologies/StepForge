//! Tauri commands invoked from the Vue frontend.
//!
//! Every path and JSON key here mirrors the real `tools/beatforge` contract:
//!   * a track is addressed by an id whose audio MUST exist as `<base>.ogg`
//!     under `public/assets/tracks/` or `assets/tracks/` (see `analyze._audio_for`);
//!   * DSP truth lands in `build/analysis/<base>.analysis.json`
//!     (keys: bpm, offset, duration_s, onsets[], sustain_available, sections[]);
//!   * the native `chart` path writes `build/analysis/<base>.<diff>.qa.json`
//!     (critic + design_notes + previews live INSIDE it);
//!   * STEPFORGE / SABERFORGE write a song folder
//!     `build/{stepmania,saberforge}/<base>/` containing `report.json`,
//!     `<diff>.design.json`, `<diff>.critic.json` and preview artifacts.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::{json, Value};
use tauri::AppHandle;

use crate::artwork;
use crate::diagnostics;
use crate::engine::{self, Settings};
use crate::installs;

/// Difficulty sets, straight from the engine (config.DIFFICULTIES and each
/// adapter's grammar.DIFFICULTIES). `chart --difficulty` is argparse-restricted
/// to these, so getting them wrong makes the CLI reject the run outright.
pub const NATIVE_DIFFS: [&str; 3] = ["casual", "standard", "overdrive"];
pub const STEPFORGE_DIFFS: [&str; 5] = ["beginner", "easy", "medium", "hard", "challenge"];
/// Selected by default on the Generate screen: the whole ladder. A pack wants
/// all five, and with the local engine a chart costs about a second.
pub const STEPFORGE_DEFAULT: [&str; 5] = STEPFORGE_DIFFS;
pub const SABERFORGE_DIFFS: [&str; 5] = ["easy", "normal", "hard", "expert", "expertplus"];

/// Targets the app currently exposes. SABERFORGE (Beat Saber) exists in the
/// engine but is **not supported by the app yet**, so it is hidden end-to-end:
/// it is never offered for generation, never reported as emitted output, and a
/// direct request for it is rejected. Re-enable by adding it back here.
pub const ENABLED_TARGETS: [&str; 2] = ["stepforge", "native"];

pub fn target_enabled(t: &str) -> bool {
    ENABLED_TARGETS.contains(&t)
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Track {
    /// Id passed to the CLI (`--track`). Equals `base` unless the file is a
    /// registered catalogue track (e.g. base `overdrive_pulse` -> id `overdrive`).
    pub id: String,
    /// Filename stem — what the engine uses to name every build artifact.
    pub base: String,
    pub title: String,
    pub artist: String,
    /// Folder name in a game or an export (`installs::folder_of`).
    pub folder: String,
    pub file: String,
    pub path: String,
    /// False when the source is not .ogg — the engine cannot open it until converted.
    pub is_ogg: bool,
    pub registered: bool,
    pub bpm: Option<f64>,
    pub offset: Option<f64>,
    pub onsets: Option<u64>,
    pub duration_sec: Option<f64>,
    pub size_bytes: u64,
    pub sustain_count: Option<u64>,
    /// "unconverted" | "draft" | "analyzed" | "charted"
    pub status: String,
    /// Targets that already have emitted output: stepforge / saberforge / native.
    pub targets: Vec<String>,
}

fn analysis_dir(root: &Path) -> PathBuf {
    root.join("build/analysis")
}
pub(crate) fn target_dir(root: &Path, target: &str) -> PathBuf {
    match target {
        "stepforge" => root.join("build/stepmania"),
        "saberforge" => root.join("build/saberforge"),
        _ => analysis_dir(root),
    }
}

/// Slug matching `batch_stepforge.safe_base`.
fn safe_base(name: &str) -> String {
    let mut out = String::new();
    let mut prev_us = false;
    for ch in name.to_lowercase().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
            prev_us = false;
        } else if !prev_us {
            out.push('_');
            prev_us = true;
        }
    }
    let s = out.trim_matches('_').to_string();
    if s.is_empty() {
        "song".into()
    } else {
        s
    }
}

/// The library name for an imported file. Letters outside a-z are dropped from a
/// slug, so two songs named in Korean would both become `song` and the second
/// would replace the first; those names get a short code of the full name.
fn import_base(stem: &str) -> String {
    let slug = safe_base(stem);
    if !stem.chars().any(|c| !c.is_ascii() && c.is_alphanumeric()) {
        return slug;
    }
    // FNV-1a: the same file gets the same name in every version of the app.
    let hash = stem.bytes().fold(0x811c_9dc5_u32, |h, b| (h ^ u32::from(b)).wrapping_mul(0x0100_0193));
    format!("{slug}_{hash:08x}")
}

/// Parse `TRACK_CATALOGUE` (id -> base) and `TRACK_META` (id -> title, artist)
/// out of config.py so the UI shows real titles for registered tracks.
fn catalogue(root: &Path) -> (HashMap<String, String>, HashMap<String, (String, String)>) {
    let mut cat = HashMap::new();
    let mut meta = HashMap::new();
    let Ok(src) = std::fs::read_to_string(root.join("tools/beatforge/config.py")) else {
        return (cat, meta);
    };

    // Dict-literal blocks.
    let mut in_cat = false;
    let mut in_meta = false;
    for line in src.lines() {
        let t = line.trim();
        if t.starts_with("TRACK_CATALOGUE") && t.contains('{') {
            in_cat = true;
            continue;
        }
        if t.starts_with("TRACK_META") && t.contains('{') {
            in_meta = true;
            continue;
        }
        if (in_cat || in_meta) && t.starts_with('}') {
            in_cat = false;
            in_meta = false;
            continue;
        }
        if in_cat {
            if let Some((k, v)) = parse_pair(t) {
                cat.insert(k, v);
            }
        } else if in_meta {
            if let Some((k, a, b)) = parse_tuple(t) {
                meta.insert(k, (a, b));
            }
        }
    }
    // Appended `TRACK_META['id'] = ('Title', 'Artist')` lines.
    for line in src.lines() {
        let t = line.trim();
        if !t.starts_with("TRACK_META[") {
            continue;
        }
        if let Some(eq) = t.find('=') {
            let key = between(&t[..eq], '[', ']').map(|s| strip_quotes(s.trim()));
            if let (Some(k), Some((a, b))) = (key, parse_tuple_rhs(&t[eq + 1..])) {
                meta.insert(k, (a, b));
            }
        }
        if t.starts_with("TRACK_CATALOGUE[") {
            continue;
        }
    }
    // Names the user gave, or that came from the file's own tags.
    for (id, m) in crate::songmeta::load(root).unwrap_or_default() {
        meta.insert(id, (m.title, m.artist));
    }
    (cat, meta)
}

fn strip_quotes(s: &str) -> String {
    s.trim().trim_matches(|c| c == '\'' || c == '"').to_string()
}
fn between(s: &str, a: char, b: char) -> Option<&str> {
    let i = s.find(a)?;
    let j = s.rfind(b)?;
    if j > i {
        Some(&s[i + 1..j])
    } else {
        None
    }
}
/// `"key": "value",`
fn parse_pair(t: &str) -> Option<(String, String)> {
    let (k, v) = t.split_once(':')?;
    let k = strip_quotes(k);
    let v = strip_quotes(v.trim().trim_end_matches(','));
    if k.is_empty() || v.is_empty() {
        None
    } else {
        Some((k, v))
    }
}
/// `"key": ("Title", "Artist"),`
fn parse_tuple(t: &str) -> Option<(String, String, String)> {
    let (k, v) = t.split_once(':')?;
    let k = strip_quotes(k);
    let (a, b) = parse_tuple_rhs(v)?;
    Some((k, a, b))
}
fn parse_tuple_rhs(v: &str) -> Option<(String, String)> {
    let mut parts = crate::songmeta::python_strings(between(v, '(', ')')?).into_iter();
    Some((parts.next()?, parts.next()?))
}

/// Is there an audio file of this name in the library?
fn in_library(root: &Path, base: &str) -> bool {
    crate::library::song_bases(root).contains(base)
}

fn emitted_targets(root: &Path, base: &str) -> Vec<String> {
    let mut out = Vec::new();
    for t in ["stepforge", "saberforge"] {
        if target_enabled(t) && target_dir(root, t).join(base).join("report.json").is_file() {
            out.push(t.to_string());
        }
    }
    let adir = analysis_dir(root);
    if target_enabled("native")
        && NATIVE_DIFFS
            .iter()
            .any(|d| adir.join(format!("{base}.{d}.qa.json")).is_file())
    {
        out.push("native".into());
    }
    out
}

fn track_from_path(
    root: &Path,
    path: &Path,
    cat: &HashMap<String, String>,
    meta: &HashMap<String, (String, String)>,
) -> Track {
    let base = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("track")
        .to_string();
    let file = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();
    let is_ogg = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|e| e.eq_ignore_ascii_case("ogg"))
        .unwrap_or(false);
    let size_bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);

    // A catalogue entry maps id -> base; prefer that id so TRACK_META applies.
    let id = cat
        .iter()
        .find(|(_, v)| **v == base)
        .map(|(k, _)| k.clone())
        .unwrap_or_else(|| base.clone());
    let registered = meta.contains_key(&id);
    let (mut title, mut artist) = meta
        .get(&id)
        .cloned()
        .unwrap_or_else(|| (base.replace('_', " "), String::new()));
    if title.trim().is_empty() {
        title = base.replace('_', " ");
    }
    if !registered {
        // Title-case the slug for display.
        title = title
            .split(' ')
            .filter(|w| !w.is_empty())
            .map(|w| {
                let mut c = w.chars();
                match c.next() {
                    Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
                    None => String::new(),
                }
            })
            .collect::<Vec<_>>()
            .join(" ");
        artist = String::new();
    }

    let mut bpm = None;
    let mut offset = None;
    let mut onsets = None;
    let mut duration_sec = None;
    let mut sustain_count = None;
    let mut analyzed = false;

    if let Ok(txt) =
        std::fs::read_to_string(analysis_dir(root).join(format!("{base}.analysis.json")))
    {
        if let Ok(v) = serde_json::from_str::<Value>(&txt) {
            bpm = v.get("bpm").and_then(|x| x.as_f64());
            offset = v.get("offset").and_then(|x| x.as_f64());
            onsets = v
                .get("onsets")
                .and_then(|x| x.as_array())
                .map(|a| a.len() as u64);
            duration_sec = v.get("duration_s").and_then(|x| x.as_f64());
            sustain_count = v.get("sustain_available").and_then(|x| x.as_u64());
            analyzed = true;
        }
    }

    let targets = emitted_targets(root, &base);
    let status = if !is_ogg {
        "unconverted"
    } else if !targets.is_empty() {
        "charted"
    } else if analyzed {
        "analyzed"
    } else {
        "draft"
    }
    .to_string();

    Track {
        folder: installs::folder_of(root, &id, &base),
        id,
        base,
        title,
        artist,
        file,
        path: path.to_string_lossy().into(),
        is_ogg,
        registered,
        bpm,
        offset,
        onsets,
        duration_sec,
        size_bytes,
        sustain_count,
        status,
        targets,
    }
}

#[tauri::command(async)]
pub fn list_tracks(app: AppHandle) -> Result<Vec<Track>, String> {
    let root = engine::repo_root(&app)?;
    let (cat, meta) = catalogue(&root);
    // Dedupe by stem, preferring the .ogg the engine can actually open.
    let mut best: HashMap<String, PathBuf> = HashMap::new();
    for p in crate::library::audio_files(&root) {
        let stem = p
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        let is_ogg = p
            .extension()
            .and_then(|s| s.to_str())
            .map(|e| e.eq_ignore_ascii_case("ogg"))
            .unwrap_or(false);
        match best.get(&stem) {
            Some(existing) => {
                let existing_ogg = existing
                    .extension()
                    .and_then(|s| s.to_str())
                    .map(|e| e.eq_ignore_ascii_case("ogg"))
                    .unwrap_or(false);
                if is_ogg && !existing_ogg {
                    best.insert(stem, p);
                }
            }
            None => {
                best.insert(stem, p);
            }
        }
    }
    let mut tracks: Vec<Track> = best
        .values()
        .map(|p| track_from_path(&root, p, &cat, &meta))
        .collect();
    tracks.sort_by(|a, b| a.title.to_lowercase().cmp(&b.title.to_lowercase()));
    Ok(tracks)
}

/// Why a file is not being converted with ffmpeg.
#[derive(Debug, PartialEq, Eq)]
enum NoFfmpeg {
    /// Not installed, which is fine: it is optional.
    Missing,
    /// There is one, or Settings says so, and it could not be started.
    DoesNotStart { configured: bool, why: String },
}

impl NoFfmpeg {
    fn new(configured: bool, e: &std::io::Error) -> Self {
        if !configured && e.kind() == std::io::ErrorKind::NotFound {
            return Self::Missing;
        }
        Self::DoesNotStart { configured, why: e.to_string() }
    }

    /// For the import log.
    fn note(&self) -> String {
        match self {
            Self::Missing => "ffmpeg not found".into(),
            Self::DoesNotStart { configured: true, why } => {
                format!("the ffmpeg set in Settings did not start: {why}")
            }
            Self::DoesNotStart { why, .. } => format!("the ffmpeg on the PATH did not start: {why}"),
        }
    }

    /// What the user can do about it.
    fn advice(&self) -> String {
        match self {
            Self::Missing => "ffmpeg reads more formats, and files that are damaged. Install it, or set \
                              its path in Settings, and import the file again."
                .into(),
            Self::DoesNotStart { configured: true, why } => format!(
                "The ffmpeg set in Settings did not start ({why}). Correct its path there: it has \
                 to be the ffmpeg program itself, not its folder."
            ),
            Self::DoesNotStart { why, .. } => {
                format!("ffmpeg is installed but did not start ({why}).")
            }
        }
    }
}

/// What `python -m beatforge to-ogg` said, from its last line of JSON.
#[derive(Debug, Default, PartialEq, Eq)]
struct EngineSaid {
    /// For the user, when it failed.
    error: String,
    /// The decoder's own error; empty for a file that converted without one.
    cause: String,
    /// What the file is, with no names in it.
    source: String,
}

impl EngineSaid {
    fn parse(res: &std::process::Output) -> Self {
        let v = String::from_utf8_lossy(&res.stdout)
            .lines()
            .rev()
            .find_map(|l| serde_json::from_str::<Value>(l).ok().filter(Value::is_object))
            .unwrap_or_default();
        let get = |k: &str| v[k].as_str().unwrap_or("").to_string();
        let error = match get("error") {
            e if e.is_empty() && !res.status.success() => {
                format!("the built-in converter stopped: {}", diagnostics::describe_failure(res))
            }
            e => e,
        };
        Self { error, cause: get("cause"), source: get("source") }
    }

    /// The facts a bug report needs, in one line.
    fn details(&self) -> String {
        [&self.cause, &self.source]
            .into_iter()
            .filter(|s| !s.is_empty())
            .cloned()
            .collect::<Vec<_>>()
            .join("; ")
    }

    fn message(&self, src: &Path, no_ffmpeg: &NoFfmpeg) -> String {
        let mut out = format!(
            "Could not convert {}: {}.\n\n{}",
            src.display(),
            self.error.trim_end_matches('.'),
            no_ffmpeg.advice()
        );
        // People paste the message and not the diagnostics (issue #30), so what
        // is needed to find the cause is in the message.
        let details = self.details();
        if !details.is_empty() {
            out.push_str(&format!("\n\nDetails, if you report this: {details}"));
        }
        out
    }
}

/// `.mp3`, for the import log: the one part of the name that says something.
fn file_kind(src: &Path) -> String {
    src.extension()
        .map(|e| format!(".{}", e.to_string_lossy().to_lowercase()))
        .unwrap_or_else(|| "a file without an extension".into())
}

/// `python -m beatforge to-ogg`: the engine's libsndfile transcoder.
fn transcode_without_ffmpeg(
    app: &AppHandle,
    src: &Path,
    out: &Path,
    no_ffmpeg: &NoFfmpeg,
) -> Result<(), String> {
    let args = vec![
        "to-ogg".to_string(),
        "--in".to_string(),
        src.to_string_lossy().into_owned(),
        "--out".to_string(),
        out.to_string_lossy().into_owned(),
    ];
    let kind = file_kind(src);
    let nameless = |s: &str| diagnostics::without_file(&diagnostics::without_file(s, src), out);
    let res = engine::engine_command(app, &args)?.output().map_err(|e| {
        diagnostics::record_import(
            diagnostics::Imported::Failed,
            &format!("{kind} with the built-in converter: Python did not start: {e}; {}", no_ffmpeg.note()),
        );
        format!("could not run the engine to convert {}: {e}", src.display())
    })?;
    let said = EngineSaid::parse(&res);
    let ok = res.status.success();
    if ok && said.cause.is_empty() {
        diagnostics::record_import(
            diagnostics::Imported::Plain,
            &format!("{kind} with the built-in converter, {}", no_ffmpeg.note()),
        );
        return Ok(());
    }
    // The decoder's own remarks: where it lost the audio, and why it gave up.
    let decoder = diagnostics::stderr_tail(&res.stderr, 3);
    let note = [
        format!("{kind} with the built-in converter"),
        said.error.clone(),
        said.details(),
        if decoder.is_empty() { decoder } else { format!("decoder: {decoder}") },
        no_ffmpeg.note(),
    ];
    let note = note.into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join("; ");
    diagnostics::record_import(
        if ok { diagnostics::Imported::Recovered } else { diagnostics::Imported::Failed },
        &nameless(&note),
    );
    if ok {
        return Ok(());
    }
    Err(said.message(src, no_ffmpeg))
}

/// Transcode any audio file to `<base>.ogg` in both track roots — mirroring
/// `batch_stepforge.transcode`. `-vn -map 0:a:0` drops embedded album art, which
/// would otherwise become a theora stream that soundfile cannot decode.
fn transcode_to_ogg(
    app: &AppHandle,
    root: &Path,
    src: &Path,
    base: &str,
) -> Result<PathBuf, String> {
    let pub_dir = root.join("public/assets/tracks");
    let src_dir = root.join("assets/tracks");
    std::fs::create_dir_all(&pub_dir).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&src_dir).map_err(|e| e.to_string())?;
    let out = pub_dir.join(format!("{base}.ogg"));

    let ffmpeg = engine::ffmpeg_bin(app);
    match engine::command(&ffmpeg)
        .args(["-y", "-loglevel", "error", "-i"])
        .arg(src)
        .args(["-vn", "-map", "0:a:0", "-c:a", "libvorbis", "-q:a", "6"])
        .arg(&out)
        .output()
    {
        Ok(res) if res.status.success() => diagnostics::record_import(
            diagnostics::Imported::Plain,
            &format!("{} with ffmpeg", file_kind(src)),
        ),
        Ok(res) => {
            let how = format!("{} with ffmpeg: {}", file_kind(src), diagnostics::describe_failure(&res));
            let how = diagnostics::without_file(&diagnostics::without_file(&how, src), &out);
            diagnostics::record_import(diagnostics::Imported::Failed, &how);
            return Err(format!(
                "ffmpeg failed to convert {}: {}",
                src.display(),
                String::from_utf8_lossy(&res.stderr).trim()
            ));
        }
        // No ffmpeg: the engine converts what libsndfile can read (WAV, FLAC,
        // OGG/Opus, AIFF, MP3) on its own.
        Err(e) => {
            let why = NoFfmpeg::new(engine::ffmpeg_configured(app), &e);
            transcode_without_ffmpeg(app, src, &out, &why)?
        }
    }
    std::fs::copy(&out, src_dir.join(format!("{base}.ogg"))).map_err(|e| e.to_string())?;
    Ok(out)
}

/// A file about to be imported: what it would be called, and what it is saved as.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SongSuggestion {
    pub path: String,
    pub base: String,
    pub title: String,
    pub artist: String,
}

/// Title and artist for each file, from its tags or else its name, for the user
/// to check before importing. A song already in the library under the same name
/// keeps the title and artist it was given.
#[tauri::command(async)]
pub fn suggest_song_names(app: AppHandle, paths: Vec<String>) -> Result<Vec<SongSuggestion>, String> {
    let root = engine::repo_root(&app)?;
    let saved = crate::songmeta::load(&root).unwrap_or_default();
    Ok(paths
        .into_iter()
        .map(|path| {
            let file = PathBuf::from(&path);
            let base = import_base(file.file_stem().and_then(|s| s.to_str()).unwrap_or("song"));
            let m = saved.get(&base).cloned().unwrap_or_else(|| crate::songmeta::suggest(&file));
            SongSuggestion { path, base, title: m.title, artist: m.artist }
        })
        .collect())
}

#[tauri::command(async)]
pub fn import_track(
    app: AppHandle,
    source: String,
    title: Option<String>,
    artist: Option<String>,
) -> Result<Track, String> {
    let root = engine::repo_root(&app)?;
    let src = PathBuf::from(&source);
    if !src.is_file() {
        return Err(format!("no such file: {source}"));
    }
    let base = import_base(src.file_stem().and_then(|s| s.to_str()).unwrap_or("song"));
    let is_new = !in_library(&root, &base);
    let named = crate::songmeta::suggest(&src);
    let title = title.filter(|t| !t.trim().is_empty()).unwrap_or(named.title);
    let artist = artist.unwrap_or(named.artist);
    let out = transcode_to_ogg(&app, &root, &src, &base)?;
    // Importing over a song keeps the folder it has in the game.
    let folder = is_new.then(|| installs::default_folder(&root, &base, &title, &artist));
    name_song(&app, &root, &base, &title, &artist, folder.as_deref())?;
    let (cat, meta) = catalogue(&root);
    Ok(track_from_path(&root, &out, &cat, &meta))
}

/// Convert an already-present non-ogg file in the track folders.
#[tauri::command(async)]
pub fn convert_track(app: AppHandle, path: String) -> Result<Track, String> {
    let root = engine::repo_root(&app)?;
    let src = PathBuf::from(&path);
    let base = src
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("song")
        .to_string();
    let out = transcode_to_ogg(&app, &root, &src, &base)?;
    let (cat, meta) = catalogue(&root);
    if !meta.contains_key(&base) {
        let m = crate::songmeta::suggest(&src);
        let folder = installs::default_folder(&root, &base, &m.title, &m.artist);
        name_song(&app, &root, &base, &m.title, &m.artist, Some(&folder))?;
    }
    let (_, meta) = catalogue(&root);
    Ok(track_from_path(&root, &out, &cat, &meta))
}

#[tauri::command(async)]
pub fn get_analysis(app: AppHandle, base: String) -> Result<Option<Value>, String> {
    let root = engine::repo_root(&app)?;
    let p = analysis_dir(&root).join(format!("{base}.analysis.json"));
    match std::fs::read_to_string(&p) {
        Ok(txt) => serde_json::from_str(&txt)
            .map(Some)
            .map_err(|e| e.to_string()),
        Err(_) => Ok(None),
    }
}

/// Audio file path for a track (for waveform rendering in the webview).
#[tauri::command(async)]
pub fn track_audio_path(app: AppHandle, base: String) -> Result<Option<String>, String> {
    let root = engine::repo_root(&app)?;
    for dir in ["public/assets/tracks", "assets/tracks"] {
        let p = root.join(dir).join(format!("{base}.ogg"));
        if p.is_file() {
            return Ok(Some(p.to_string_lossy().into()));
        }
    }
    Ok(None)
}

#[tauri::command(async)]
pub fn difficulties_for(target: String) -> Vec<String> {
    match target.as_str() {
        "stepforge" => STEPFORGE_DIFFS.iter().map(|s| s.to_string()).collect(),
        "saberforge" => SABERFORGE_DIFFS.iter().map(|s| s.to_string()).collect(),
        _ => NATIVE_DIFFS.iter().map(|s| s.to_string()).collect(),
    }
}

#[tauri::command(async)]
pub fn default_difficulties_for(target: String) -> Vec<String> {
    match target.as_str() {
        "stepforge" => STEPFORGE_DEFAULT.iter().map(|s| s.to_string()).collect(),
        "saberforge" => vec!["hard".into(), "expert".into()],
        _ => vec!["standard".into()],
    }
}

#[tauri::command(async)]
pub fn analyze_track(
    app: AppHandle,
    job_id: String,
    track_id: String,
    backend: Option<String>,
    force: bool,
) -> Result<(), String> {
    let mut args = vec!["analyze".into(), "--track".into(), track_id];
    args.push("--backend".into());
    args.push(backend.unwrap_or_else(|| "local".into()));
    if force {
        args.push("--force".into());
    }
    engine::spawn_streaming(&app, job_id, args)
}

/* ------------------------------ chart engines ----------------------------- */

/// Engines `stepforge --engine` accepts. `auto` means neural when the weights
/// are installed, else the LLM designer; the app never sends it itself, but a
/// headless script may.
pub const CHART_ENGINES: [&str; 4] = ["neural", "llm", "deterministic", "auto"];

/// Style-descriptor keys `--style-json` accepts: the `style_fields` keys of
/// `neural-status` (conditioning indices 1..8). An omitted key means "let the
/// model infer it from the audio".
pub const NEURAL_STYLE_KEYS: [&str; 8] = [
    "nps",
    "stream_share",
    "jump_share",
    "hold_share",
    "crossover_share",
    "jack_share",
    "footswitch_share",
    "mine_share",
];

/// The engine a run uses. An explicit `engine` wins; without one the legacy
/// `deterministic` switch picks the DSP path, and anything else charts with the
/// onboard StepForge Flow model — the only engine StepForge offers. The LLM
/// designer is reached only by asking for `llm` by name.
pub fn resolve_chart_engine(engine: Option<&str>, deterministic: bool) -> Result<String, String> {
    match engine.map(str::trim).filter(|e| !e.is_empty()) {
        Some(e) if CHART_ENGINES.contains(&e) => Ok(e.to_string()),
        Some(e) => Err(format!(
            "'{e}' is not a chart engine (expected one of {})",
            CHART_ENGINES.join(", ")
        )),
        None => Ok(if deterministic { "deterministic" } else { "neural" }.to_string()),
    }
}

/// A preset name fit to hand to the CLI, or None for "no preset". The NAMES are
/// the engine's to define (`neural-status` lists them), so this only checks the
/// shape: a bare identifier that argparse cannot mistake for another flag.
fn clean_style_preset(preset: Option<&str>) -> Result<Option<String>, String> {
    let Some(p) = preset.map(str::trim).filter(|p| !p.is_empty()) else {
        return Ok(None);
    };
    let ok = !p.starts_with('-')
        && p.chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
    if ok {
        Ok(Some(p.to_string()))
    } else {
        Err(format!("'{p}' is not a valid style preset name"))
    }
}

/// Check a `--style-json` payload before a process is spawned for it: a JSON
/// object, only known style keys, only numbers. Returns it re-serialized (None
/// when there is nothing to send), so what reaches the CLI is canonical JSON
/// rather than whatever the caller typed.
pub fn normalize_style_json(raw: Option<&str>) -> Result<Option<String>, String> {
    let Some(raw) = raw.map(str::trim).filter(|r| !r.is_empty()) else {
        return Ok(None);
    };
    let v: Value =
        serde_json::from_str(raw).map_err(|e| format!("style overrides are not valid JSON: {e}"))?;
    let Some(obj) = v.as_object() else {
        return Err("style overrides must be a JSON object of style key -> number".into());
    };
    for (k, val) in obj {
        if !NEURAL_STYLE_KEYS.contains(&k.as_str()) {
            return Err(format!(
                "'{k}' is not a style key (expected one of {})",
                NEURAL_STYLE_KEYS.join(", ")
            ));
        }
        if !val.is_number() {
            return Err(format!("style key '{k}' must be a number, got {val}"));
        }
    }
    if obj.is_empty() {
        return Ok(None);
    }
    Ok(Some(v.to_string()))
}

/// Decoder options `--options-json` accepts (the engine's `DecodeOptions`):
/// what the user asks of the chart beyond the style sliders.
pub const NEURAL_OPTION_KEYS: [&str; 6] = [
    "max_subdivision",
    "stream",
    "stream_coverage",
    "min_break_bars",
    "crossovers",
    "density",
];

/// Check an `--options-json` payload before a process is spawned for it: a
/// JSON object, only known keys, each of the type and range the engine takes.
/// Returns it re-serialized (None when there is nothing to send). The engine
/// checks again; this is so a bad request fails here, with a message, instead
/// of as a traceback at the end of a job's log.
pub fn normalize_options_json(raw: Option<&str>) -> Result<Option<String>, String> {
    let Some(raw) = raw.map(str::trim).filter(|r| !r.is_empty()) else {
        return Ok(None);
    };
    let v: Value = serde_json::from_str(raw)
        .map_err(|e| format!("decoder options are not valid JSON: {e}"))?;
    let Some(obj) = v.as_object() else {
        return Err("decoder options must be a JSON object of option -> value".into());
    };
    for (k, val) in obj {
        let ok = match k.as_str() {
            "max_subdivision" => matches!(val.as_u64(), Some(4 | 8 | 16)),
            "stream" | "crossovers" => val.is_boolean(),
            "stream_coverage" => val.as_f64().is_some_and(|x| x > 0.0 && x <= 1.0),
            "min_break_bars" => val.as_u64().is_some_and(|n| (1..=64).contains(&n)),
            "density" => val.as_f64().is_some_and(|x| (0.25..=2.0).contains(&x)),
            _ => {
                return Err(format!(
                    "'{k}' is not a decoder option (expected one of {})",
                    NEURAL_OPTION_KEYS.join(", ")
                ))
            }
        };
        if !ok {
            return Err(format!("decoder option '{k}' cannot be {val}"));
        }
    }
    if obj.is_empty() {
        return Ok(None);
    }
    Ok(Some(v.to_string()))
}

/// `stepforge --chart-model`: the StepForge Flow release that charts a song
/// (the engine's `chart_model.CHART_MODELS`), the app's default first.
/// `flow-v1.9` is the Flow v1.6 model followed by the StepForge Polisher;
/// `flow-v1.6` ("Classic") is the model's chart exactly as it wrote it. The
/// engine stamps the charts with the release that made them.
pub const CHART_MODELS: [&str; 2] = ["flow-v1.9", "flow-v1.6"];
/// The one of `CHART_MODELS` whose charts are polished.
pub const POLISHED_MODEL: &str = CHART_MODELS[0];

/// The chart model named by a request. None or blank is "none named": the
/// engine then stamps nothing and `polish` alone decides. Anything else has
/// to be one of `CHART_MODELS`.
fn chart_model_choice(value: Option<&str>) -> Result<Option<&'static str>, String> {
    match value.map(str::trim).filter(|v| !v.is_empty()) {
        None => Ok(None),
        Some(v) => CHART_MODELS
            .iter()
            .find(|m| **m == v)
            .copied()
            .map(Some)
            .ok_or_else(|| {
                format!(
                    "'{v}' is not a chart model (expected one of {})",
                    CHART_MODELS.join(", ")
                )
            }),
    }
}

/// Profiles `stepforge --polish-profile` accepts: the ones the StepForge
/// Polisher ships (the engine's `polish_stage.PROFILES`), the default first.
pub const POLISH_PROFILES: [&str; 5] = ["sm_casual", "ddr", "itg_tech", "itg_stamina", "keyboard"];
/// `--polish-stems` and `--polish-notes`. `off`, the default, is the DSP
/// analysis; the model backends are an optional install in the engine's Python.
pub const POLISH_STEMS: [&str; 2] = ["off", "demucs"];
pub const POLISH_NOTES: [&str; 2] = ["off", "basic_pitch"];

/// One polish choice fit to hand to the CLI. None or blank (an unset setting
/// reaches us as "") is the default, the first of `allowed`; anything else has
/// to be one of them, so a bad request fails here, with a message, instead of
/// as an argparse error at the top of a job's log.
fn polish_choice(what: &str, value: Option<&str>, allowed: &[&str]) -> Result<String, String> {
    match value.map(str::trim).filter(|v| !v.is_empty()) {
        Some(v) if allowed.contains(&v) => Ok(v.to_string()),
        Some(v) => Err(format!(
            "'{v}' is not a polish {what} (expected one of {})",
            allowed.join(", ")
        )),
        None => Ok(allowed[0].to_string()),
    }
}

/// Whether the installed engine CLI knows the neural-era interface.
///
/// An app update does not refresh the `tools/` of a workspace that already
/// exists, so a current app can be driving an engine from before `--engine`,
/// `neural-status` and `stepforge-inpaint` existed. That engine's argparse
/// rejects `--engine` outright, which would take the LLM and deterministic
/// engines down with the neural one. So it is detected and spoken to in the
/// argv it understands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CliSupport {
    /// `neural-status` answered: `--engine` and the style flags are understood.
    #[default]
    Current,
    /// `neural-status` is not a command there: pre-neural argv only.
    Legacy,
}

/// Read the `neural-status` probe as a statement about the CLI itself.
///
/// LEGACY means one thing: the engine ran, and its argparse said `neural-status`
/// is not a command it has. Nothing else is evidence of an old engine. A probe
/// that failed any other way — the interpreter did not start, Python crashed
/// loading a library, the engine's files were mid-update — used to be read as
/// "too old" as well, which sent users with a broken install looking for an
/// update. Those are failures of the current engine and are reported as what
/// they are (`probe_failure`).
pub fn cli_support(probe: &Result<Value, String>) -> CliSupport {
    match probe {
        Err(e) if is_unknown_command(e, "neural-status") => CliSupport::Legacy,
        _ => CliSupport::Current,
    }
}

/// Did argparse reject `sub` as a subcommand? (`run_check_args` puts the tail
/// of stderr in its error: "… error: argument cmd: invalid choice: 'x' …".)
fn is_unknown_command(err: &str, sub: &str) -> bool {
    err.contains("invalid choice") && err.contains(&format!("'{sub}'"))
}

/// The status object the frontend gets when the probe gave no status: which of
/// the two it was (`legacy`), and the real reason in `error`.
pub fn probe_failure(err: &str) -> Value {
    json!({
        "installed": false,
        "legacy": is_unknown_command(err, "neural-status"),
        "probe_failed": true,
        "error": err,
    })
}

/// One `stepforge` run, as both the GUI and `--headless generate` describe it.
#[derive(Debug, Clone, Copy, Default)]
pub struct StepforgeRun<'a> {
    pub track_id: &'a str,
    pub difficulties: &'a [String],
    /// neural | llm | deterministic | auto. None = derive from `deterministic`.
    pub engine: Option<&'a str>,
    /// The pre-`--engine` switch, still honoured when `engine` is None.
    pub deterministic: bool,
    pub style_preset: Option<&'a str>,
    pub style_json: Option<&'a str>,
    /// Decoder options (`--options-json`): subdivision cap, Stream mode, ….
    pub options_json: Option<&'a str>,
    /// Re-run the DSP analysis (`--force`). Headless `--reanalyze` only.
    pub reanalyze: bool,
    pub backend: Option<&'a str>,
    /// One of `CHART_MODELS` (`--chart-model`), or None for no model named.
    /// `flow-v1.9` polishes its charts whatever `polish` says; `flow-v1.6`
    /// never does, and is refused together with `polish`.
    pub chart_model: Option<&'a str>,
    /// With no chart model named: polish the exported charts in place
    /// (`--polish`), whichever engine wrote them. The three choices below are
    /// read only when the charts are polished.
    pub polish: bool,
    /// One of `POLISH_PROFILES`. None or blank = the default (sm_casual).
    pub polish_profile: Option<&'a str>,
    /// One of `POLISH_STEMS` / `POLISH_NOTES`. None or blank = off.
    pub polish_stems: Option<&'a str>,
    pub polish_notes: Option<&'a str>,
    /// What the installed CLI understands (see `CliSupport`).
    pub cli: CliSupport,
}

/// The argv for `python -m beatforge stepforge …` — the ONE place it is built,
/// so the GUI and the headless path cannot drift apart.
///
/// To a current CLI the engine is always sent explicitly (an absent `--engine`
/// means `auto` there, which would move a run onto the neural model the day the
/// weights are installed). The style options are validated for every engine but
/// only sent where they mean something (`neural`, and `auto`, which may resolve
/// to it). With `auto`, `--deterministic` is still forwarded: there it picks the
/// fallback when the weights are missing.
///
/// To a LEGACY CLI the argv is the one it has always taken: no `--engine`, no
/// style flags, `--deterministic` for the DSP path and nothing for the designer.
/// The neural engine cannot run there and is refused before anything is spawned.
///
/// The chart model and the polish stage are for any engine. Their choices are
/// checked whenever they are asked for, and sent to a current CLI only: a
/// legacy one has neither `--chart-model` nor `--polish`. A named model is
/// sent as `--chart-model`, which is also what asks for the polish
/// (`flow-v1.9`) or rules it out (`flow-v1.6`); `--polish` itself is sent only
/// when no model is named.
pub fn stepforge_args(run: &StepforgeRun) -> Result<Vec<String>, String> {
    if run.difficulties.is_empty() {
        return Err("pick at least one difficulty".into());
    }
    let engine = resolve_chart_engine(run.engine, run.deterministic)?;
    let preset = clean_style_preset(run.style_preset)?;
    let style = normalize_style_json(run.style_json)?;
    let options = normalize_options_json(run.options_json)?;
    let model = chart_model_choice(run.chart_model)?;
    let polished = match model {
        Some(m) if m != POLISHED_MODEL && run.polish => {
            return Err(format!(
                "{m} is the model's chart as it wrote it and is never polished: \
                 pick {POLISHED_MODEL} to polish the charts"
            ));
        }
        Some(m) => m == POLISHED_MODEL,
        None => run.polish,
    };
    let polish = if polished {
        Some((
            polish_choice("profile", run.polish_profile, &POLISH_PROFILES)?,
            polish_choice("stems backend", run.polish_stems, &POLISH_STEMS)?,
            polish_choice("notes backend", run.polish_notes, &POLISH_NOTES)?,
        ))
    } else {
        None
    };
    let legacy = run.cli == CliSupport::Legacy;
    if legacy && engine == "neural" {
        return Err(
            "the installed engine is too old for the neural model: it does not know \
             `--engine neural`. Update or reinstall the engine, or pick another chart engine."
                .into(),
        );
    }

    let mut args: Vec<String> = vec![
        "stepforge".into(),
        "--track".into(),
        run.track_id.to_string(),
        "--difficulties".into(),
        run.difficulties.join(","),
    ];
    if legacy {
        // `auto` on an engine with no neural model is its own fallback rule:
        // the DSP path when `--deterministic` was asked for, else the designer.
        if engine == "deterministic" || (engine == "auto" && run.deterministic) {
            args.push("--deterministic".into());
        }
    } else {
        args.push("--engine".into());
        args.push(engine.clone());
        if engine == "auto" && run.deterministic {
            args.push("--deterministic".into());
        }
    }
    if !legacy && (engine == "neural" || engine == "auto") {
        if let Some(p) = preset {
            args.push("--style-preset".into());
            args.push(p);
        }
        if let Some(j) = style {
            args.push("--style-json".into());
            args.push(j);
        }
        if let Some(j) = options {
            args.push("--options-json".into());
            args.push(j);
        }
    }
    if !legacy {
        if let Some(m) = model {
            args.push("--chart-model".into());
            args.push(m.to_string());
        }
        if let Some((profile, stems, notes)) = polish {
            if model.is_none() {
                args.push("--polish".into());
            }
            args.push("--polish-profile".into());
            args.push(profile);
            args.push("--polish-stems".into());
            args.push(stems);
            args.push("--polish-notes".into());
            args.push(notes);
        }
    }
    if run.reanalyze {
        args.push("--force".into());
    }
    args.push("--backend".into());
    args.push(run.backend.unwrap_or("local").to_string());
    Ok(args)
}

/// What to do to a bar range beyond re-rolling its arrows.
#[derive(Debug, Clone, Copy, Default)]
pub struct RangeEdit<'a> {
    /// Write the range again from the audio (`--regenerate`): its notes, not
    /// only which panels they are on.
    pub regenerate: bool,
    /// Sliders for the range alone, on top of the chart's own.
    pub style_json: Option<&'a str>,
    /// Decoder options for the range alone.
    pub options_json: Option<&'a str>,
}

/// The argv for `stepforge-inpaint`: re-roll bars `start_bar..end_bar` (0-based,
/// end exclusive) of an existing neural chart in place.
///
/// No preset flag, on purpose. The CLI records the preset and sliders a chart
/// was generated with in `report.json` and starts from exactly those — so the
/// new section matches the chart it is spliced into, rather than whatever the
/// Generate screen happens to be set to now. `edit` carries what the user set
/// for this range: sliders and decoder options that go on top of the chart's
/// own, and whether the notes themselves are written again.
pub fn inpaint_args(
    track_id: &str,
    difficulty: &str,
    start_bar: u32,
    end_bar: u32,
    seed: Option<u64>,
    edit: &RangeEdit,
) -> Result<Vec<String>, String> {
    if track_id.trim().is_empty() {
        return Err("no track to re-roll".into());
    }
    if !STEPFORGE_DIFFS.contains(&difficulty) {
        return Err(format!("'{difficulty}' is not a stepforge difficulty"));
    }
    if start_bar >= end_bar {
        return Err(format!(
            "bars {start_bar}:{end_bar} is empty: the end bar is exclusive and must be greater than the start bar"
        ));
    }
    let mut args: Vec<String> = vec![
        "stepforge-inpaint".into(),
        "--track".into(),
        track_id.to_string(),
        "--difficulty".into(),
        difficulty.to_string(),
        "--bars".into(),
        format!("{start_bar}:{end_bar}"),
    ];
    if let Some(n) = seed {
        args.push("--seed".into());
        args.push(n.to_string());
    }
    let style = normalize_style_json(edit.style_json)?;
    let options = normalize_options_json(edit.options_json)?;
    if !edit.regenerate {
        // Without new notes there is nothing for the sliders to act on, and
        // only "no crossovers" among the options is about arrows alone.
        if style.is_some() {
            return Err("sliders for a bar range need the range to be re-generated".into());
        }
        if let Some(o) = &options {
            let v: Value = serde_json::from_str(o).map_err(|e| e.to_string())?;
            if v.as_object().is_some_and(|m| m.keys().any(|k| k != "crossovers")) {
                return Err("these options need the range to be re-generated".into());
            }
        }
    } else {
        args.push("--regenerate".into());
    }
    if let Some(j) = style {
        args.push("--style-json".into());
        args.push(j);
    }
    if let Some(j) = options {
        args.push("--options-json".into());
        args.push(j);
    }
    Ok(args)
}

/// Everything `generate_charts` is asked for, minus the app handle — so the
/// argv it turns into can be tested without one.
#[derive(Debug, Clone, Copy, Default)]
pub struct GenerateRequest<'a> {
    pub target: &'a str,
    pub track_id: &'a str,
    pub difficulties: &'a [String],
    pub deterministic: bool,
    pub i_have_rights: bool,
    pub backend: Option<&'a str>,
    pub engine: Option<&'a str>,
    pub style_preset: Option<&'a str>,
    pub style_json: Option<&'a str>,
    pub options_json: Option<&'a str>,
    /// The chart model and the polish stage (see `StepforgeRun`). StepMania
    /// target only.
    pub chart_model: Option<&'a str>,
    pub polish: bool,
    pub polish_profile: Option<&'a str>,
    pub polish_stems: Option<&'a str>,
    pub polish_notes: Option<&'a str>,
    /// What the installed CLI understands. Only the stepforge argv depends on it.
    pub cli: CliSupport,
}

/// The engine argv for a Generate request, whichever target it is for. Only the
/// StepMania target has a choice of engine; the native `chart` path always uses
/// the designer and ignores `engine` and the style options entirely.
pub fn generate_args(req: &GenerateRequest) -> Result<Vec<String>, String> {
    let target = req.target;
    let difficulties = req.difficulties;
    if !target_enabled(target) {
        return Err(format!(
            "the '{target}' target is not supported by this app yet"
        ));
    }
    if difficulties.is_empty() {
        return Err("pick at least one difficulty".into());
    }
    let mut args: Vec<String> = Vec::new();
    match target {
        "stepforge" => {
            if let Some(bad) = difficulties
                .iter()
                .find(|d| !STEPFORGE_DIFFS.contains(&d.as_str()))
            {
                return Err(format!("'{bad}' is not a {target} difficulty"));
            }
            return stepforge_args(&StepforgeRun {
                track_id: req.track_id,
                difficulties,
                engine: req.engine,
                deterministic: req.deterministic,
                style_preset: req.style_preset,
                style_json: req.style_json,
                options_json: req.options_json,
                reanalyze: false,
                backend: req.backend,
                chart_model: req.chart_model,
                polish: req.polish,
                polish_profile: req.polish_profile,
                polish_stems: req.polish_stems,
                polish_notes: req.polish_notes,
                cli: req.cli,
            });
        }
        "saberforge" => {
            if let Some(bad) = difficulties
                .iter()
                .find(|d| !SABERFORGE_DIFFS.contains(&d.as_str()))
            {
                return Err(format!("'{bad}' is not a {target} difficulty"));
            }
            args.push(target.to_string());
            args.push("--track".into());
            args.push(req.track_id.to_string());
            args.push("--difficulties".into());
            args.push(difficulties.join(","));
            if req.deterministic {
                args.push("--deterministic".into());
            }
            if req.i_have_rights {
                args.push("--i-have-rights".into());
            }
        }
        _ => {
            // Native beatmap via `chart`; --difficulty is a single argparse choice.
            let d = &difficulties[0];
            if !NATIVE_DIFFS.contains(&d.as_str()) {
                return Err(format!(
                    "'{d}' is not a native difficulty (expected one of {})",
                    NATIVE_DIFFS.join(", ")
                ));
            }
            args.push("chart".into());
            args.push("--track".into());
            args.push(req.track_id.to_string());
            args.push("--difficulty".into());
            args.push(d.clone());
        }
    }
    args.push("--backend".into());
    args.push(req.backend.unwrap_or("local").to_string());
    Ok(args)
}

/// `engine`, `style_preset` and `style_json` are the neural-era additions and
/// are all optional, so a caller that still sends only `deterministic` keeps
/// working: the engine is then derived from it (see `resolve_chart_engine`).
/// `chart_model` and the `polish*` arguments are optional in the same way:
/// absent, no model is named and nothing is polished.
#[tauri::command(async)]
#[allow(clippy::too_many_arguments)]
pub fn generate_charts(
    app: AppHandle,
    job_id: String,
    track_id: String,
    target: String,
    difficulties: Vec<String>,
    deterministic: bool,
    i_have_rights: bool,
    backend: Option<String>,
    engine: Option<String>,
    style_preset: Option<String>,
    style_json: Option<String>,
    options_json: Option<String>,
    chart_model: Option<String>,
    polish: Option<bool>,
    polish_profile: Option<String>,
    polish_stems: Option<String>,
    polish_notes: Option<String>,
) -> Result<(), String> {
    // Only the stepforge argv differs between CLI generations, so only that
    // target pays for the probe (once; it is cached).
    let cli = if target == "stepforge" {
        cli_support_cached(&app)
    } else {
        CliSupport::Current
    };
    let args = generate_args(&GenerateRequest {
        target: &target,
        track_id: &track_id,
        difficulties: &difficulties,
        deterministic,
        i_have_rights,
        backend: backend.as_deref(),
        engine: engine.as_deref(),
        style_preset: style_preset.as_deref(),
        style_json: style_json.as_deref(),
        options_json: options_json.as_deref(),
        chart_model: chart_model.as_deref(),
        polish: polish.unwrap_or(false),
        polish_profile: polish_profile.as_deref(),
        polish_stems: polish_stems.as_deref(),
        polish_notes: polish_notes.as_deref(),
        cli,
    })?;
    // `engine` the parameter shadows `engine` the module here.
    crate::engine::spawn_streaming(&app, job_id, args)
}

/// Re-roll bars `start_bar..end_bar` (0-based, end exclusive) of an existing
/// neural chart, keeping the rest of it. Streams like any other job. The style
/// is the one the chart was generated with; `regenerate`, `style_json` and
/// `options_json` are what the user set for this range (see `inpaint_args`).
#[tauri::command(async)]
#[allow(clippy::too_many_arguments)]
pub fn inpaint_chart(
    app: AppHandle,
    job_id: String,
    track_id: String,
    difficulty: String,
    start_bar: u32,
    end_bar: u32,
    seed: Option<u64>,
    regenerate: Option<bool>,
    style_json: Option<String>,
    options_json: Option<String>,
) -> Result<(), String> {
    let edit = RangeEdit {
        regenerate: regenerate.unwrap_or(false),
        style_json: style_json.as_deref(),
        options_json: options_json.as_deref(),
    };
    let args = inpaint_args(&track_id, &difficulty, start_bar, end_bar, seed, &edit)?;
    engine::spawn_streaming(&app, job_id, args)
}

#[tauri::command(async)]
pub fn cancel_job(app: AppHandle, job_id: String) -> bool {
    engine::cancel(&app, &job_id)
}

/// Which targets/difficulties have emitted results for this track.
#[tauri::command(async)]
pub fn list_results(app: AppHandle, base: String) -> Result<Vec<Value>, String> {
    let root = engine::repo_root(&app)?;
    let mut out = Vec::new();
    for target in ["stepforge", "saberforge"] {
        if !target_enabled(target) {
            continue;
        }
        let report = target_dir(&root, target).join(&base).join("report.json");
        if let Some(v) = read_json(&report) {
            let diffs: Vec<String> = v
                .get("charts")
                .and_then(|c| c.as_object())
                .map(|m| m.keys().cloned().collect())
                .unwrap_or_default();
            if !diffs.is_empty() {
                out.push(json!({"target": target, "difficulties": diffs,
                                "outDir": target_dir(&root, target).join(&base).to_string_lossy(),
                                "mode": v.get("mode")}));
            }
        }
    }
    let adir = analysis_dir(&root);
    let native: Vec<String> = NATIVE_DIFFS
        .iter()
        .filter(|d| adir.join(format!("{base}.{d}.qa.json")).is_file())
        .map(|d| d.to_string())
        .collect();
    if target_enabled("native") && !native.is_empty() {
        out.push(json!({"target": "native", "difficulties": native,
                        "outDir": adir.to_string_lossy(), "mode": Value::Null}));
    }
    Ok(out)
}

pub(crate) fn read_json(p: &Path) -> Option<Value> {
    std::fs::read_to_string(p)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
}

/// Pick a preview artifact out of a `previews` dict, whatever the adapter named it.
fn pick_preview(previews: Option<&Value>, exts: &[&str]) -> Option<String> {
    let obj = previews?.as_object()?;
    for v in obj.values() {
        if let Some(s) = v.as_str() {
            let lower = s.to_lowercase();
            if exts.iter().any(|e| lower.ends_with(e)) && Path::new(s).is_file() {
                return Some(s.to_string());
            }
        }
    }
    None
}

/// The gates of one chart for the Results screen. A gate the engine judged by
/// the profile the chart was polished to (`metrics.gate_rules`, written by the
/// engine's `bible_gates.py` for a Flow v1.9 chart) also carries `rule`, the
/// limit in words, and `why`, one line per reason it failed. The other gates,
/// and every gate of an unpolished chart, are a name and a verdict as before.
fn gates_from(metrics: &Value) -> Vec<Value> {
    let rules = metrics.get("gate_rules").and_then(|r| r.as_object());
    metrics
        .get("gates")
        .and_then(|g| g.as_object())
        .map(|m| {
            m.iter()
                .map(|(k, v)| {
                    let mut gate = json!({"name": k, "pass": v.as_bool().unwrap_or(false)});
                    if let Some(by) = rules.and_then(|r| r.get(k)).and_then(|x| x.as_object()) {
                        if let Some(rule) = by.get("rule").and_then(|x| x.as_str()) {
                            gate["rule"] = json!(rule);
                        }
                        let why: Vec<&str> = by
                            .get("why")
                            .and_then(|x| x.as_array())
                            .map(|a| a.iter().filter_map(|x| x.as_str()).collect())
                            .unwrap_or_default();
                        gate["why"] = json!(why);
                    }
                    gate
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Which rulebook judged the held-note and pad-flow gates of a chart: the
/// polisher profile (and the Step Bible version) for a polished chart the
/// engine judged that way, None when the gates are the generator's own.
fn gate_rules_from(metrics: &Value) -> Option<Value> {
    let rules = metrics.get("gate_rules")?.as_object()?;
    let profile = rules.get("profile")?.as_str()?;
    Some(json!({
        "profile": profile,
        "bible": rules.get("bible").and_then(|x| x.as_str()),
    }))
}

fn file_modified(p: &Path) -> Option<std::time::SystemTime> {
    std::fs::metadata(p).and_then(|m| m.modified()).ok()
}

/// The StepForge Polisher's report for an exported song folder, for the Results
/// screen showing `difficulty`: where `polisher/report.html` is, how many edits
/// each difficulty took, and whether what the screen shows of this difficulty
/// is the polished chart.
///
/// A current engine writes `report.json` again once the charts are polished:
/// the polished charts' counters, gates and previews, a `polish` entry in each
/// chart's row and one for the folder (`polish_stage.refresh_report`). That
/// is what is read. A section re-roll replaces the chart's row, and its entry
/// goes with it (`thisChart` is then false); a later export writes a new
/// `report.json` with no `polish` in it at all, and the answer is None.
///
/// An engine from before that polished after it had written `report.json`
/// and never wrote the file again. Its folder is recognised by the report
/// being the newer of the two (an older one belongs to an earlier export),
/// and what the screen shows is then the chart before the polish
/// (`refreshed` false).
///
/// So is a run that was stopped between the polish and that second write
/// (Cancel is a kill, and rendering the previews takes seconds): the charts
/// are polished and stamped, and `chart_model.polished` in `report.json`
/// says so, with no `polish` beside it.
///
/// None when the folder was never polished, or was exported again since.
fn polish_summary(dir: &Path, report: &Value, difficulty: &str) -> Option<Value> {
    let folder = dir.join("polisher");
    let html = folder.join("report.html");
    let polished = file_modified(&html)?;
    if let Some(block) = report.get("polish").filter(|p| p.is_object()) {
        let rows = report.get("charts").and_then(|c| c.as_object());
        let entry = |slot: &str| rows.and_then(|r| r.get(slot)).and_then(|row| row.get("polish"));
        let charts: Vec<Value> = rows
            .map(|r| {
                r.iter()
                    .filter_map(|(slot, row)| {
                        let p = row.get("polish")?;
                        Some(json!({"slot": slot, "status": p.get("status"),
                                    "editsAccepted": p.get("edits_accepted")}))
                    })
                    .collect()
            })
            .unwrap_or_default();
        let this = entry(difficulty);
        return Some(json!({
            "report": html.to_string_lossy(),
            "profile": block.get("profile"),
            "polisher": block.get("polisher"),
            "charts": charts,
            "thisChart": this.is_some(),
            "refreshed": this
                .map(|p| p.get("refreshed").and_then(|x| x.as_bool()) != Some(false))
                .unwrap_or(false),
        }));
    }
    let exported = file_modified(&dir.join("report.json"))?;
    let stamped_polished = report
        .get("chart_model")
        .and_then(|m| m.get("polished"))
        .and_then(|p| p.as_bool())
        == Some(true);
    if polished < exported && !stamped_polished {
        return None;
    }
    let summary = read_json(&folder.join("summary.json")).unwrap_or(Value::Null);
    let charts: Vec<Value> = summary
        .get("charts")
        .and_then(|c| c.as_array())
        .map(|a| {
            a.iter()
                .map(|c| {
                    json!({"slot": c.get("slot"), "status": c.get("status"),
                           "editsAccepted": c.get("edits_accepted")})
                })
                .collect()
        })
        .unwrap_or_default();
    Some(json!({
        "report": html.to_string_lossy(),
        "profile": summary.get("profile"),
        "polisher": summary.get("polisher"),
        "charts": charts,
        "thisChart": true,
        "refreshed": false,
    }))
}

/// Normalized per-difficulty result, whichever target produced it.
#[tauri::command(async)]
pub fn get_result(
    app: AppHandle,
    base: String,
    target: String,
    difficulty: String,
) -> Result<Value, String> {
    let root = engine::repo_root(&app)?;

    if target == "native" {
        let qa = read_json(&analysis_dir(&root).join(format!("{base}.{difficulty}.qa.json")))
            .ok_or("no native result for that difficulty")?;
        let metrics = qa.get("metrics").cloned().unwrap_or(Value::Null);
        let critic = qa.get("critic").cloned().unwrap_or(Value::Null);
        return Ok(json!({
            "target": target,
            "difficulty": difficulty,
            "score": critic.get("score").and_then(|x| x.as_f64()),
            "criticIssues": critic.get("issues").cloned().unwrap_or(json!([])),
            "criticSummary": critic.get("summary").and_then(|x| x.as_str())
                .or_else(|| critic.get("notes").and_then(|x| x.as_str())),
            "humanReview": critic.get("human_review").and_then(|x| x.as_bool()).unwrap_or(false),
            "gates": gates_from(&metrics),
            "gateRules": gate_rules_from(&metrics),
            "metrics": metrics,
            "notes": metrics.get("event_count").and_then(|x| x.as_u64()),
            "designNotes": qa.get("design_notes").cloned().unwrap_or(Value::Null),
            "designSections": qa.get("design_sections").cloned().unwrap_or(json!([])),
            "previewPng": pick_preview(qa.get("previews"), &[".png"]),
            "clickOgg": pick_preview(qa.get("previews"), &[".ogg"]),
            "attempts": qa.get("attempts"),
            "outDir": analysis_dir(&root).to_string_lossy(),
            "extra": Value::Null,
        }));
    }

    let dir = target_dir(&root, &target).join(&base);
    let report = read_json(&dir.join("report.json")).ok_or("no report.json for that target")?;
    let chart = report
        .get("charts")
        .and_then(|c| c.get(&difficulty))
        .cloned()
        .ok_or("that difficulty is not in the report")?;
    let metrics = chart.get("metrics").cloned().unwrap_or(Value::Null);
    // Adapters write the critic both into the report and as a sidecar file.
    let critic = chart
        .get("critic")
        .filter(|c| !c.is_null())
        .cloned()
        .or_else(|| read_json(&dir.join(format!("{difficulty}.critic.json"))))
        .unwrap_or(Value::Null);
    let design = read_json(&dir.join(format!("{difficulty}.design.json"))).unwrap_or(Value::Null);

    let extra = if target == "saberforge" {
        json!({
            "njs": chart.get("njs"), "bombs": chart.get("bombs"), "arcs": chart.get("arcs"),
            "chains": chart.get("chains"), "simulatorClean": chart.get("simulator_clean"),
            "forcedResets": chart.get("forced_resets"), "difficultyRank": chart.get("difficulty_rank"),
            "jsmapVerified": report.get("jsmap_verified"), "referees": report.get("referees"),
        })
    } else {
        json!({
            "meter": chart.get("meter"), "jumps": chart.get("jumps"), "holds": chart.get("holds"),
            "repaired": chart.get("repaired"), "repairOk": chart.get("repair_ok"),
            "density": chart.get("density"), "meterMonotonic": report.get("meter_monotonic"),
            // Bars the chart spans (neural-era reports): bounds the re-roll range.
            "bars": chart.get("bars"),
            // Decoder options the chart was generated with (subdivision cap,
            // Stream mode, …) and what Stream mode laid out, when it was on.
            "options": chart.pointer("/engine/options"),
            "stream": chart.pointer("/engine/rhythm/stream"),
            // A polished chart: its tech counters as the polisher counts
            // them, and the counts of the chart it was polished from.
            "tech": chart.get("tech"),
            "polishBase": chart.pointer("/polish/base"),
        })
    };

    Ok(json!({
        "target": target,
        "difficulty": difficulty,
        "score": critic.get("score").and_then(|x| x.as_f64()),
        "criticIssues": critic.get("issues").cloned().unwrap_or(json!([])),
        "criticSummary": critic.get("summary").and_then(|x| x.as_str())
            .or_else(|| critic.get("notes").and_then(|x| x.as_str())),
        "humanReview": critic.get("human_review").and_then(|x| x.as_bool()).unwrap_or(false),
        "gates": gates_from(&metrics),
        "gateRules": gate_rules_from(&metrics),
        "metrics": metrics,
        "notes": chart.get("notes").and_then(|x| x.as_u64()),
        "designNotes": design.get("design_notes").cloned().unwrap_or(Value::Null),
        "designSections": design.get("sections").cloned().unwrap_or(json!([])),
        "previewPng": pick_preview(chart.get("previews"), &[".png"]),
        "clickOgg": pick_preview(chart.get("previews"), &[".ogg"]),
        "mode": report.get("mode"),
        "outDir": dir.to_string_lossy(),
        "extra": extra,
        "polish": polish_summary(&dir, &report, &difficulty),
        // The release the charts are stamped as (`stepforge --chart-model`).
        "chartModel": report.get("chart_model").filter(|m| m.is_object()),
    }))
}

/// Parsed note data for the in-app chart player. STEPFORGE only — the native
/// target emits beatmap JSON, not a simfile.
#[tauri::command(async)]
pub fn get_chart_notes(
    app: AppHandle,
    base: String,
    difficulty: String,
) -> Result<crate::simfile::Chart, String> {
    let root = engine::repo_root(&app)?;
    let dir = target_dir(&root, "stepforge").join(&base);
    // Prefer .ssc (richer); fall back to .sm.
    let mut candidates: Vec<PathBuf> = Vec::new();
    for ext in ["ssc", "sm"] {
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for e in rd.flatten() {
                let p = e.path();
                if p.extension().and_then(|s| s.to_str()) == Some(ext) {
                    candidates.push(p);
                }
            }
        }
    }
    let path = candidates
        .first()
        .ok_or_else(|| format!("no simfile in {}", dir.display()))?;
    let src = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    crate::simfile::parse_chart(&src, &difficulty)
        .ok_or_else(|| format!("difficulty '{difficulty}' not found in {}", path.display()))
}

/// Gemini models the app offers, with the measured trade-offs from
/// docs/model-comparison.md so the choice isn't blind.
#[tauri::command(async)]
pub fn gemini_models() -> Vec<Value> {
    vec![
        json!({"id": "gemini-3.8-flash", "label": "Gemini 3.8 Flash",
               "note": "Successor to 3.6 Flash (best foot flow of the measured models, \
                        ~$0.25/chart) at half 3.6's price until 2027-01-01. Not yet \
                        benchmarked on this pipeline itself.",
               "recommended": true}),
        json!({"id": "gemini-3.6-flash", "label": "Gemini 3.6 Flash",
               "note": "The measured previous default: best foot flow in the \
                        model comparison (~$0.25/chart at its price then).",
               "recommended": false}),
        json!({"id": "gemini-3.5-flash", "label": "Gemini 3.5 Flash",
               "note": "Slower and ~38% pricier; kept for comparison (~$0.41/chart)",
               "recommended": false}),
        json!({"id": "gemini-3.5-flash-lite", "label": "Gemini 3.5 Flash Lite",
               "note": "~86% cheaper (~$0.06/chart). Drafts well but over-uses jumps, \
                        so on its own it makes less danceable charts — it is the \
                        drafting tier in Hybrid mode, where the gates catch that.",
               "recommended": false}),
    ]
}

/// Model-routing modes, with the reasoning behind the default. Mirrors the
/// `BEATFORGE_LLM_MODE` block in `tools/beatforge/config.py`.
#[tauri::command(async)]
pub fn llm_modes() -> Vec<Value> {
    vec![
        json!({"id": "single", "label": "Single model (recommended)",
               "note": "The chosen model serves every call — designer, retries and \
                        critic. Predictable, and on the one full-length track measured \
                        so far it was also the cheaper of the two.",
               "recommended": true}),
        json!({"id": "hybrid", "label": "Hybrid — cheap drafts, escalated on failure",
               "note": "Flash Lite writes the first draft and it only ships if it clears \
                        every gate (timing, panel balance, holds, foot flow, dynamics); \
                        failures are re-authored by the quality model, which also always \
                        judges. Same quality floor either way — this is purely a cost \
                        bet, and it can go the wrong way: on a 178s track it came out \
                        ~17% MORE expensive because no cheap draft passed. Worth trying \
                        on short tracks; check Cost for the by-tier split.",
               "recommended": false}),
    ]
}

/// Chunked-processing modes, with the reasoning behind the default. Mirrors the
/// `BEATFORGE_CHUNK_MODE` block in `tools/beatforge/config.py`.
#[tauri::command(async)]
pub fn chunk_modes() -> Vec<Value> {
    vec![
        json!({"id": "auto", "label": "Chunked — section by section (recommended)",
               "note": "Designs one section of the song at a time: that section's \
                        audio, its onsets and its density budget only, plus a short \
                        summary of what the earlier sections decided. Tempo, the beat \
                        grid, the section map and the density plan are still measured \
                        once over the whole track and handed to every section as \
                        numbers, so nothing about the timing changes. Chunks a track \
                        longer than the chunk length below; shorter ones go in one \
                        call.",
               "recommended": true}),
        json!({"id": "always", "label": "Chunked — always, even for short tracks",
               "note": "Same, but never sends a whole track in one call however short \
                        it is. Use this if a local model is still running out of VRAM \
                        on tracks under the chunk length.",
               "recommended": false}),
        json!({"id": "never", "label": "Whole song — one call per chart",
               "note": "The pre-chunking behaviour: the entire track and the entire \
                        onset inventory go in a single request. Fine on Gemini, which \
                        has the context for it; on a local model this is what spills \
                        out of VRAM into system RAM and crawls. Kept so the two modes \
                        can be compared on the same song and the same model. (On the \
                        Gemini 4 Argon backend, the recommended mode already sends a \
                        song of up to 15 minutes whole — that is what lets its prompt \
                        cache pay for itself.)",
               "recommended": false}),
    ]
}

/* ----------------------------- packs & install ---------------------------- */

/// The game's `Songs` directory: the one set in Settings, else the usual place.
fn songs_dir(app: &AppHandle) -> Option<PathBuf> {
    match engine::load_settings(app).songs_dir.trim() {
        "" => crate::library::default_songs_dir(),
        dir => Some(PathBuf::from(dir)),
    }
}

/// The key of a song in `song_meta.json`: its id, for the few registered tracks
/// whose id is not their base.
fn id_of(root: &Path, base: &str) -> String {
    let (cat, _) = catalogue(root);
    cat.into_iter().find(|(_, b)| b == base).map_or_else(|| base.to_string(), |(id, _)| id)
}

/// Where the song goes in the game now, by its pack and folder name.
fn place_of(app: &AppHandle, root: &Path, base: &str) -> Option<PathBuf> {
    let packs = crate::library::load_packs(root).assignments;
    let pack = packs.get(base).map_or(installs::DEFAULT_PACK, String::as_str);
    Some(installs::place(&songs_dir(app)?, pack, &installs::folder_of(root, &id_of(root, base), base)))
}

/// Pack assignments plus the resolved game `Songs` directory.
#[tauri::command(async)]
pub fn list_packs(app: AppHandle) -> Result<Value, String> {
    let root = engine::repo_root(&app)?;
    let packs = crate::library::packs_in_library(&root);
    let mut names: Vec<String> = packs.assignments.values().cloned().collect();
    names.sort();
    names.dedup();
    let songs_dir = songs_dir(&app);
    // Pack folders already in the game's Songs directory, so a song can be
    // filed under an existing pack without retyping its name.
    let mut installed: Vec<String> = songs_dir
        .as_ref()
        .and_then(|d| std::fs::read_dir(d).ok())
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .filter(|e| e.path().is_dir())
                .filter_map(|e| e.file_name().into_string().ok())
                .filter(|n| !n.starts_with('.'))
                .collect()
        })
        .unwrap_or_default();
    installed.sort_by_key(|n| n.to_lowercase());
    Ok(json!({
        "assignments": packs.assignments,
        "packs": names,
        "installedPacks": installed,
        "songsDir": songs_dir.as_ref().map(|p| p.to_string_lossy().to_string()),
        "songsDirExists": songs_dir.as_ref().map(|p| p.is_dir()).unwrap_or(false),
        "detected": crate::library::detect_song_dirs()
            .iter().map(|p| p.to_string_lossy().to_string()).collect::<Vec<_>>(),
    }))
}

/// Assign a song to a pack (empty string unfiles it).
#[tauri::command(async)]
pub fn set_song_pack(app: AppHandle, base: String, pack: String) -> Result<(), String> {
    let root = engine::repo_root(&app)?;
    file_song(&app, &root, &base, &pack)
}

/// See `set_song_pack`. A copy in the game stays where it is until the song is
/// installed again; `installs` then moves it.
fn file_song(app: &AppHandle, root: &Path, base: &str, pack: &str) -> Result<(), String> {
    installs::note_copies(root, base, place_of(app, root, base))?;
    let mut packs = crate::library::load_packs(root);
    if pack.trim().is_empty() {
        packs.assignments.remove(base);
    } else {
        packs.assignments.insert(base.to_string(), pack.trim().to_string());
    }
    crate::library::save_packs(root, &packs)
}

/// Copy emitted song folders into the game's Songs directory as
/// `<Songs>/<Pack>/<Folder>/` (see `installs`). With `base` set, installs that
/// one song; otherwise installs every song assigned to `pack`. A song that
/// cannot be installed does not stop the rest: `skipped` says why.
#[tauri::command(async)]
pub fn install_to_game(
    app: AppHandle,
    base: Option<String>,
    pack: Option<String>,
) -> Result<Value, String> {
    let root = engine::repo_root(&app)?;
    let songs_dir = songs_dir(&app).ok_or("could not determine the game's Songs directory")?;
    if !songs_dir.is_dir() {
        return Err(format!(
            "Songs directory not found: {}. Set it in Settings.",
            songs_dir.display()
        ));
    }
    let assignments = crate::library::packs_in_library(&root).assignments;

    let targets: Vec<String> = match (&base, &pack) {
        // Its charts can be there still when its file was deleted by hand.
        (Some(b), _) if !in_library(&root, b) => return Err(format!("“{b}” is not in your library.")),
        (Some(b), _) => vec![b.clone()],
        (None, Some(p)) => crate::library::Packs {
            assignments: assignments.clone(),
        }
        .songs_in(p),
        _ => return Err("specify a song or a pack".into()),
    };
    if targets.is_empty() {
        return Err("nothing to install".into());
    }

    let (_, names) = catalogue(&root);
    let mut installed = Vec::new();
    let mut skipped = Vec::new();
    for b in targets {
        let Some(src) = artwork::chart_dir(&root, &b) else {
            continue; // not charted for StepMania yet
        };
        let pack_name = pack
            .as_deref()
            .or_else(|| assignments.get(&b).map(String::as_str))
            .unwrap_or(installs::DEFAULT_PACK);
        let id = id_of(&root, &b);
        let dest = installs::place(&songs_dir, pack_name, &installs::folder_of(&root, &id, &b));
        match installs::install(&root, &songs_dir, &src, &dest, &b) {
            Ok(()) => installed.push(dest.to_string_lossy().to_string()),
            Err(e) => {
                let title = names.get(&id).map_or(b.as_str(), |(t, _)| t.as_str());
                skipped.push(format!("“{title}”: {e}"));
            }
        }
    }
    if installed.is_empty() && !skipped.is_empty() {
        return Err(format!("Not installed: {}", skipped.join("\n")));
    }
    if installed.is_empty() {
        return Err("There are no charts to install yet. Generate them first.".into());
    }
    Ok(json!({ "installed": installed, "skipped": skipped }))
}

/* -------------------------------- delete --------------------------------- */

/// What deleting a song would touch besides the app's own data.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DeletePreview {
    pub base: String,
    /// Copies of it in the game.
    pub in_game: Vec<String>,
    /// Audio that was put in the library folder by hand (see `remove::hand_placed`).
    pub hand_placed: Vec<String>,
}

#[tauri::command(async)]
pub fn delete_preview(app: AppHandle, bases: Vec<String>) -> Result<Vec<DeletePreview>, String> {
    let root = engine::repo_root(&app)?;
    let text = |p: PathBuf| p.to_string_lossy().to_string();
    bases
        .into_iter()
        .map(|base| {
            crate::remove::check_base(&base)?;
            Ok(DeletePreview {
                in_game: installs::copies(&root, &base, place_of(&app, &root, &base)).into_iter().map(text).collect(),
                hand_placed: crate::remove::hand_placed(&root, &base).into_iter().map(text).collect(),
                base,
            })
        })
        .collect()
}

/// Delete a song with everything made for it, and with `from_game` its copies
/// in the game too. The file it was imported from is somewhere else and is not
/// touched. The caller makes sure no job is running for the song.
#[tauri::command(async)]
pub fn delete_song(app: AppHandle, base: String, from_game: bool) -> Result<(), String> {
    crate::remove::check_base(&base)?;
    let root = engine::repo_root(&app)?;
    // Before its name and pack are forgotten, which say where to look.
    let here = place_of(&app, &root, &base);
    installs::note_copies(&root, &base, here.clone())?;
    let in_game = if from_game { installs::copies(&root, &base, here) } else { Vec::new() };
    let (cat, _) = catalogue(&root);
    let mut ids: Vec<&str> = cat.iter().filter(|(_, b)| **b == base).map(|(id, _)| id.as_str()).collect();
    ids.push(&base);
    crate::remove::delete_song(&root, &base, &ids, &in_game)
}

/* ------------------------------- song art -------------------------------- */

/// Set a song's banner or background, whether or not it has charts yet (see
/// `artwork`). `kind` is "banner" or "background"; a background may be a video.
#[tauri::command(async)]
pub fn set_song_asset(
    app: AppHandle,
    base: String,
    kind: String,
    source: String,
) -> Result<Value, String> {
    let root = engine::repo_root(&app)?;
    let file = artwork::set(&root, &base, artwork::Kind::parse(&kind)?, Path::new(&source))?;
    Ok(json!({ "file": file.to_string_lossy(), "isVideo": artwork::is_video(&file) }))
}

/// Current artwork for a song, if any.
#[tauri::command(async)]
pub fn get_song_assets(app: AppHandle, base: String) -> Result<Value, String> {
    let root = engine::repo_root(&app)?;
    let find = |kind| artwork::find(&root, &base, kind).map(|p| p.to_string_lossy().to_string());
    Ok(json!({
        "banner": find(artwork::Kind::Banner),
        "background": find(artwork::Kind::Background),
    }))
}

/// Generate artwork with assetforge (Vertex/Gemini: Imagen for stills, Veo for
/// video) and attach it. Streams progress like any other job.
#[tauri::command(async)]
pub fn generate_song_asset(
    app: AppHandle,
    job_id: String,
    base: String,
    kind: String,
    media: String,
    prompt: String,
) -> Result<(), String> {
    let root = engine::repo_root(&app)?;
    let dir = target_dir(&root, "stepforge").join(&base);
    if !dir.is_dir() {
        return Err("this song has no emitted StepMania folder yet — generate charts first".into());
    }
    let ext = if media == "video" { "mp4" } else { "png" };
    let file = match kind.as_str() {
        "banner" => format!("{base}-banner.{ext}"),
        "background" => format!("{base}-bg.{ext}"),
        _ => return Err("kind must be 'banner' or 'background'".into()),
    };
    // ITGmania wheel banners are 2:1; backgrounds are widescreen.
    let aspect = if kind == "banner" { "16:9" } else { "16:9" };
    let out = dir.join(&file);
    engine::spawn_assetforge(
        &app,
        job_id,
        media,
        prompt,
        out.to_string_lossy().to_string(),
        aspect.to_string(),
    )
}

/// Point the simfile at artwork that generation just produced.
#[tauri::command(async)]
pub fn attach_generated_asset(app: AppHandle, base: String, kind: String) -> Result<Value, String> {
    let root = engine::repo_root(&app)?;
    let dir = target_dir(&root, "stepforge").join(&base);
    let prefix = if kind == "banner" {
        format!("{base}-banner.")
    } else {
        format!("{base}-bg.")
    };
    let found = std::fs::read_dir(&dir)
        .map_err(|e| e.to_string())?
        .flatten()
        .find_map(|e| {
            let p = e.path();
            let n = p.file_name()?.to_str()?.to_string();
            n.starts_with(&prefix).then_some(n)
        })
        .ok_or("no generated artwork found")?;
    let tag = if kind == "banner" {
        "BANNER"
    } else {
        "BACKGROUND"
    };
    for sf in crate::library::simfiles_in(&dir) {
        crate::library::set_simfile_tag(&sf, tag, &found)?;
    }
    Ok(json!({ "file": found }))
}

/* --------------------------------- cost ---------------------------------- */

/// Per-song cost joined with what that spend actually bought: emitted charts,
/// critic scores and note counts.
#[tauri::command(async)]
pub fn cost_by_song(app: AppHandle) -> Result<Vec<Value>, String> {
    let root = engine::repo_root(&app)?;
    let rollup = read_json(&root.join("build/cost/cost-report.json"));
    let per_song = rollup
        .as_ref()
        .and_then(|r| r.get("per_song"))
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();

    // Union of songs that cost money and songs that produced output.
    let mut names: Vec<String> = per_song.keys().cloned().collect();
    for t in ["stepforge", "saberforge"] {
        if !target_enabled(t) {
            continue;
        }
        if let Ok(rd) = std::fs::read_dir(target_dir(&root, t)) {
            for e in rd.flatten() {
                if e.path().join("report.json").is_file() {
                    if let Some(n) = e.file_name().to_str() {
                        names.push(n.to_string());
                    }
                }
            }
        }
    }
    names.sort();
    names.dedup();

    let (cat, meta) = catalogue(&root);
    let mut out = Vec::new();
    for name in names {
        // The ledger keys by track id; artifacts key by base. Try both.
        let base = cat.get(&name).cloned().unwrap_or_else(|| name.clone());
        let cost = per_song
            .get(&name)
            .or_else(|| per_song.get(&base))
            .cloned()
            .unwrap_or(Value::Null);

        let mut charts = Vec::new();
        let mut best: Option<f64> = None;
        let mut total_notes: u64 = 0;
        if let Some(report) = read_json(
            &target_dir(&root, "stepforge")
                .join(&base)
                .join("report.json"),
        ) {
            if let Some(map) = report.get("charts").and_then(|c| c.as_object()) {
                for (diff, info) in map {
                    let score = info
                        .get("critic")
                        .and_then(|c| c.get("score"))
                        .and_then(|s| s.as_f64());
                    let notes = info.get("notes").and_then(|n| n.as_u64()).unwrap_or(0);
                    total_notes += notes;
                    if let Some(s) = score {
                        best = Some(best.map_or(s, |b: f64| b.max(s)));
                    }
                    charts.push(json!({
                        "difficulty": diff, "notes": notes, "score": score,
                        "meter": info.get("meter"),
                        "gatesPass": info.get("metrics").and_then(|m| m.get("gates"))
                            .and_then(|g| g.as_object())
                            .map(|g| g.values().all(|v| v.as_bool().unwrap_or(false))),
                    }));
                }
            }
        }
        let title = meta
            .get(&name)
            .or_else(|| meta.get(&base))
            .map(|(t, _)| t.clone());
        out.push(json!({
            "song": name,
            "base": base,
            "title": title,
            "usd": cost.get("usd").and_then(|v| v.as_f64()).unwrap_or(0.0),
            "llmUsd": cost.get("llm_usd").and_then(|v| v.as_f64()).unwrap_or(0.0),
            "computeUsd": cost.get("compute_usd").and_then(|v| v.as_f64()).unwrap_or(0.0),
            "modelCalls": cost.get("model_calls").and_then(|v| v.as_u64()).unwrap_or(0),
            "cacheHitAnalysis": cost.get("cache_hit_analysis").and_then(|v| v.as_bool()).unwrap_or(false),
            "charts": charts,
            "bestScore": best,
            "totalNotes": total_notes,
        }));
    }
    Ok(out)
}

#[tauri::command(async)]
pub fn cost_report(app: AppHandle) -> Result<Value, String> {
    let root = engine::repo_root(&app)?;
    Ok(json!({
        "rollup": read_json(&root.join("build/cost/cost-report.json")),
        "markdown": std::fs::read_to_string(root.join("build/cost/cost-report.md")).ok(),
        "hasLedger": root.join("build/cost").is_dir(),
    }))
}

#[tauri::command(async)]
pub fn refresh_cost_report(app: AppHandle, job_id: String) -> Result<(), String> {
    engine::spawn_streaming(&app, job_id, vec!["cost-report".into(), "--stdout".into()])
}

/// Probing the environment costs ~0.7s (three subprocess spawns, one of which
/// imports numpy/scipy/soundfile). It was being re-run on every library refresh,
/// so the result is memoized; pass `force` to re-probe (Settings "recheck").
static STATUS_CACHE: Mutex<Option<(Instant, Value)>> = Mutex::new(None);
const STATUS_TTL: Duration = Duration::from_secs(20);

#[tauri::command(async)]
pub fn engine_status(app: AppHandle, force: Option<bool>) -> Value {
    if !force.unwrap_or(false) {
        if let Ok(guard) = STATUS_CACHE.lock() {
            if let Some((at, v)) = guard.as_ref() {
                if at.elapsed() < STATUS_TTL {
                    return v.clone();
                }
            }
        }
    }
    let v = probe_engine_status(app);
    if let Ok(mut guard) = STATUS_CACHE.lock() {
        *guard = Some((Instant::now(), v.clone()));
    }
    v
}

fn probe_engine_status(app: AppHandle) -> Value {
    let root = engine::repo_root(&app).ok();
    let py = engine::python_bin(&app);

    // Does the interpreter start at all? Kept apart from the import probe so
    // "the path is wrong" and "a library is broken" are never the same message.
    let python_error = match engine::python_command(&app).arg("--version").output() {
        Ok(o) if o.status.success() => String::new(),
        Ok(o) => format!("Python did not start: {}", diagnostics::describe_failure(&o)),
        Err(e) => format!("Python could not be started: {e}"),
    };
    let python_ok = python_error.is_empty();

    let mut probe = diagnostics::ImportProbe::default();
    let mut probed = false;
    if let (true, Some(r)) = (python_ok, &root) {
        probed = true;
        probe = match engine::python_command(&app)
            .args(["-c", diagnostics::STATUS_PROBE])
            .env("PYTHONPATH", r.join("tools"))
            .current_dir(r)
            .output()
        {
            Ok(o) => diagnostics::probe_from_output(&o),
            Err(e) => diagnostics::ImportProbe {
                died: Some(format!("it could not be started: {e}")),
                ..Default::default()
            },
        };
    }
    let beatforge_ok = probed && probe.engine_ok();
    let import_error = if probed { probe.engine_error() } else { String::new() };
    for e in [&python_error, &import_error] {
        diagnostics::record_error(e.as_str());
    }
    let ffmpeg = engine::ffmpeg_bin(&app);
    let ffmpeg_ok = engine::command(&ffmpeg)
        .arg("-version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    let bundled = crate::install::bundled_python()
        .map(|p| p.to_string_lossy() == py.as_str())
        .unwrap_or(false);

    json!({
        "engineRoot": root.map(|r| r.to_string_lossy().to_string()),
        "python": py,
        "pythonOk": python_ok,
        "pythonError": python_error,
        "beatforgeOk": beatforge_ok,
        "importError": import_error,
        "moduleErrors": probe.failed,
        "ffmpeg": ffmpeg,
        "ffmpegOk": ffmpeg_ok,
        "onnxruntimeOk": probed && probe.onnxruntime_ok(),
        "onnxruntimeError": probe.failed.get("onnxruntime").cloned().unwrap_or_default(),
        // The app's own Python: "pip install" is never the fix, reinstalling is.
        "bundled": bundled,
    })
}

/// The text behind "Copy diagnostics": app version, OS, CPU, the engine's
/// self-test and the last error, with the user's folders, name and song names
/// taken out. Runs the self-test, so it takes a few seconds.
#[tauri::command(async)]
pub fn engine_diagnostics(app: AppHandle) -> String {
    diagnostics::report(&app)
}

#[tauri::command(async)]
pub fn get_settings(app: AppHandle) -> Settings {
    engine::load_settings(&app)
}

#[tauri::command(async)]
pub fn save_settings(app: AppHandle, settings: Settings) -> Result<(), String> {
    // Python/ffmpeg/engine-root may have changed — drop the memoized probe.
    if let Ok(mut guard) = STATUS_CACHE.lock() {
        *guard = None;
    }
    // …and with them, possibly, WHICH engine CLI is being driven. Only then:
    // the Generate screen saves on every toggle and slider, and forgetting the
    // answer each time would cost a Python start-up before every run.
    if cli_identity_changed(&engine::load_settings(&app), &settings) {
        if let Ok(mut guard) = CLI_SUPPORT.lock() {
            *guard = None;
        }
    }
    engine::save_settings(&app, &settings)
}

/// Run one of the engine's backend checks (`inkling-check`, `inkling-probe`,
/// `argon-check`) and return its json verdict.
///
/// All are short-lived and answer a question the user is waiting on, so they
/// run to completion here rather than streaming as a job. The engine prints one
/// json object and never raises — a failed check is a verdict with a message,
/// which is the entire reason to offer the button (REQ-INK-09).
fn run_check_cmd(app: AppHandle, sub: &str, timeout_hint: &str) -> Result<Value, String> {
    run_check_args(app, sub, &[], timeout_hint)
}

/// `run_check_cmd` for a subcommand that takes arguments (`neural-status --json`).
fn run_check_args(
    app: AppHandle,
    sub: &str,
    extra: &[&str],
    timeout_hint: &str,
) -> Result<Value, String> {
    let mut argv = vec![sub.to_string()];
    argv.extend(extra.iter().map(|a| a.to_string()));
    let mut cmd = engine::engine_command(&app, &argv)?;
    let out = cmd
        .output()
        .map_err(|e| format!("could not run the engine ({sub}): {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    // The verdict is the LAST json line: the engine may print warnings first.
    let line = stdout
        .lines()
        .rev()
        .find(|l| l.trim_start().starts_with('{'))
        .unwrap_or("");
    serde_json::from_str::<Value>(line).map_err(|_| {
        let err = String::from_utf8_lossy(&out.stderr);
        let tail: Vec<&str> = err.trim().lines().rev().take(6).collect();
        // How it ended comes first: a crash (a missing DLL, an instruction the
        // CPU lacks) leaves no traceback, and used to read as "no result".
        let how = diagnostics::describe_status(&out.status)
            .map(|h| format!(" It {h}."))
            .unwrap_or_default();
        let hint = if timeout_hint.is_empty() {
            String::new()
        } else {
            format!(" ({timeout_hint})")
        };
        format!(
            "The engine gave no answer to `{sub}`{hint}.{how}\n{}",
            tail.into_iter().rev().collect::<Vec<_>>().join("\n")
        )
    })
}

/// Resolve Modal proxy-token auth and the served model string (REQ-INK-02).
#[tauri::command(async)]
pub fn inkling_check(app: AppHandle) -> Result<Value, String> {
    run_check_cmd(
        app,
        "inkling-check",
        "a Managed Endpoint scales to zero, so a cold start can take a while",
    )
}

/// The differential audio probe (REQ-INK-05) — two clips, one prompt, temp 0.
#[tauri::command(async)]
pub fn inkling_probe(app: AppHandle) -> Result<Value, String> {
    run_check_cmd(
        app,
        "inkling-probe",
        "this sends two clips and can take a minute on a cold endpoint",
    )
}

/// Gemini 4 Argon: resolve the transport and credentials, then run the two-tone
/// audio probe at `low` thinking. Two tiny paid calls (about a cent) that prove
/// the credentials, model access and audio input before a chart pays for them.
#[tauri::command(async)]
pub fn argon_check(app: AppHandle) -> Result<Value, String> {
    run_check_cmd(
        app,
        "argon-check",
        "Argon thinks before it answers, so even the probe can take a minute",
    )
}

/// The local neural chart engine (StepForge Flow): whether the ONNX weights are
/// installed, where the engine looks for them, and the presets and style
/// sliders it offers. Free and offline — it reads a json file and test-imports
/// onnxruntime; nothing is sent anywhere. "Not installed" is an answer
/// (`installed: false` plus an `error` saying what to do), not a failure.
///
/// The model directory follows the SAVED settings (BEATFORGE_NEURAL_MODEL_DIR),
/// like every other check here.
#[tauri::command(async)]
pub fn neural_status(app: AppHandle) -> Result<Value, String> {
    let probe = probe_neural_status(&app);
    remember_cli_support(cli_support(&probe));
    // Always an object: a probe that failed is an answer too, and carries its
    // real reason instead of collapsing into "the engine is too old".
    Ok(match probe {
        Ok(v) if v.is_object() => v,
        Ok(v) => probe_failure(&format!("the engine answered `neural-status` with {v}, not a status")),
        Err(e) => {
            diagnostics::record_error(e.as_str());
            probe_failure(&e)
        }
    })
}

fn probe_neural_status(app: &AppHandle) -> Result<Value, String> {
    // An app update may have shipped newer weights than the workspace holds;
    // make sure that copy has landed (it also runs at startup) before asking.
    let _ = crate::install::refresh_workspace_models();
    run_check_args(
        app.clone(),
        "neural-status",
        &["--json"],
        "",
    )
}

/// Could these two settings be driving different engine installs? The CLI is
/// identified by where its code is and which interpreter runs it.
fn cli_identity_changed(before: &Settings, after: &Settings) -> bool {
    before.engine_root.trim() != after.engine_root.trim()
        || before.python_path.trim() != after.python_path.trim()
}

/// What the last `neural-status` probe said about the CLI. Memoized because a
/// probe is a Python start-up, and every stepforge run needs the answer; reset
/// when settings are saved (the engine root or interpreter may have changed)
/// and refreshed whenever the status is re-checked.
static CLI_SUPPORT: Mutex<Option<CliSupport>> = Mutex::new(None);

fn remember_cli_support(support: CliSupport) {
    if let Ok(mut guard) = CLI_SUPPORT.lock() {
        *guard = Some(support);
    }
}

/// Which argv the installed engine takes, probing once if nobody has yet. The
/// GUI normally has (Generate loads the status on mount); headless has not.
pub fn cli_support_cached(app: &AppHandle) -> CliSupport {
    if let Some(known) = CLI_SUPPORT.lock().ok().and_then(|g| *g) {
        return known;
    }
    let support = cli_support(&probe_neural_status(app));
    remember_cli_support(support);
    support
}

/// Save what a song is called and write it into the charts it already has.
/// Returns (simfiles changed, whether the copy in the game was changed too).
fn name_song(
    app: &AppHandle,
    root: &Path,
    id: &str,
    title: &str,
    artist: &str,
    folder: Option<&str>,
) -> Result<(usize, bool), String> {
    let (cat, _) = catalogue(root);
    let base = cat.get(id).cloned().unwrap_or_else(|| id.to_string());
    // Before the folder name changes, which says where to look.
    let in_game = installs::copies(root, &base, place_of(app, root, &base));
    installs::note_copies(root, &base, place_of(app, root, &base))?;
    let meta = crate::songmeta::save(root, id, title, artist, folder)?;
    let emitted = target_dir(root, "stepforge").join(&base);
    let changed = crate::library::set_song_names(&emitted, &meta.title, &meta.artist)?;
    let mut renamed = 0;
    for dir in in_game.iter().filter(|_| changed > 0) {
        renamed += crate::library::set_song_names(dir, &meta.title, &meta.artist)?;
    }
    Ok((changed, renamed > 0))
}

/// The folder name a song called this would be given.
#[tauri::command(async)]
pub fn default_folder(app: AppHandle, track_id: String, title: String, artist: String) -> Result<String, String> {
    Ok(installs::default_folder(&engine::repo_root(&app)?, &track_id, &title, &artist))
}

/// Save everything the user sets about a song: title, artist, folder name (blank
/// for the default one) and pack (blank for none). Charts it already has are
/// updated in place, here and in the game; nothing is generated again. `move` is
/// true when the copy in the game is still under the old pack or folder name:
/// installing the song moves it.
#[tauri::command(async)]
pub fn save_song(
    app: AppHandle,
    track_id: String,
    title: String,
    artist: String,
    folder: String,
    pack: String,
) -> Result<Value, String> {
    let root = engine::repo_root(&app)?;
    let (cat, _) = catalogue(&root);
    let base = cat.get(&track_id).cloned().unwrap_or_else(|| track_id.clone());
    let folder = match installs::safe_folder(&folder) {
        f if f.is_empty() => installs::default_folder(&root, &track_id, &title, &artist),
        f => f,
    };
    let (charts, in_game) = name_song(&app, &root, &track_id, &title, &artist, Some(&folder))?;
    file_song(&app, &root, &base, &pack)?;
    let to_move = match (songs_dir(&app), place_of(&app, &root, &base)) {
        (Some(songs), Some(here)) => installs::to_move(&root, &base, &songs, &here),
        _ => false,
    };
    Ok(json!({ "charts": charts, "inGame": in_game, "move": to_move }))
}

/// Copy an emitted song folder to a destination. Returns the created path.
#[tauri::command(async)]
pub fn export_song_folder(
    app: AppHandle,
    base: String,
    target: String,
    dest_dir: String,
) -> Result<String, String> {
    let root = engine::repo_root(&app)?;
    if target == "native" {
        return Err(
            "the native beatmap target emits JSON into build/analysis, not a song folder".into(),
        );
    }
    let src = target_dir(&root, &target).join(&base);
    if !src.is_dir() {
        return Err(format!("no emitted {target} folder for '{base}'"));
    }
    let dest = PathBuf::from(&dest_dir).join(installs::folder_of(&root, &id_of(&root, &base), &base));
    installs::export(&src, &dest, &base).map_err(|e| format!("not exported: {e}"))?;
    Ok(dest.to_string_lossy().into())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `<repo>/desktop/src-tauri` -> `<repo>`
    fn repo() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf()
    }

    #[test]
    fn safe_base_matches_engine_slug() {
        assert_eq!(safe_base("Midnight City"), "midnight_city");
        assert_eq!(safe_base("Some  Will -- Say!"), "some_will_say");
        assert_eq!(safe_base("---"), "song");
        assert_eq!(safe_base("Track 01"), "track_01");
    }

    #[cfg(unix)]
    fn output(code: i32, stdout: &str, stderr: &str) -> std::process::Output {
        use std::os::unix::process::ExitStatusExt;
        std::process::Output {
            status: std::process::ExitStatus::from_raw(code << 8),
            stdout: stdout.into(),
            stderr: stderr.into(),
        }
    }

    /// Issue #30 came with the message and nothing else, and the message said
    /// that MP3s work without ffmpeg.
    #[cfg(unix)]
    #[test]
    fn a_failed_conversion_says_what_is_wrong_and_what_to_do() {
        let said = EngineSaid::parse(&output(
            1,
            "a warning\n{\"ok\": false, \"error\": \"no MP3 audio was found in it\", \
             \"cause\": \"Unspecified internal error.\", \"source\": \"no MP3 audio found, 4096 bytes\"}\n",
            "",
        ));
        let src = Path::new("/music/song.mp3");
        let text = said.message(src, &NoFfmpeg::Missing);
        assert!(text.starts_with("Could not convert /music/song.mp3: no MP3 audio was found in it.\n\n"), "{text}");
        assert!(text.contains("Install it, or set its path in Settings"), "{text}");
        assert!(text.ends_with(
            "Details, if you report this: Unspecified internal error.; no MP3 audio found, 4096 bytes"
        ), "{text}");
        assert!(!text.contains("work as is"));

        // A path in Settings that does not start is the thing to correct.
        let denied = std::io::Error::new(std::io::ErrorKind::PermissionDenied, "Access is denied.");
        let text = said.message(src, &NoFfmpeg::new(true, &denied));
        assert!(text.contains("The ffmpeg set in Settings did not start (Access is denied.)"), "{text}");
        assert!(!text.contains("Install it"), "{text}");
    }

    #[cfg(unix)]
    #[test]
    fn a_converter_that_crashed_or_converted_is_understood() {
        let crashed = EngineSaid::parse(&output(3, "", "Traceback\nImportError: numpy\n"));
        assert_eq!(
            crashed.error,
            "the built-in converter stopped: it exited with code 3: Traceback | ImportError: numpy"
        );
        assert_eq!(crashed.details(), "");
        let fine = EngineSaid::parse(&output(0, "{\"ok\": true, \"method\": \"direct\"}\n", "Note: x"));
        assert_eq!(fine, EngineSaid::default());
        let recovered = EngineSaid::parse(&output(
            0, "{\"ok\": true, \"method\": \"frames\", \"cause\": \"c\", \"source\": \"s\"}\n", ""));
        assert_eq!((recovered.error.as_str(), recovered.details().as_str()), ("", "c; s"));
    }

    #[test]
    fn only_a_missing_ffmpeg_nobody_asked_for_is_normal() {
        use std::io::{Error, ErrorKind};
        let missing = Error::new(ErrorKind::NotFound, "not found");
        assert_eq!(NoFfmpeg::new(false, &missing), NoFfmpeg::Missing);
        assert!(NoFfmpeg::new(true, &missing).note().contains("set in Settings did not start"));
        let denied = Error::new(ErrorKind::PermissionDenied, "denied");
        assert!(NoFfmpeg::new(false, &denied).note().contains("on the PATH did not start: denied"));
        assert_eq!(file_kind(Path::new("/x/A Song.MP3")), ".mp3");
    }

    #[test]
    fn songs_named_in_other_scripts_do_not_replace_each_other() {
        assert_eq!(import_base("Midnight City"), "midnight_city");
        assert_eq!(import_base("Don\u{2019}t Stop"), "don_t_stop", "punctuation is not a letter");
        let (a, b) = (import_base("BTS - 봄날"), import_base("BTS - 피 땀 눈물"));
        assert!(a.starts_with("bts_") && b.starts_with("bts_"));
        assert_ne!(a, b);
        assert_ne!(import_base("밤편지"), import_base("좋은 날"));
        assert_eq!(a, import_base("BTS - 봄날"), "importing a file again finds the same song");
    }

    #[test]
    fn a_saved_name_is_what_the_library_shows() {
        let f = fixture("names");
        std::fs::create_dir_all(f.0.join("tools/beatforge")).unwrap();
        std::fs::write(f.0.join("tools/beatforge/config.py"), "TRACK_META['a'] = ('It\\'s Old', 'X')\n").unwrap();
        assert_eq!(catalogue(&f.0).1["a"].0, "It's Old");
        crate::songmeta::save(&f.0, "a", "Don't Stop", "Me", None).unwrap();
        assert_eq!(catalogue(&f.0).1["a"], ("Don't Stop".to_string(), "Me".to_string()));
    }

    #[test]
    fn parses_real_config_catalogue_and_meta() {
        let (cat, meta) = catalogue(&repo());
        // Dict-literal block entries.
        assert_eq!(
            cat.get("overdrive").map(|s| s.as_str()),
            Some("overdrive_pulse")
        );
        assert_eq!(cat.get("neon").map(|s| s.as_str()), Some("neon_nights"));
        assert_eq!(
            meta.get("overdrive").cloned(),
            Some(("Overdrive Pulse".into(), "Sweet Papa & the Tones".into()))
        );
        // Appended `TRACK_META['x'] = (...)` lines.
        assert_eq!(
            meta.get("fm2_banana_banana").cloned(),
            Some(("Banana Banana".into(), "Sweet Papa & the Tones".into()))
        );
        // Non-ASCII title survives.
        assert!(meta.contains_key("fm2_kieteyuku"));
    }

    /// Build a throwaway tree mirroring the engine's real on-disk layout.
    struct Fixture(PathBuf);
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn fixture(tag: &str) -> Fixture {
        let root = std::env::temp_dir().join(format!("bf-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("assets/tracks")).unwrap();
        std::fs::create_dir_all(root.join("build/analysis")).unwrap();
        Fixture(root)
    }

    fn write(p: &Path, s: &str) {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, s).unwrap();
    }

    #[test]
    fn track_status_follows_real_artifacts() {
        let f = fixture("status");
        let root = &f.0;
        let empty_cat = HashMap::new();
        let empty_meta = HashMap::new();

        // A non-ogg source cannot be opened by the engine at all.
        let mp3 = root.join("assets/tracks/song.mp3");
        write(&mp3, "x");
        let t = track_from_path(root, &mp3, &empty_cat, &empty_meta);
        assert_eq!(t.status, "unconverted");
        assert!(!t.is_ogg);

        // .ogg with no analysis -> draft
        let ogg = root.join("assets/tracks/song.ogg");
        write(&ogg, "x");
        let t = track_from_path(root, &ogg, &empty_cat, &empty_meta);
        assert_eq!(t.status, "draft");
        assert_eq!(t.base, "song");

        // analysis.json -> analyzed, with the engine's real key names
        write(
            &root.join("build/analysis/song.analysis.json"),
            r#"{"bpm":119.945,"offset":0.423,"duration_s":30.0,
                "sustain_available":4,
                "onsets":[{"id":"m001","time":0.43},{"id":"m002","time":0.9}]}"#,
        );
        let t = track_from_path(root, &ogg, &empty_cat, &empty_meta);
        assert_eq!(t.status, "analyzed");
        assert_eq!(t.bpm, Some(119.945));
        assert_eq!(t.duration_sec, Some(30.0)); // `duration_s`, not `duration`
        assert_eq!(t.onsets, Some(2));
        assert_eq!(t.sustain_count, Some(4)); // a count, not a bool

        // an emitted song folder -> charted
        write(
            &root.join("build/stepmania/song/report.json"),
            r#"{"charts":{"easy":{}}}"#,
        );
        let t = track_from_path(root, &ogg, &empty_cat, &empty_meta);
        assert_eq!(t.status, "charted");
        assert_eq!(t.targets, vec!["stepforge".to_string()]);
    }

    #[test]
    fn catalogue_id_overrides_base_for_registered_tracks() {
        let f = fixture("cat");
        let root = &f.0;
        let ogg = root.join("assets/tracks/overdrive_pulse.ogg");
        write(&ogg, "x");
        let mut cat = HashMap::new();
        cat.insert("overdrive".to_string(), "overdrive_pulse".to_string());
        let mut meta = HashMap::new();
        meta.insert(
            "overdrive".to_string(),
            ("Overdrive Pulse".to_string(), "SPT".to_string()),
        );

        let t = track_from_path(root, &ogg, &cat, &meta);
        // artifacts are named by base, but the CLI is driven by the catalogue id
        assert_eq!(t.base, "overdrive_pulse");
        assert_eq!(t.id, "overdrive");
        assert_eq!(t.title, "Overdrive Pulse");
        assert_eq!(t.artist, "SPT");
        assert!(t.registered);
    }

    #[test]
    fn native_targets_detected_only_for_native_difficulties() {
        let f = fixture("native");
        let root = &f.0;
        // `hard` is NOT a native difficulty, so it must not register as native output.
        write(&root.join("build/analysis/song.hard.qa.json"), "{}");
        assert!(emitted_targets(root, "song").is_empty());
        write(&root.join("build/analysis/song.standard.qa.json"), "{}");
        assert_eq!(emitted_targets(root, "song"), vec!["native".to_string()]);
    }

    #[test]
    fn saberforge_is_hidden_end_to_end() {
        assert!(!target_enabled("saberforge"), "Beat Saber must stay hidden");
        assert!(target_enabled("stepforge"));
        assert!(target_enabled("native"));

        // Even with an emitted Beat Saber song folder present, it must not
        // surface as available output anywhere in the UI.
        let f = fixture("hidden");
        let root = &f.0;
        write(&root.join("assets/tracks/song.ogg"), "x");
        write(
            &root.join("build/saberforge/song/report.json"),
            r#"{"charts":{"expert":{}}}"#,
        );
        assert!(emitted_targets(root, "song").is_empty());

        let t = track_from_path(
            root,
            &root.join("assets/tracks/song.ogg"),
            &HashMap::new(),
            &HashMap::new(),
        );
        assert!(t.targets.is_empty());
        assert_eq!(t.status, "draft"); // not "charted" — that output doesn't count
    }

    #[test]
    fn difficulty_sets_match_engine() {
        // config.DIFFICULTIES — argparse restricts `chart --difficulty` to these.
        assert_eq!(NATIVE_DIFFS, ["casual", "standard", "overdrive"]);
        assert_eq!(
            SABERFORGE_DIFFS,
            ["easy", "normal", "hard", "expert", "expertplus"]
        );
        assert!(STEPFORGE_DIFFS.contains(&"challenge"));
        // the Generate screen starts with the whole ladder selected
        assert_eq!(default_difficulties_for("stepforge".into()), difficulties_for("stepforge".into()));
        assert_eq!(default_difficulties_for("stepforge".into()).len(), 5);
    }

    fn diffs(d: &[&str]) -> Vec<String> {
        d.iter().map(|s| s.to_string()).collect()
    }

    /// The whole argv, as one string, for readable assertions.
    fn line(args: &[String]) -> String {
        args.join(" ")
    }

    /// The value that follows `flag`, if the flag is present.
    fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .map(String::as_str)
    }

    /// The contract with `beatforge stepforge`: every engine is named
    /// explicitly, in the position the CLI documents.
    #[test]
    fn stepforge_argv_names_the_engine() {
        let d = diffs(&["easy", "medium", "hard"]);
        for engine in ["neural", "llm", "deterministic", "auto"] {
            let args = stepforge_args(&StepforgeRun {
                track_id: "fm2_lucky_lucky",
                difficulties: &d,
                engine: Some(engine),
                ..Default::default()
            })
            .unwrap();
            assert_eq!(
                line(&args),
                format!(
                    "stepforge --track fm2_lucky_lucky --difficulties easy,medium,hard \
                     --engine {engine} --backend local"
                )
            );
        }
    }

    #[test]
    fn an_unknown_engine_is_rejected_before_anything_is_spawned() {
        let d = diffs(&["easy"]);
        for bad in ["neurall", "NEURAL", "--deterministic", "gemini"] {
            let err = stepforge_args(&StepforgeRun {
                track_id: "t",
                difficulties: &d,
                engine: Some(bad),
                ..Default::default()
            })
            .unwrap_err();
            assert!(err.contains("not a chart engine"), "{bad}: {err}");
        }
    }

    /// A caller from before `--engine` sends only `deterministic`. It must get
    /// the run it always got: the DSP path when the switch is on, the LLM
    /// designer when it is off — never `auto`, which would move it onto the
    /// neural model the day the weights are installed.
    #[test]
    fn the_legacy_deterministic_switch_still_picks_the_engine() {
        let d = diffs(&["hard"]);
        let run = |engine: Option<&'static str>, deterministic: bool| {
            stepforge_args(&StepforgeRun {
                track_id: "t",
                difficulties: &d,
                engine,
                deterministic,
                ..Default::default()
            })
            .unwrap()
        };
        assert_eq!(flag(&run(None, true), "--engine"), Some("deterministic"));
        // No engine named: the onboard model, never the LLM designer.
        assert_eq!(flag(&run(None, false), "--engine"), Some("neural"));
        // A blank engine is the same as none (an unset setting reaches us as "").
        assert_eq!(flag(&run(Some("  "), true), "--engine"), Some("deterministic"));
        // An explicit engine wins over the old switch…
        let neural = run(Some("neural"), true);
        assert_eq!(flag(&neural, "--engine"), Some("neural"));
        assert!(!neural.contains(&"--deterministic".to_string()));
        // …except under `auto`, where the switch still chooses the fallback.
        let auto = run(Some("auto"), true);
        assert_eq!(flag(&auto, "--engine"), Some("auto"));
        assert!(auto.contains(&"--deterministic".to_string()));
        assert!(!run(Some("auto"), false).contains(&"--deterministic".to_string()));
    }

    #[test]
    fn neural_style_options_reach_the_cli() {
        let d = diffs(&["hard", "challenge"]);
        let args = stepforge_args(&StepforgeRun {
            track_id: "overdrive",
            difficulties: &d,
            engine: Some("neural"),
            style_preset: Some("itg_stamina"),
            style_json: Some(r#"{ "jump_share": 0.12, "nps": 6.5 }"#),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(
            line(&args),
            "stepforge --track overdrive --difficulties hard,challenge --engine neural \
             --style-preset itg_stamina --style-json {\"jump_share\":0.12,\"nps\":6.5} \
             --backend local"
        );
        // One argv element, however the JSON was spaced: there is no shell here.
        let style: Value = serde_json::from_str(flag(&args, "--style-json").unwrap()).unwrap();
        assert_eq!(style["jump_share"], 0.12);
        assert_eq!(style["nps"], 6.5);
    }

    /// Nothing set means nothing sent — an absent flag is how "let the model
    /// decide" is spelled. A blank preset and an empty object are both "nothing".
    #[test]
    fn unset_style_options_are_omitted() {
        let d = diffs(&["hard"]);
        let args = stepforge_args(&StepforgeRun {
            track_id: "t",
            difficulties: &d,
            engine: Some("neural"),
            style_preset: Some(""),
            style_json: Some("{}"),
            ..Default::default()
        })
        .unwrap();
        assert!(flag(&args, "--style-preset").is_none());
        assert!(flag(&args, "--style-json").is_none());
    }

    /// The style options belong to the neural model. They are still validated
    /// for the other engines, but never passed to them.
    #[test]
    fn style_options_are_only_sent_to_an_engine_that_uses_them() {
        let d = diffs(&["hard"]);
        let run = |engine: &'static str| {
            stepforge_args(&StepforgeRun {
                track_id: "t",
                difficulties: &d,
                engine: Some(engine),
                style_preset: Some("jumpstream"),
                style_json: Some(r#"{"jump_share":0.3}"#),
                ..Default::default()
            })
            .unwrap()
        };
        for engine in ["llm", "deterministic"] {
            let args = run(engine);
            assert!(flag(&args, "--style-preset").is_none(), "{engine}");
            assert!(flag(&args, "--style-json").is_none(), "{engine}");
        }
        // `auto` may resolve to neural, so it gets them.
        assert_eq!(flag(&run("auto"), "--style-preset"), Some("jumpstream"));
        assert!(flag(&run("auto"), "--style-json").is_some());
    }

    /// The payload is checked here because the alternative is a traceback from
    /// the middle of a run. Unknown keys, non-numbers and non-objects all stop
    /// before a process exists.
    #[test]
    fn style_json_is_validated() {
        let ok = normalize_style_json(Some(r#"{"mine_share":0,"stream_share":0.6}"#)).unwrap();
        assert_eq!(ok.as_deref(), Some(r#"{"mine_share":0,"stream_share":0.6}"#));
        assert_eq!(normalize_style_json(None).unwrap(), None);
        assert_eq!(normalize_style_json(Some("  ")).unwrap(), None);
        assert_eq!(normalize_style_json(Some("{}")).unwrap(), None);

        let unknown = normalize_style_json(Some(r#"{"jump_share":0.1,"swagger":1}"#)).unwrap_err();
        assert!(unknown.contains("'swagger' is not a style key"), "{unknown}");
        // `meter` and `has_stems` are conditioning inputs, but not user sliders.
        assert!(normalize_style_json(Some(r#"{"meter_norm":0.5}"#)).is_err());

        for non_numeric in [
            r#"{"jump_share":"0.1"}"#,
            r#"{"jump_share":null}"#,
            r#"{"jump_share":true}"#,
            r#"{"jump_share":[0.1]}"#,
            r#"{"jump_share":{"v":0.1}}"#,
        ] {
            let err = normalize_style_json(Some(non_numeric)).unwrap_err();
            assert!(err.contains("must be a number"), "{non_numeric}: {err}");
        }
        for non_object in ["[]", "0.5", r#""jump_share""#, "null", r#"[{"jump_share":0.1}]"#] {
            let err = normalize_style_json(Some(non_object)).unwrap_err();
            assert!(err.contains("must be a JSON object"), "{non_object}: {err}");
        }
        for garbage in ["{jump_share:0.1}", "{", "jump_share=0.1"] {
            let err = normalize_style_json(Some(garbage)).unwrap_err();
            assert!(err.contains("not valid JSON"), "{garbage}: {err}");
        }
    }

    /// A bad style payload fails the run request itself, for either builder.
    #[test]
    fn a_bad_style_payload_fails_the_request() {
        let d = diffs(&["hard"]);
        assert!(stepforge_args(&StepforgeRun {
            track_id: "t",
            difficulties: &d,
            engine: Some("neural"),
            style_json: Some(r#"{"swagger":1}"#),
            ..Default::default()
        })
        .is_err());
        assert!(stepforge_args(&StepforgeRun {
            track_id: "t",
            difficulties: &d,
            engine: Some("neural"),
            style_preset: Some("--model-dir"),
            ..Default::default()
        })
        .is_err());
    }

    /// The keys the app validates against are the engine's `style_fields`
    /// (spec §5, conditioning indices 1..8).
    #[test]
    fn style_keys_match_the_engine_contract() {
        assert_eq!(
            NEURAL_STYLE_KEYS,
            [
                "nps",
                "stream_share",
                "jump_share",
                "hold_share",
                "crossover_share",
                "jack_share",
                "footswitch_share",
                "mine_share"
            ]
        );
        assert_eq!(CHART_ENGINES, ["neural", "llm", "deterministic", "auto"]);
    }

    /// The probe is read as a statement about the CLI, not about the weights:
    /// any JSON object back is a current CLI — installed or not.
    #[test]
    fn the_probe_decides_which_cli_is_installed() {
        let installed = Ok(json!({"installed": true, "model_dir": "/m", "error": null}));
        assert_eq!(cli_support(&installed), CliSupport::Current);

        let not_installed = Ok(json!({
            "installed": false, "onnxruntime": false,
            "error": "no model in /m (model_meta.json is missing)"
        }));
        assert_eq!(
            cli_support(&not_installed),
            CliSupport::Current,
            "no weights is not an old engine"
        );

        // What `run_check_args` returns when argparse rejects the subcommand.
        let unknown: Result<Value, String> = Err(
            "The engine gave no answer to `neural-status`. It exited with code 2.\n\
             beatforge: error: argument cmd: invalid choice: 'neural-status'"
                .into(),
        );
        assert_eq!(cli_support(&unknown), CliSupport::Legacy);
        // An engine that did not START is not an old engine. Each of these was
        // reported as "the installed engine is too old for the neural model".
        for failure in [
            "could not run the engine (neural-status): No such file or directory (os error 2)",
            "The engine gave no answer to `neural-status`. It crashed (0xC0000135, a DLL it needs was not found).\n",
            "The engine gave no answer to `neural-status`. It exited with code 1.\n\
             /app/python/bin/python3: No module named beatforge",
            "The engine gave no answer to `neural-status`. It exited with code 1.\n\
             ModuleNotFoundError: No module named 'numpy'",
        ] {
            let probe: Result<Value, String> = Err(failure.into());
            assert_eq!(cli_support(&probe), CliSupport::Current, "{failure}");
            let status = probe_failure(failure);
            assert_eq!(status["legacy"], false, "{failure}");
            assert_eq!(status["error"], failure, "the real reason reaches the UI");
            assert_eq!(status["installed"], false);
        }
        assert_eq!(probe_failure(unknown.as_ref().unwrap_err())["legacy"], true);
        // A JSON line that is not the status object is a broken answer, not an
        // old engine.
        assert_eq!(cli_support(&Ok(json!([]))), CliSupport::Current);
        assert_eq!(cli_support(&Ok(Value::Null)), CliSupport::Current);
    }

    /// An engine from before `--engine` gets exactly the argv it always got —
    /// its argparse would reject the new flag and fail every run, including the
    /// LLM and deterministic ones that have nothing to do with the neural model.
    #[test]
    fn a_legacy_cli_gets_the_pre_neural_argv() {
        let d = diffs(&["easy", "hard"]);
        let run = |engine: Option<&'static str>, deterministic: bool, cli: CliSupport| {
            stepforge_args(&StepforgeRun {
                track_id: "neon",
                difficulties: &d,
                engine,
                deterministic,
                // Sent by a caller that does not know better: must be dropped.
                style_preset: Some("jumpstream"),
                style_json: Some(r#"{"jump_share":0.3}"#),
                cli,
                ..Default::default()
            })
        };
        let legacy = CliSupport::Legacy;
        assert_eq!(
            line(&run(Some("llm"), false, legacy).unwrap()),
            "stepforge --track neon --difficulties easy,hard --backend local"
        );
        assert_eq!(
            line(&run(Some("deterministic"), false, legacy).unwrap()),
            "stepforge --track neon --difficulties easy,hard --deterministic --backend local"
        );
        // The old switch alone (headless `--deterministic`, no `--engine`).
        assert_eq!(
            line(&run(None, true, legacy).unwrap()),
            "stepforge --track neon --difficulties easy,hard --deterministic --backend local"
        );
        // No engine named means the onboard model, which an engine this old
        // cannot run: a clear error, not a silent fall back to the LLM.
        assert!(run(None, false, legacy).is_err());
        // `auto` has no neural model to resolve to there: its fallback applies.
        assert_eq!(
            line(&run(Some("auto"), true, legacy).unwrap()),
            "stepforge --track neon --difficulties easy,hard --deterministic --backend local"
        );
        assert_eq!(
            line(&run(Some("auto"), false, legacy).unwrap()),
            "stepforge --track neon --difficulties easy,hard --backend local"
        );
        for engine in ["llm", "deterministic", "auto"] {
            let args = run(Some(engine), true, legacy).unwrap();
            for new_flag in ["--engine", "--style-preset", "--style-json"] {
                assert!(!args.contains(&new_flag.to_string()), "{engine}: {new_flag}");
            }
        }

        // Neural cannot run there, and says why instead of spawning a failure.
        let err = run(Some("neural"), false, legacy).unwrap_err();
        assert!(err.contains("too old for the neural model"), "{err}");

        // The same requests to a current CLI name the engine, as always.
        assert_eq!(
            line(&run(Some("llm"), false, CliSupport::Current).unwrap()),
            "stepforge --track neon --difficulties easy,hard --engine llm --backend local"
        );
        assert_eq!(
            flag(&run(Some("neural"), false, CliSupport::Current).unwrap(), "--style-preset"),
            Some("jumpstream")
        );
    }

    /// The remembered answer is dropped when the engine being driven may have
    /// changed, and only then — every slider on the Generate screen saves.
    #[test]
    fn the_cli_answer_is_forgotten_only_when_the_engine_may_have_changed() {
        let base = Settings {
            engine_root: "/ws".into(),
            python_path: "/venv/bin/python3".into(),
            ..Default::default()
        };
        let mut sliders = base.clone();
        sliders.chart_engine = "neural".into();
        sliders.neural_style.insert("jump_share".into(), 0.2);
        sliders.llm_backend = "argon".into();
        assert!(!cli_identity_changed(&base, &sliders));

        let mut moved = base.clone();
        moved.engine_root = "/other/checkout".into();
        assert!(cli_identity_changed(&base, &moved));
        let mut python = base.clone();
        python.python_path = "python3.12".into();
        assert!(cli_identity_changed(&base, &python));
    }

    /// The GUI request carries the same decision through to the builder; the
    /// native target does not depend on it at all.
    #[test]
    fn generate_requests_follow_the_cli_generation() {
        let d = diffs(&["hard"]);
        let legacy = generate_args(&GenerateRequest {
            target: "stepforge",
            track_id: "neon",
            difficulties: &d,
            deterministic: true,
            engine: Some("deterministic"),
            cli: CliSupport::Legacy,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(
            line(&legacy),
            "stepforge --track neon --difficulties hard --deterministic --backend local"
        );
        assert!(generate_args(&GenerateRequest {
            target: "stepforge",
            track_id: "neon",
            difficulties: &d,
            engine: Some("neural"),
            cli: CliSupport::Legacy,
            ..Default::default()
        })
        .is_err());

        let native = diffs(&["standard"]);
        let native_args = |cli| {
            generate_args(&GenerateRequest {
                target: "native",
                track_id: "neon",
                difficulties: &native,
                cli,
                ..Default::default()
            })
            .unwrap()
        };
        assert_eq!(native_args(CliSupport::Legacy), native_args(CliSupport::Current));
    }

    /// The native target has no engine choice: its argv is what it was before
    /// the neural engine existed, whatever the request carries.
    #[test]
    fn the_native_target_is_unaffected_by_the_engine_choice() {
        let d = diffs(&["standard"]);
        let plain = generate_args(&GenerateRequest {
            target: "native",
            track_id: "neon",
            difficulties: &d,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(line(&plain), "chart --track neon --difficulty standard --backend local");

        let with_neural_opts = generate_args(&GenerateRequest {
            target: "native",
            track_id: "neon",
            difficulties: &d,
            deterministic: true,
            engine: Some("neural"),
            style_preset: Some("jumpstream"),
            style_json: Some(r#"{"jump_share":0.3}"#),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(with_neural_opts, plain);
    }

    /// The GUI request goes through the same stepforge builder as headless, and
    /// keeps the checks it always made before spawning.
    #[test]
    fn generate_requests_build_the_stepforge_argv() {
        let d = diffs(&["easy", "hard"]);
        let args = generate_args(&GenerateRequest {
            target: "stepforge",
            track_id: "neon",
            difficulties: &d,
            engine: Some("neural"),
            style_preset: Some("casual_flow"),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(
            line(&args),
            "stepforge --track neon --difficulties easy,hard --engine neural \
             --style-preset casual_flow --backend local"
        );

        // A pre-neural frontend: only the old switch.
        let legacy = generate_args(&GenerateRequest {
            target: "stepforge",
            track_id: "neon",
            difficulties: &d,
            deterministic: true,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(
            line(&legacy),
            "stepforge --track neon --difficulties easy,hard --engine deterministic --backend local"
        );

        let bad_diff = diffs(&["standard"]);
        assert!(generate_args(&GenerateRequest {
            target: "stepforge",
            track_id: "neon",
            difficulties: &bad_diff,
            ..Default::default()
        })
        .unwrap_err()
        .contains("not a stepforge difficulty"));
        assert!(generate_args(&GenerateRequest {
            target: "stepforge",
            track_id: "neon",
            difficulties: &[],
            ..Default::default()
        })
        .is_err());
        assert!(generate_args(&GenerateRequest {
            target: "saberforge",
            track_id: "neon",
            difficulties: &d,
            ..Default::default()
        })
        .unwrap_err()
        .contains("not supported"));
    }

    /// The contract with `beatforge stepforge-inpaint`: bars are `START:END`,
    /// 0-based with END exclusive, and the seed is optional.
    #[test]
    fn inpaint_argv_matches_the_cli() {
        let bare = inpaint_args("overdrive", "hard", 16, 24, None, &RangeEdit::default()).unwrap();
        assert_eq!(
            line(&bare),
            "stepforge-inpaint --track overdrive --difficulty hard --bars 16:24"
        );
        let seeded = inpaint_args("overdrive", "challenge", 0, 1, Some(42), &RangeEdit::default()).unwrap();
        assert_eq!(
            line(&seeded),
            "stepforge-inpaint --track overdrive --difficulty challenge --bars 0:1 --seed 42"
        );
        // Seed 0 is a seed, not "no seed".
        let zero = inpaint_args("t", "easy", 2, 3, Some(0), &RangeEdit::default()).unwrap();
        assert_eq!(flag(&zero, "--seed"), Some("0"));
    }

    /// A re-roll never names a style: the CLI then uses the preset and sliders
    /// recorded in report.json when the chart was generated, so the new section
    /// matches the chart around it.
    #[test]
    fn inpaint_leaves_the_style_to_the_chart() {
        for args in [
            inpaint_args("overdrive", "hard", 16, 24, None, &RangeEdit::default()).unwrap(),
            inpaint_args("overdrive", "hard", 16, 24, Some(7), &RangeEdit::default()).unwrap(),
        ] {
            assert!(!args.iter().any(|a| a.starts_with("--style")), "{args:?}");
        }
    }

    /// The contract with `--options-json`: only the engine's own option names,
    /// each of a type and range it accepts, re-serialized.
    #[test]
    fn options_json_is_validated() {
        let ok = normalize_options_json(Some(
            r#"{ "max_subdivision": 8, "stream": true, "stream_coverage": 0.8,
                 "min_break_bars": 4, "crossovers": false, "density": 1.2 }"#,
        ))
        .unwrap()
        .unwrap();
        let v: Value = serde_json::from_str(&ok).unwrap();
        assert_eq!(v["max_subdivision"], 8);
        assert_eq!(v["stream"], true);
        assert_eq!(v["crossovers"], false);
        assert_eq!(normalize_options_json(None).unwrap(), None);
        assert_eq!(normalize_options_json(Some(" ")).unwrap(), None);
        assert_eq!(normalize_options_json(Some("{}")).unwrap(), None);
        for bad in [
            r#"{"max_subdivision": 12}"#,
            r#"{"max_subdivision": "8"}"#,
            r#"{"stream": 1}"#,
            r#"{"stream_coverage": 0}"#,
            r#"{"stream_coverage": 1.5}"#,
            r#"{"min_break_bars": 0}"#,
            r#"{"min_break_bars": 2.5}"#,
            r#"{"density": 9}"#,
            r#"{"crossovers": "no"}"#,
        ] {
            let err = normalize_options_json(Some(bad)).unwrap_err();
            assert!(err.contains("cannot be"), "{bad}: {err}");
        }
        let unknown = normalize_options_json(Some(r#"{"streem": true}"#)).unwrap_err();
        assert!(unknown.contains("'streem'") && unknown.contains("max_subdivision"), "{unknown}");
        assert!(normalize_options_json(Some("[1]")).unwrap_err().contains("JSON object"));
        assert!(normalize_options_json(Some("{")).unwrap_err().contains("not valid JSON"));
    }

    #[test]
    fn stepforge_argv_carries_decoder_options_to_the_neural_engine_only() {
        let diffs = vec!["hard".to_string()];
        let run = |engine: &'static str, cli: CliSupport| {
            stepforge_args(&StepforgeRun {
                track_id: "overdrive",
                difficulties: &diffs,
                engine: Some(engine),
                options_json: Some(r#"{"stream":true,"max_subdivision":8}"#),
                cli,
                ..Default::default()
            })
        };
        let neural = run("neural", CliSupport::Current).unwrap();
        let sent: Value = serde_json::from_str(flag(&neural, "--options-json").unwrap()).unwrap();
        assert_eq!(sent, json!({"stream": true, "max_subdivision": 8}));
        assert!(flag(&run("deterministic", CliSupport::Current).unwrap(), "--options-json").is_none());
        assert!(flag(&run("llm", CliSupport::Legacy).unwrap(), "--options-json").is_none());
        // validated for every engine, as the style is
        let bad = stepforge_args(&StepforgeRun {
            track_id: "overdrive",
            difficulties: &diffs,
            engine: Some("deterministic"),
            options_json: Some(r#"{"swagger":1}"#),
            ..Default::default()
        });
        assert!(bad.unwrap_err().contains("'swagger'"));
    }

    /// The polish stage is asked for with its own flags, whichever engine
    /// charts the song: after the engine's flags, before `--force` and
    /// `--backend`.
    #[test]
    fn polish_is_sent_as_flags_to_a_current_cli() {
        let d = diffs(&["easy", "hard"]);
        let args = stepforge_args(&StepforgeRun {
            track_id: "neon",
            difficulties: &d,
            engine: Some("deterministic"),
            polish: true,
            polish_profile: Some("itg_tech"),
            polish_stems: Some("demucs"),
            polish_notes: Some("basic_pitch"),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(
            line(&args),
            "stepforge --track neon --difficulties easy,hard --engine deterministic \
             --polish --polish-profile itg_tech --polish-stems demucs \
             --polish-notes basic_pitch --backend local"
        );

        let neural = stepforge_args(&StepforgeRun {
            track_id: "neon",
            difficulties: &d,
            engine: Some("neural"),
            style_preset: Some("casual_flow"),
            reanalyze: true,
            polish: true,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(
            line(&neural),
            "stepforge --track neon --difficulties easy,hard --engine neural \
             --style-preset casual_flow --polish --polish-profile sm_casual \
             --polish-stems off --polish-notes off --force --backend local"
        );
    }

    /// Off is the default, and off sends nothing: not the flag, and not the
    /// choices saved beside it, which are not even looked at.
    #[test]
    fn polish_off_sends_no_polish_flags() {
        let d = diffs(&["easy", "hard"]);
        let args = stepforge_args(&StepforgeRun {
            track_id: "neon",
            difficulties: &d,
            engine: Some("llm"),
            polish: false,
            polish_profile: Some("not_a_profile"),
            polish_stems: Some("demucs"),
            polish_notes: Some("basic_pitch"),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(
            line(&args),
            "stepforge --track neon --difficulties easy,hard --engine llm --backend local"
        );
    }

    /// A choice that was never made (None, or the "" an unset setting is saved
    /// as) is the default; anything else has to be one the engine accepts.
    #[test]
    fn polish_choices_are_checked_before_anything_is_spawned() {
        let d = diffs(&["hard"]);
        let run = |profile: Option<&'static str>,
                   stems: Option<&'static str>,
                   notes: Option<&'static str>| {
            stepforge_args(&StepforgeRun {
                track_id: "neon",
                difficulties: &d,
                engine: Some("deterministic"),
                polish: true,
                polish_profile: profile,
                polish_stems: stems,
                polish_notes: notes,
                ..Default::default()
            })
        };
        for blank in [None, Some(""), Some("  ")] {
            let args = run(blank, blank, blank).unwrap();
            assert!(args.contains(&"--polish".to_string()));
            assert_eq!(flag(&args, "--polish-profile"), Some("sm_casual"));
            assert_eq!(flag(&args, "--polish-stems"), Some("off"));
            assert_eq!(flag(&args, "--polish-notes"), Some("off"));
        }
        for profile in POLISH_PROFILES {
            let args = run(Some(profile), None, None).unwrap();
            assert_eq!(flag(&args, "--polish-profile"), Some(profile));
        }
        let padded = run(Some(" ddr "), Some(" demucs "), None).unwrap();
        assert_eq!(flag(&padded, "--polish-profile"), Some("ddr"));
        assert_eq!(flag(&padded, "--polish-stems"), Some("demucs"));

        for (profile, stems, notes, what) in [
            (Some("itg"), None, None, "profile"),
            (Some("SM_CASUAL"), None, None, "profile"),
            (Some("--set"), None, None, "profile"),
            (None, Some("spleeter"), None, "stems backend"),
            (None, Some("basic_pitch"), None, "stems backend"),
            (None, None, Some("demucs"), "notes backend"),
        ] {
            let err = run(profile, stems, notes).unwrap_err();
            assert!(err.contains(&format!("is not a polish {what}")), "{err}");
        }
    }

    /// An engine from before `--engine` has no `--polish` either, and is never
    /// sent one: the song is charted unpolished rather than not at all. The
    /// request is checked all the same.
    #[test]
    fn a_legacy_cli_is_never_sent_polish_flags() {
        let d = diffs(&["easy", "hard"]);
        let run = |profile: &'static str| {
            stepforge_args(&StepforgeRun {
                track_id: "neon",
                difficulties: &d,
                engine: Some("deterministic"),
                polish: true,
                polish_profile: Some(profile),
                polish_stems: Some("demucs"),
                cli: CliSupport::Legacy,
                ..Default::default()
            })
        };
        assert_eq!(
            line(&run("ddr").unwrap()),
            "stepforge --track neon --difficulties easy,hard --deterministic --backend local"
        );
        assert!(run("nope").unwrap_err().contains("is not a polish profile"));
    }

    /// The GUI request carries the polish choice into the stepforge argv, and
    /// into no other target's.
    #[test]
    fn generate_requests_carry_the_polish_choice() {
        let d = diffs(&["hard"]);
        let args = generate_args(&GenerateRequest {
            target: "stepforge",
            track_id: "neon",
            difficulties: &d,
            engine: Some("neural"),
            polish: true,
            polish_profile: Some("keyboard"),
            polish_stems: Some("demucs"),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(
            line(&args),
            "stepforge --track neon --difficulties hard --engine neural --polish \
             --polish-profile keyboard --polish-stems demucs --polish-notes off --backend local"
        );
        assert!(generate_args(&GenerateRequest {
            target: "stepforge",
            track_id: "neon",
            difficulties: &d,
            polish: true,
            polish_notes: Some("crepe"),
            ..Default::default()
        })
        .unwrap_err()
        .contains("is not a polish notes backend"));

        let native = diffs(&["standard"]);
        let chart = generate_args(&GenerateRequest {
            target: "native",
            track_id: "neon",
            difficulties: &native,
            polish: true,
            polish_profile: Some("ddr"),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(line(&chart), "chart --track neon --difficulty standard --backend local");
    }

    /// The lists here are the engine's own argparse choices (`polish_stage.py`):
    /// a value one side accepts and the other does not fails every polished run.
    #[test]
    fn polish_choices_match_the_engine() {
        fn tuple(items: &[&str]) -> String {
            let quoted: Vec<String> = items.iter().map(|s| format!("\"{s}\"")).collect();
            format!("({})", quoted.join(", "))
        }
        let src = std::fs::read_to_string(repo().join("tools/beatforge/polish_stage.py")).unwrap();
        for (name, choices) in [
            ("PROFILES", tuple(&POLISH_PROFILES)),
            ("STEMS", tuple(&POLISH_STEMS)),
            ("NOTES", tuple(&POLISH_NOTES)),
        ] {
            assert!(src.contains(&format!("{name} = {choices}")), "{name} = {choices}");
        }
    }

    /// A named model is sent as `--chart-model`. Flow v1.9 polishes without
    /// being told to twice (`--polish` is the flag for when NO model is named);
    /// Flow v1.6 sends its name and nothing about the polisher.
    #[test]
    fn the_chart_model_is_sent_and_decides_the_polish() {
        let d = diffs(&["easy", "hard"]);
        let run = |model: Option<&'static str>, polish: bool| {
            stepforge_args(&StepforgeRun {
                track_id: "neon",
                difficulties: &d,
                engine: Some("neural"),
                style_preset: Some("casual_flow"),
                chart_model: model,
                polish,
                polish_profile: Some("ddr"),
                ..Default::default()
            })
        };
        for polish in [false, true] {
            assert_eq!(
                line(&run(Some("flow-v1.9"), polish).unwrap()),
                "stepforge --track neon --difficulties easy,hard --engine neural \
                 --style-preset casual_flow --chart-model flow-v1.9 --polish-profile ddr \
                 --polish-stems off --polish-notes off --backend local"
            );
        }
        assert_eq!(
            line(&run(Some("flow-v1.6"), false).unwrap()),
            "stepforge --track neon --difficulties easy,hard --engine neural \
             --style-preset casual_flow --chart-model flow-v1.6 --backend local"
        );
        // Classic is never polished: asking for both is a mistake, said before
        // anything is spawned rather than by the engine's argparse.
        let both = run(Some("flow-v1.6"), true).unwrap_err();
        assert!(both.contains("flow-v1.6") && both.contains("never polished"), "{both}");
        // no model named (None, or the "" of an unset setting): as before
        for blank in [None, Some(""), Some("  ")] {
            assert!(flag(&run(blank, false).unwrap(), "--chart-model").is_none());
            let polished = run(blank, true).unwrap();
            assert!(flag(&polished, "--chart-model").is_none());
            assert!(polished.contains(&"--polish".to_string()));
        }
        assert_eq!(flag(&run(Some(" flow-v1.9 "), false).unwrap(), "--chart-model"), Some("flow-v1.9"));
        for bad in ["flow-v2", "v1.9", "FLOW-V1.9", "--polish"] {
            let err = run(Some(bad), false).unwrap_err();
            assert!(err.contains("is not a chart model"), "{err}");
        }
        // Flow v1.9's polish choices are checked like any other polish
        let err = stepforge_args(&StepforgeRun {
            track_id: "neon",
            difficulties: &d,
            engine: Some("neural"),
            chart_model: Some("flow-v1.9"),
            polish_profile: Some("casual"),
            ..Default::default()
        })
        .unwrap_err();
        assert!(err.contains("is not a polish profile"), "{err}");
    }

    /// An engine from before `--engine` has no `--chart-model`: it charts the
    /// song as it always did. The GUI request carries the model like the rest.
    #[test]
    fn the_chart_model_reaches_a_current_cli_only_and_only_stepforge() {
        let d = diffs(&["hard"]);
        let legacy = stepforge_args(&StepforgeRun {
            track_id: "neon",
            difficulties: &d,
            engine: Some("deterministic"),
            chart_model: Some("flow-v1.9"),
            cli: CliSupport::Legacy,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(
            line(&legacy),
            "stepforge --track neon --difficulties hard --deterministic --backend local"
        );
        let gui = generate_args(&GenerateRequest {
            target: "stepforge",
            track_id: "neon",
            difficulties: &d,
            engine: Some("neural"),
            chart_model: Some("flow-v1.9"),
            polish: true,
            polish_profile: Some("keyboard"),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(
            line(&gui),
            "stepforge --track neon --difficulties hard --engine neural --chart-model flow-v1.9 \
             --polish-profile keyboard --polish-stems off --polish-notes off --backend local"
        );
        let native = diffs(&["standard"]);
        let chart = generate_args(&GenerateRequest {
            target: "native",
            track_id: "neon",
            difficulties: &native,
            chart_model: Some("flow-v1.9"),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(line(&chart), "chart --track neon --difficulty standard --backend local");
    }

    /// The models here are the engine's own (`chart_model.py`), the app's
    /// default first, and the polished one is the one the engine polishes.
    #[test]
    fn chart_models_match_the_engine() {
        let src = std::fs::read_to_string(repo().join("tools/beatforge/chart_model.py")).unwrap();
        assert!(src.contains(r#"FLOW_V19 = ChartModel("flow-v1.9", "StepForge Flow v1.9", True)"#));
        assert!(src.contains(r#"FLOW_V16 = ChartModel("flow-v1.6", "StepForge Flow v1.6", False)"#));
        assert!(src.contains("CHART_MODELS = {m.id: m for m in (FLOW_V19, FLOW_V16)}"));
        assert_eq!(CHART_MODELS, ["flow-v1.9", "flow-v1.6"]);
        assert_eq!(POLISHED_MODEL, "flow-v1.9");
        // and the frontend offers the same two, in the same order
        let ui = std::fs::read_to_string(repo().join("desktop/src/lib/polish.ts")).unwrap();
        let (a, b) = (ui.find(r#"key: "flow-v1.9""#).unwrap(), ui.find(r#"key: "flow-v1.6""#).unwrap());
        assert!(a < b);
    }

    /// The Results screen is offered a polish report only while it describes
    /// the charts in the folder. An engine from before report.json was written
    /// again after the polish: the report has to be the newer of the two, and
    /// what the screen shows is then the chart before the polish.
    #[test]
    fn a_polish_report_from_an_older_engine_is_offered_only_while_it_is_current() {
        fn stamp(p: &Path, secs: u64) {
            std::fs::File::options()
                .write(true)
                .open(p)
                .unwrap()
                .set_modified(std::time::UNIX_EPOCH + Duration::from_secs(secs))
                .unwrap();
        }
        let f = fixture("polish");
        let dir = f.0.join("build/stepmania/song");
        let export = dir.join("report.json");
        let report = dir.join("polisher/report.html");
        let summary = dir.join("polisher/summary.json");
        let exported = json!({"charts": {"easy": {"notes": 40}, "hard": {"notes": 90}}});

        // Exported, never polished.
        write(&export, &exported.to_string());
        assert!(polish_summary(&dir, &exported, "easy").is_none());

        // Polished after the export: the report, and the edits per difficulty.
        write(&report, "<html></html>");
        write(
            &summary,
            r#"{"profile": "ddr", "polisher": "0.3.0", "charts": [
                {"slot": "easy", "status": "polished", "edits_accepted": 29, "score_after": 0.71},
                {"slot": "hard", "status": "unchanged", "edits_accepted": 0}]}"#,
        );
        stamp(&export, 1_700_000_000);
        stamp(&report, 1_700_000_010);
        let p = polish_summary(&dir, &exported, "easy").unwrap();
        assert_eq!(Path::new(p["report"].as_str().unwrap()), report.as_path());
        assert_eq!(p["profile"], json!("ddr"));
        assert_eq!(p["polisher"], json!("0.3.0"));
        assert_eq!(
            p["charts"],
            json!([
                {"slot": "easy", "status": "polished", "editsAccepted": 29},
                {"slot": "hard", "status": "unchanged", "editsAccepted": 0}
            ])
        );
        // the chart is the polished one; the numbers beside it are not
        assert_eq!(p["thisChart"], json!(true));
        assert_eq!(p["refreshed"], json!(false));

        // A summary that cannot be read: still the report, with nothing to count.
        write(&summary, "{");
        let bare = polish_summary(&dir, &exported, "easy").unwrap();
        assert_eq!(bare["profile"], Value::Null);
        assert_eq!(bare["charts"], json!([]));

        // Exported again since (without polish, or a section re-roll): the
        // report on disk is about charts that are gone.
        stamp(&export, 1_700_000_020);
        assert!(polish_summary(&dir, &exported, "easy").is_none());

        // Stopped between the polish and the second write of report.json
        // (Cancel is a kill): the engine had stamped the polished charts and
        // said so in the file, which makes it the newer of the two. Still
        // offered, and still not the numbers of the polished chart.
        let stopped = json!({"charts": {"easy": {"notes": 40}, "hard": {"notes": 90}},
                             "chart_model": {"asked": "flow-v1.9", "id": "flow-v1.9",
                                             "label": "StepForge Flow v1.9", "polished": true}});
        let p = polish_summary(&dir, &stopped, "easy").unwrap();
        assert_eq!(p["thisChart"], json!(true));
        assert_eq!(p["refreshed"], json!(false));
        // The model's own chart, stamped as such, with an old report beside it: not offered.
        let classic = json!({"charts": {"easy": {"notes": 40}},
                             "chart_model": {"asked": "flow-v1.6", "id": "flow-v1.6",
                                             "label": "StepForge Flow v1.6", "polished": false}});
        assert!(polish_summary(&dir, &classic, "easy").is_none());
    }

    /// A current engine writes report.json again from the polished charts and
    /// says so in it. The file is then the NEWER of the two, and what is
    /// offered is read from it: per chart, so a re-rolled chart drops out.
    #[test]
    fn a_gate_judged_by_the_profile_says_its_limit_and_why_it_failed() {
        // what the engine writes for a polished chart (tools/beatforge/bible_gates.py)
        let metrics = json!({
            "gates": {"onset_alignment": true, "hold_share": false, "flow_ceiling": true},
            "gate_rules": {
                "rulebook": "step_bible", "bible": "0.3.0", "polisher": "0.3.2",
                "profile": "sm_casual",
                "generator": {"hold_share": false, "flow_ceiling": false},
                "hold_share": {
                    "pass": false, "holds": 24, "arrows": 296, "per_100": 8.11, "limit": 8,
                    "rule": "at most 8 held notes per 100 arrows",
                    "why": ["24 held notes in 296 arrows: 8 per 100 allows 23"]
                },
                "flow_ceiling": {
                    "pass": true, "hard_faults": {},
                    "rule": "no step the profile forbids at this difficulty", "why": []
                }
            }
        });
        let gates = gates_from(&metrics);
        let gate = |name: &str| gates.iter().find(|g| g["name"] == name).unwrap().clone();
        assert_eq!(gate("hold_share")["pass"], false);
        assert_eq!(gate("hold_share")["rule"], "at most 8 held notes per 100 arrows");
        assert_eq!(
            gate("hold_share")["why"],
            json!(["24 held notes in 296 arrows: 8 per 100 allows 23"])
        );
        assert_eq!(gate("flow_ceiling")["pass"], true);
        assert_eq!(gate("flow_ceiling")["why"], json!([]));
        // a gate the profile has no say in is a name and a verdict, as it always was
        assert_eq!(gate("onset_alignment"), json!({"name": "onset_alignment", "pass": true}));
        assert_eq!(
            gate_rules_from(&metrics),
            Some(json!({"profile": "sm_casual", "bible": "0.3.0"}))
        );
    }

    #[test]
    fn the_gates_of_an_unpolished_chart_are_the_generators_own() {
        // Flow v1.6 — Classic, and any report from an engine before the profile gates
        let metrics = json!({"gates": {"hold_share": true, "flow_ceiling": false}});
        assert_eq!(
            gates_from(&metrics),
            vec![
                json!({"name": "flow_ceiling", "pass": false}),
                json!({"name": "hold_share", "pass": true}),
            ]
        );
        assert_eq!(gate_rules_from(&metrics), None);
        assert_eq!(gate_rules_from(&Value::Null), None);
        assert!(gates_from(&Value::Null).is_empty());
    }

    #[test]
    fn a_polish_report_is_read_from_the_refreshed_export() {
        fn stamp(p: &Path, secs: u64) {
            std::fs::File::options()
                .write(true)
                .open(p)
                .unwrap()
                .set_modified(std::time::UNIX_EPOCH + Duration::from_secs(secs))
                .unwrap();
        }
        let f = fixture("polish-refreshed");
        let dir = f.0.join("build/stepmania/song");
        let export = dir.join("report.json");
        let report = dir.join("polisher/report.html");
        let folder = json!({"polisher": "0.3.2", "profile": "sm_casual", "stems": "off",
                            "notes": "off", "sliders": [], "report": "polisher/report.html",
                            "base": "polisher/base"});
        let mut refreshed = json!({
            "polish": folder,
            "charts": {
                "easy": {"notes": 165, "polish": {"status": "polished", "edits_accepted": 9,
                                                  "base": {"notes": 166}}},
                "medium": {"notes": 221, "polish": {"status": "unchanged", "edits_accepted": 0}},
                "hard": {"notes": 293, "polish": {"status": "polished", "edits_accepted": 54,
                                                  "refreshed": false, "base": {"notes": 293}}},
            }
        });
        write(&report, "<html></html>");
        write(&export, &refreshed.to_string());
        stamp(&report, 1_700_000_010);
        stamp(&export, 1_700_000_012); // written after the polish, and still current

        let p = polish_summary(&dir, &refreshed, "easy").unwrap();
        assert_eq!(Path::new(p["report"].as_str().unwrap()), report.as_path());
        assert_eq!(p["profile"], json!("sm_casual"));
        assert_eq!(p["polisher"], json!("0.3.2"));
        let mut charts = p["charts"].as_array().unwrap().clone();
        charts.sort_by_key(|c| c["editsAccepted"].as_u64());
        assert_eq!(
            charts,
            vec![
                json!({"slot": "medium", "status": "unchanged", "editsAccepted": 0}),
                json!({"slot": "easy", "status": "polished", "editsAccepted": 9}),
                json!({"slot": "hard", "status": "polished", "editsAccepted": 54}),
            ]
        );
        assert_eq!((&p["thisChart"], &p["refreshed"]), (&json!(true), &json!(true)));
        // a chart the polisher left alone is described by its row as it was
        let unchanged = polish_summary(&dir, &refreshed, "medium").unwrap();
        assert_eq!(unchanged["refreshed"], json!(true));
        // a chart the engine could not re-read says so
        let stale = polish_summary(&dir, &refreshed, "hard").unwrap();
        assert_eq!((&stale["thisChart"], &stale["refreshed"]), (&json!(true), &json!(false)));

        // A section of Easy is re-rolled: its row is replaced, and its entry with it.
        refreshed["charts"]["easy"] = json!({"notes": 170});
        let rerolled = polish_summary(&dir, &refreshed, "easy").unwrap();
        assert_eq!((&rerolled["thisChart"], &rerolled["refreshed"]), (&json!(false), &json!(false)));
        assert_eq!(rerolled["charts"].as_array().unwrap().len(), 2);
        assert_eq!(polish_summary(&dir, &refreshed, "hard").unwrap()["thisChart"], json!(true));

        // Exported again without a polish: a new report.json, with no word of one.
        let again = json!({"charts": {"easy": {"notes": 166}}});
        stamp(&export, 1_700_000_030);
        assert!(polish_summary(&dir, &again, "easy").is_none());
        // ... and with the polisher's folder gone there is nothing to open.
        std::fs::remove_file(&report).unwrap();
        assert!(polish_summary(&dir, &refreshed, "hard").is_none());
    }

    /// Re-generating a range: `--regenerate` plus what was set for that range.
    #[test]
    fn range_regeneration_argv_matches_the_cli() {
        let edit = RangeEdit {
            regenerate: true,
            style_json: Some(r#"{"jump_share":0}"#),
            options_json: Some(r#"{"max_subdivision":8,"crossovers":false,"density":0.8}"#),
        };
        let args = inpaint_args("overdrive", "hard", 16, 24, Some(7), &edit).unwrap();
        assert_eq!(
            args[..10].join(" "),
            "stepforge-inpaint --track overdrive --difficulty hard --bars 16:24 --seed 7 --regenerate"
        );
        let style: Value = serde_json::from_str(flag(&args, "--style-json").unwrap()).unwrap();
        assert_eq!(style, json!({"jump_share": 0}));
        let opts: Value = serde_json::from_str(flag(&args, "--options-json").unwrap()).unwrap();
        assert_eq!(opts, json!({"max_subdivision": 8, "crossovers": false, "density": 0.8}));
        // nothing set: still a re-generation, with the chart's own style
        let bare = inpaint_args(
            "overdrive", "hard", 16, 24, None,
            &RangeEdit { regenerate: true, ..Default::default() },
        )
        .unwrap();
        assert_eq!(
            bare.join(" "),
            "stepforge-inpaint --track overdrive --difficulty hard --bars 16:24 --regenerate"
        );
    }

    /// A plain re-roll keeps the notes, so only "no crossovers" can apply to it.
    #[test]
    fn a_plain_reroll_refuses_settings_that_need_new_notes() {
        let only_cross = RangeEdit {
            options_json: Some(r#"{"crossovers":false}"#),
            ..Default::default()
        };
        let args = inpaint_args("t", "hard", 0, 4, None, &only_cross).unwrap();
        assert!(!args.contains(&"--regenerate".to_string()));
        assert_eq!(flag(&args, "--options-json"), Some(r#"{"crossovers":false}"#));
        for edit in [
            RangeEdit { options_json: Some(r#"{"max_subdivision":8}"#), ..Default::default() },
            RangeEdit { options_json: Some(r#"{"density":1.5}"#), ..Default::default() },
            RangeEdit { style_json: Some(r#"{"jump_share":0.1}"#), ..Default::default() },
        ] {
            let err = inpaint_args("t", "hard", 0, 4, None, &edit).unwrap_err();
            assert!(err.contains("re-generated"), "{err}");
        }
        let bad = RangeEdit { regenerate: true, options_json: Some(r#"{"x":1}"#), ..Default::default() };
        assert!(inpaint_args("t", "hard", 0, 4, None, &bad).is_err());
    }

    #[test]
    fn inpaint_rejects_requests_the_cli_could_not_run() {
        // An empty or backwards range.
        assert!(inpaint_args("t", "hard", 8, 8, None, &RangeEdit::default())
            .unwrap_err()
            .contains("end bar is exclusive"));
        assert!(inpaint_args("t", "hard", 9, 8, None, &RangeEdit::default()).is_err());
        // A difficulty from another target, and no track at all.
        assert!(inpaint_args("t", "expertplus", 0, 4, None, &RangeEdit::default())
            .unwrap_err()
            .contains("not a stepforge difficulty"));
        assert!(inpaint_args("  ", "hard", 0, 4, None, &RangeEdit::default()).is_err());
    }
}
