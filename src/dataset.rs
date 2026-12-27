//! Opt-in local voice dataset collection for NeMo fine-tuning.
//!
//! Each finished dictation is saved as a 16 kHz mono 16-bit PCM WAV plus one
//! NeMo-style JSON line, but only while
//! ~/.config/whisper-overlay/dataset-collect.enabled exists. The toggle file
//! is checked at write time, so voice-dataset-status pause|resume takes
//! effect without rebuilding or restarting whisper-overlay.
//!
//! Audio is copied (never taken) from the same 16 kHz i16 stream the lesson
//! clips use, parked under the flushed-utterance id, and written on a
//! background thread once the refined text is known, so neither the GTK UI nor
//! ydotool typing ever waits on disk.

use std::collections::VecDeque;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Sender};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

pub(crate) const SAMPLE_RATE: u64 = 16_000;
/// 5 minutes of mono 16 kHz i16 audio per utterance.
pub(crate) const MAX_UTTERANCE_BYTES: usize = 16_000 * 2 * 300;
pub(crate) const MIN_DURATION_SECS: f64 = 0.4;
pub(crate) const MAX_CLIPS_DIR_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const STASH_CAP: usize = 8;

fn home() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| PathBuf::from("/tmp"))
}

pub(crate) fn toggle_path() -> PathBuf {
    crate::keyboard::whisper_config_dir().join("dataset-collect.enabled")
}

pub(crate) fn dataset_dir() -> PathBuf {
    home().join(".local/share/whisper-stt").join("voice-dataset")
}

pub(crate) fn collection_enabled_at(toggle: &Path) -> bool {
    toggle.is_file()
}

/// Append chunk to buf, never growing past cap bytes (kept even-aligned).
pub(crate) fn append_capped(buf: &mut Vec<u8>, chunk: &[u8], cap: usize) {
    if buf.len() >= cap {
        return;
    }
    let room = cap - buf.len();
    let take = chunk.len().min(room) & !1;
    buf.extend_from_slice(&chunk[..take]);
}

/// Copy a capped, even-aligned slice of `pcm` only when dataset collection is
/// currently enabled, avoiding any extra buffer allocation when opted out.
pub(crate) fn copy_if_enabled(pcm: &[u8]) -> Option<Vec<u8>> {
    if !collection_enabled_at(&toggle_path()) || pcm.is_empty() {
        return None;
    }
    let mut capped = Vec::with_capacity(pcm.len().min(MAX_UTTERANCE_BYTES));
    append_capped(&mut capped, pcm, MAX_UTTERANCE_BYTES);
    (!capped.is_empty()).then_some(capped)
}

static STASH: Mutex<VecDeque<(u64, Vec<u8>)>> = Mutex::new(VecDeque::new());

/// Park a pre-capped copy of this flush's PCM under its utterance id.
pub(crate) fn stash_flushed_audio(id: u64, pcm: Vec<u8>) {
    if pcm.is_empty() {
        return;
    }
    let mut stash = STASH.lock().unwrap_or_else(|p| p.into_inner());
    while stash.len() >= STASH_CAP {
        stash.pop_front();
    }
    stash.push_back((id, pcm));
}

/// Drop a stashed clip that will never be written (aborted flush, empty result,
/// or spoken Q&A answer mode).
pub(crate) fn discard_flushed_audio(id: u64) {
    let mut stash = STASH.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(index) = stash.iter().position(|(held, _)| *held == id) {
        stash.remove(index);
    }
}

fn take_stashed(id: u64) -> Option<Vec<u8>> {
    let mut stash = STASH.lock().unwrap_or_else(|p| p.into_inner());
    let index = stash.iter().position(|(held, _)| *held == id)?;
    stash.remove(index).map(|(_, pcm)| pcm)
}

/// Standard 44-byte RIFF/WAVE header + data: PCM, mono, 16 kHz, 16-bit.
pub(crate) fn wav_bytes(pcm_s16le: &[u8]) -> Vec<u8> {
    let pcm = &pcm_s16le[..pcm_s16le.len() & !1];
    let data_len = u32::try_from(pcm.len()).unwrap_or(u32::MAX - 36);
    let mut out = Vec::with_capacity(44 + pcm.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36u32.saturating_add(data_len)).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&(SAMPLE_RATE as u32).to_le_bytes());
    out.extend_from_slice(&((SAMPLE_RATE as u32) * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(pcm);
    out
}

pub(crate) fn duration_secs(pcm_len: usize) -> f64 {
    (pcm_len / 2) as f64 / SAMPLE_RATE as f64
}

/// Days-to-civil conversion (Howard Hinnant), for ISO-8601 UTC without chrono.
pub(crate) fn iso8601_utc(unix_ms: u64) -> String {
    let secs = (unix_ms / 1000) as i64;
    let ms = unix_ms % 1000;
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:03}Z",
        y, m, d, sod / 3600, (sod % 3600) / 60, sod % 60, ms
    )
}

pub(crate) fn manifest_line(
    audio_filepath: &Path,
    duration: f64,
    text: &str,
    raw_text: &str,
    unix_ms: u64,
) -> String {
    let value = serde_json::json!({
        "audio_filepath": audio_filepath.to_string_lossy(),
        "duration": (duration * 1000.0).round() / 1000.0,
        "text": text.trim(),
        "raw_text": raw_text.trim(),
        "ts": iso8601_utc(unix_ms),
    });
    value.to_string()
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum SkipReason {
    Disabled,
    TooShort,
    EmptyText,
    DiskCap,
}

pub(crate) fn skip_reason(
    enabled: bool,
    pcm_len: usize,
    final_text: &str,
    clips_dir_bytes: u64,
) -> Option<SkipReason> {
    if !enabled {
        Some(SkipReason::Disabled)
    } else if final_text.trim().is_empty() {
        Some(SkipReason::EmptyText)
    } else if duration_secs(pcm_len) < MIN_DURATION_SECS {
        Some(SkipReason::TooShort)
    } else if clips_dir_bytes >= MAX_CLIPS_DIR_BYTES {
        Some(SkipReason::DiskCap)
    } else {
        None
    }
}

fn dir_size(dir: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        .filter_map(|e| e.metadata().ok())
        .filter(|m| m.is_file())
        .map(|m| m.len())
        .sum()
}

struct Job {
    pcm: Vec<u8>,
    raw_text: String,
    final_text: String,
    session_id: u64,
    unix_ms: u64,
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn write_job(job: Job, root: &Path, toggle: &Path) {
    let clips = root.join("clips");
    let enabled = collection_enabled_at(toggle);
    let size = if enabled { dir_size(&clips) } else { 0 };
    if let Some(reason) = skip_reason(enabled, job.pcm.len(), &job.final_text, size) {
        match reason {
            SkipReason::Disabled => {}
            SkipReason::DiskCap => {
                eprintln!("voice-dataset: clips/ is at the 2 GiB cap; not saving this dictation")
            }
            other => eprintln!("voice-dataset: skipped clip ({:?})", other),
        }
        return;
    }
    if let Err(e) = fs::create_dir_all(&clips) {
        eprintln!("voice-dataset: cannot create {}: {e}", clips.display());
        return;
    }
    let path = clips.join(format!("{}-{}.wav", job.unix_ms, job.session_id));
    let tmp = clips.join(format!(".{}-{}.wav.part", job.unix_ms, job.session_id));
    if let Err(e) = fs::write(&tmp, wav_bytes(&job.pcm)).and_then(|_| fs::rename(&tmp, &path)) {
        eprintln!("voice-dataset: cannot write {}: {e}", path.display());
        let _ = fs::remove_file(&tmp);
        return;
    }
    let line = manifest_line(
        &path,
        duration_secs(job.pcm.len()),
        &job.final_text,
        &job.raw_text,
        job.unix_ms,
    );
    let manifest = root.join("manifest.jsonl");
    let result = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&manifest)
        .and_then(|mut f| writeln!(f, "{line}"));
    match result {
        Ok(()) => eprintln!(
            "voice-dataset: saved {} ({:.2}s)",
            path.display(),
            duration_secs(job.pcm.len())
        ),
        Err(e) => {
            eprintln!("voice-dataset: cannot append {}: {e}", manifest.display());
            let _ = fs::remove_file(&path);
        }
    }
}

fn writer() -> &'static Sender<Job> {
    static WRITER: OnceLock<Sender<Job>> = OnceLock::new();
    WRITER.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Job>();
        std::thread::Builder::new()
            .name("voice-dataset".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    write_job(job, &dataset_dir(), &toggle_path());
                }
            })
            .expect("voice-dataset writer thread");
        tx
    })
}

/// Called once the refined/typed text for a dictation is known. Returns
/// immediately; the WAV and manifest write happen on the writer thread.
pub(crate) fn record_finished(
    utterance_id: Option<u64>,
    session_id: u64,
    raw_text: &str,
    final_text: &str,
) {
    let Some(id) = utterance_id else {
        return;
    };
    let Some(pcm) = take_stashed(id) else {
        return;
    };
    if !collection_enabled_at(&toggle_path()) {
        return;
    }
    let job = Job {
        pcm,
        raw_text: raw_text.to_string(),
        final_text: final_text.to_string(),
        session_id,
        unix_ms: now_ms(),
    };
    if writer().send(job).is_err() {
        eprintln!("voice-dataset: writer thread is gone; clip not saved");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "voice-dataset-test-{}-{}-{}",
            name,
            std::process::id(),
            now_ms()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn wav_header_is_standard_16k_mono_s16() {
        let pcm: Vec<u8> = (0..1600u16).flat_map(|s| (s as i16).to_le_bytes()).collect();
        let wav = wav_bytes(&pcm);
        assert_eq!(wav.len(), 44 + pcm.len());
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(wav[4..8].try_into().unwrap()), 36 + 3200);
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[12..16], b"fmt ");
        assert_eq!(u32::from_le_bytes(wav[16..20].try_into().unwrap()), 16);
        assert_eq!(u16::from_le_bytes(wav[20..22].try_into().unwrap()), 1);
        assert_eq!(u16::from_le_bytes(wav[22..24].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), 16_000);
        assert_eq!(u32::from_le_bytes(wav[28..32].try_into().unwrap()), 32_000);
        assert_eq!(u16::from_le_bytes(wav[32..34].try_into().unwrap()), 2);
        assert_eq!(u16::from_le_bytes(wav[34..36].try_into().unwrap()), 16);
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(u32::from_le_bytes(wav[40..44].try_into().unwrap()), 3200);
        assert_eq!(&wav[44..], &pcm[..]);
    }

    #[test]
    fn manifest_line_has_nemo_fields_and_escapes_text() {
        let line = manifest_line(
            Path::new("/home/vic/.local/share/whisper-stt/voice-dataset/clips/1-2.wav"),
            2.4567,
            "He said \"hi\".\n",
            "he said hi",
            1_798_300_000_123,
        );
        let v: serde_json::Value = serde_json::from_str(&line).unwrap();
        assert_eq!(
            v["audio_filepath"],
            "/home/vic/.local/share/whisper-stt/voice-dataset/clips/1-2.wav"
        );
        assert_eq!(v["duration"], 2.457);
        assert_eq!(v["text"], "He said \"hi\".");
        assert_eq!(v["raw_text"], "he said hi");
        assert_eq!(v["ts"], "2026-12-26T15:46:40.123Z");
        assert!(!line.contains('\n'));
    }

    #[test]
    fn iso8601_handles_epoch_and_leap_day() {
        assert_eq!(iso8601_utc(0), "1970-01-01T00:00:00.000Z");
        assert_eq!(iso8601_utc(1_709_164_800_000), "2024-02-29T00:00:00.000Z");
    }

    #[test]
    fn toggle_file_controls_collection() {
        let dir = temp_dir("toggle");
        let toggle = dir.join("dataset-collect.enabled");
        assert!(!collection_enabled_at(&toggle));
        fs::write(&toggle, "").unwrap();
        assert!(collection_enabled_at(&toggle));
        fs::remove_file(&toggle).unwrap();
        assert!(!collection_enabled_at(&toggle));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn short_empty_disabled_and_capped_clips_are_skipped() {
        let one_sec = 16_000 * 2;
        assert_eq!(skip_reason(true, one_sec, "hello", 0), None);
        assert_eq!(
            skip_reason(true, 16_000 * 2 * 3 / 10, "hello", 0),
            Some(SkipReason::TooShort)
        );
        assert_eq!(
            skip_reason(true, one_sec, "   \n", 0),
            Some(SkipReason::EmptyText)
        );
        assert_eq!(
            skip_reason(false, one_sec, "hello", 0),
            Some(SkipReason::Disabled)
        );
        assert_eq!(
            skip_reason(true, one_sec, "hello", MAX_CLIPS_DIR_BYTES),
            Some(SkipReason::DiskCap)
        );
    }

    #[test]
    fn utterance_buffer_caps_at_five_minutes() {
        let mut buf = Vec::new();
        let chunk = vec![0u8; 16_000 * 2 * 60];
        for _ in 0..7 {
            append_capped(&mut buf, &chunk, MAX_UTTERANCE_BYTES);
        }
        assert_eq!(buf.len(), MAX_UTTERANCE_BYTES);
    }

    #[test]
    fn discard_removes_only_matching_stashed_clip() {
        let a = 900_001;
        let b = 900_002;
        stash_flushed_audio(a, vec![1, 2, 3, 4]);
        stash_flushed_audio(b, vec![5, 6, 7, 8]);
        discard_flushed_audio(a);
        assert!(take_stashed(a).is_none());
        assert_eq!(take_stashed(b), Some(vec![5, 6, 7, 8]));
    }

    #[test]
    fn writer_saves_clip_and_manifest_only_when_enabled() {
        let root = temp_dir("write");
        let toggle = root.join("dataset-collect.enabled");
        let pcm = vec![1u8; 16_000 * 2];
        let job = |text: &str| Job {
            pcm: pcm.clone(),
            raw_text: "raw".into(),
            final_text: text.into(),
            session_id: 7,
            unix_ms: 1_798_300_000_000,
        };
        write_job(job("Hello."), &root, &toggle);
        assert!(!root.join("manifest.jsonl").exists());

        fs::write(&toggle, "").unwrap();
        write_job(job("   "), &root, &toggle);
        write_job(job("Hello there."), &root, &toggle);
        let manifest = fs::read_to_string(root.join("manifest.jsonl")).unwrap();
        let lines: Vec<&str> = manifest.lines().collect();
        assert_eq!(lines.len(), 1);
        let v: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(v["text"], "Hello there.");
        let wav = root.join("clips/1798300000000-7.wav");
        assert_eq!(v["audio_filepath"], wav.to_string_lossy().as_ref());
        let bytes = fs::read(&wav).unwrap();
        assert_eq!(bytes.len(), 44 + pcm.len());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn writer_cleans_up_wav_when_manifest_append_fails() {
        let root = temp_dir("manifest-err");
        let toggle = root.join("dataset-collect.enabled");
        fs::write(&toggle, "").unwrap();
        // Force manifest open to fail by creating a directory at manifest.jsonl.
        fs::create_dir_all(root.join("manifest.jsonl")).unwrap();
        let job = Job {
            pcm: vec![1u8; 16_000 * 2],
            raw_text: "raw".into(),
            final_text: "Hello there.".into(),
            session_id: 9,
            unix_ms: 1_798_300_000_111,
        };
        write_job(job, &root, &toggle);
        let wav = root.join("clips/1798300000111-9.wav");
        assert!(!wav.exists(), "orphan WAV should be removed if manifest append fails");
        let _ = fs::remove_dir_all(&root);
    }
}
