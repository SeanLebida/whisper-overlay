//! Universal dictation correction capture helpers:
//! - secret field & secret terminal-line filtering
//! - segment extraction from single- and multi-line text fields
//! - whole-rewrite / deletion / unrelated-edit rejection
//! - phrase-level (split/merged compound) correction extraction
//! - evidence-based quarantine and promotion before auto-applying
//! - Fish shell history fallback for terminal dictations

use crate::learning::{align_tokens, AlignOp, LessonDecision, Pattern, QuarantineEntry};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

/// AT-SPI2 `AtspiRole::PASSWORD_TEXT` (verified against at-spi2-core 2.62).
pub(crate) const ROLE_PASSWORD_TEXT: u32 = 40;

/// Quarantine reason for ambient corrections waiting on repeated evidence.
pub(crate) const PENDING_EVIDENCE_REASON: &str = "pending-evidence";

/// Default number of independent observations before an ambient correction is promoted.
pub(crate) const DEFAULT_PROMOTION_THRESHOLD: u64 = 2;

const SECRET_FIELD_WORDS: &[&str] = &[
    "password",
    "passphrase",
    "passcode",
    "secret",
    "api key",
    "apikey",
    "api_key",
    "access token",
    "auth token",
    "private key",
    "credit card",
    "card number",
    "cvv",
    "cvc",
    "ssn",
    "social security",
    "one-time",
    "2fa",
    "totp",
    "otp",
    "recovery code",
    "pin code",
];

const SECRET_TEXT_PREFIXES: &[&str] = &[
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "github_pat_",
    "glpat-",
    "sk-",
    "sk_live_",
    "pk_live_",
    "xai-",
    "aiza",
    "akia",
    "-----begin ",
    "ssh-rsa ",
    "ssh-ed25519 ",
];

const SECRET_ENV_KEYS: &[&str] = &[
    "password=",
    "passwd=",
    "passphrase=",
    "secret=",
    "token=",
    "api_key=",
    "apikey=",
    "private_key=",
    "access_key=",
    "client_secret=",
    "auth_token=",
    "bearer ",
    "authorization:",
];

const SECRET_CLI_FLAGS: &[&str] = &[
    "--password",
    "--passwd",
    "--passphrase",
    "--secret",
    "--token",
    "--api-key",
    "--apikey",
    "sudo -s",
    "sshpass ",
];

/// Returns true if an AT-SPI accessible represents a password or secret input field.
pub(crate) fn is_secret_field(role: u32, role_name: &str, field_name: &str) -> bool {
    if role == ROLE_PASSWORD_TEXT {
        return true;
    }
    let role_lower = role_name.to_ascii_lowercase();
    if role_lower.contains("password") {
        return true;
    }
    let name_lower = field_name.to_ascii_lowercase();
    SECRET_FIELD_WORDS
        .iter()
        .any(|needle| name_lower.contains(needle))
}

/// Returns true if a text or terminal line appears to contain credentials, tokens, or secrets.
pub(crate) fn looks_like_secret(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    if SECRET_TEXT_PREFIXES
        .iter()
        .any(|prefix| lower.contains(prefix))
    {
        return true;
    }
    if SECRET_ENV_KEYS.iter().any(|key| lower.contains(key)) {
        return true;
    }
    if SECRET_CLI_FLAGS.iter().any(|flag| lower.contains(flag)) {
        return true;
    }
    // Check for `mysql -p<secret>`, `psql`, or `export FOO_TOKEN=...`
    if lower.contains("export ")
        && (lower.contains("key=")
            || lower.contains("token=")
            || lower.contains("secret=")
            || lower.contains("pass="))
    {
        return true;
    }
    false
}

#[derive(Debug, Clone, Default)]
pub(crate) struct TextAnchor {
    pub(crate) before: String,
    pub(crate) after: String,
}

/// Captures context anchors immediately surrounding `typed` inside `baseline`.
pub(crate) fn anchor_for_typed(baseline: &str, typed: &str) -> TextAnchor {
    let typed_trim = typed.trim();
    if typed_trim.is_empty() {
        return TextAnchor {
            before: String::new(),
            after: String::new(),
        };
    }
    // Prefer the last occurrence because dictation normally appends at the caret.
    if let Some(pos) = baseline.rfind(typed_trim) {
        let before_slice = &baseline[..pos];
        let after_slice = &baseline[pos + typed_trim.len()..];
        let before: String = before_slice
            .chars()
            .rev()
            .take(32)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let after: String = after_slice.chars().take(32).collect();
        TextAnchor {
            before,
            after,
        }
    } else {
        TextAnchor {
            before: String::new(),
            after: String::new(),
        }
    }
}

/// Extracts the edited region corresponding to `typed` from `current`.
pub(crate) fn extract_edited_segment(
    anchor: &TextAnchor,
    typed: &str,
    current: &str,
) -> Option<String> {
    let trimmed = current.trim();
    if trimmed.is_empty() {
        return None;
    }
    // Single-line / standalone input box where the dictated text was the whole field.
    if anchor.before.is_empty() && anchor.after.is_empty() {
        return Some(trimmed.to_string());
    }

    // Anchor-based extraction for multi-paragraph notes / docs / editors.
    let start = if anchor.before.is_empty() {
        Some(0usize)
    } else {
        current
            .rfind(&anchor.before)
            .map(|idx| idx + anchor.before.len())
    };
    let end = if anchor.after.is_empty() {
        Some(current.len())
    } else if let Some(s) = start {
        current[s..].find(&anchor.after).map(|idx| s + idx)
    } else {
        None
    };

    if let (Some(s), Some(e)) = (start, end) {
        if s <= e {
            let slice = current[s..e].trim();
            if !slice.is_empty() {
                return Some(slice.to_string());
            }
        }
    }

    // Fallback: pick the non-empty line in `current` with the highest token overlap with `typed`.
    let typed_words: HashSet<String> = normalized_words(typed).into_iter().collect();
    if typed_words.is_empty() {
        return None;
    }
    let mut best: Option<(usize, String)> = None;
    for line in current.lines() {
        let line_trim = line.trim();
        if line_trim.is_empty() {
            continue;
        }
        let overlap = normalized_words(line_trim)
            .into_iter()
            .filter(|w| typed_words.contains(w))
            .count();
        if overlap > 0 {
            if best.as_ref().is_none_or(|(b, _)| overlap > *b) {
                best = Some((overlap, line_trim.to_string()));
            }
        }
    }
    best.map(|(_, line)| line)
}

fn normalized_words(s: &str) -> Vec<String> {
    s.split_whitespace()
        .map(|tok| {
            tok.trim_matches(|c: char| !c.is_alphanumeric())
                .to_ascii_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect()
}

pub(crate) fn char_edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0usize; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1)
                .min(curr[j] + 1)
                .min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

/// Rejects empty edits, identical strings, whole rewrites, deletions, and unrelated edits.
pub(crate) fn is_plausible_correction(typed: &str, candidate: &str) -> bool {
    let t = typed.trim();
    let c = candidate.trim();
    if t.is_empty() || c.is_empty() || t == c {
        return false;
    }
    if looks_like_secret(t) || looks_like_secret(c) {
        return false;
    }
    let tw = normalized_words(t);
    let cw = normalized_words(c);
    if tw.is_empty() || cw.is_empty() {
        return false;
    }

    if tw.len() <= 2 && cw.len() <= 3 {
        let t_flat: String = tw.concat();
        let c_flat: String = cw.concat();
        let max_len = t_flat.chars().count().max(c_flat.chars().count());
        if max_len == 0 {
            return false;
        }
        let dist = char_edit_distance(&t_flat, &c_flat);
        return dist * 10 <= max_len * 6;
    }

    // Reject whole deletions or huge pastes/appends.
    if cw.len() * 2 < tw.len() || cw.len() * 4 > tw.len() * 7 + 4 {
        return false;
    }

    // Require strong token overlap (exact or close spelling match) so whole rewrites are ignored.
    let mut matched = 0usize;
    for w in &tw {
        let found = cw.iter().any(|cand| {
            cand == w
                || (w.len() >= 4
                    && cand.len() >= 4
                    && char_edit_distance(w, cand) * 3 <= w.len().max(cand.len()))
        });
        if found {
            matched += 1;
        }
    }
    matched * 100 >= tw.len() * 45
}

/// Extracts compound phrase corrections where ASR split a word into 2 tokens
/// (e.g. "strata correct" -> "StrataCorrect", "dot files" -> "dotfiles",
/// "whisper overlay" -> "whisper-overlay").
pub(crate) fn extract_phrase_pairs(typed: &str, edited: &str) -> Vec<(String, String)> {
    let t_toks: Vec<&str> = typed.split_whitespace().collect();
    let e_toks: Vec<&str> = edited.split_whitespace().collect();
    if t_toks.len() < 2 || e_toks.is_empty() {
        return Vec::new();
    }
    let ops = align_tokens(&t_toks, &e_toks);
    let mut pairs = Vec::new();
    let mut ti = 0usize;
    let mut ei = 0usize;
    let mut i = 0usize;
    while i < ops.len() {
        // Look for (Del, Sub) or (Sub, Del) representing 2 typed tokens -> 1 edited token.
        let merged = if i + 1 < ops.len() {
            match (&ops[i], &ops[i + 1]) {
                (AlignOp::Del, AlignOp::Sub(_, _)) | (AlignOp::Sub(_, _), AlignOp::Del) => {
                    if ti + 1 < t_toks.len() && ei < e_toks.len() {
                        Some((t_toks[ti], t_toks[ti + 1], e_toks[ei]))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        } else {
            None
        };

        if let Some((t1, t2, e1)) = merged {
            let c1 = strip_edge_punct(t1);
            let c2 = strip_edge_punct(t2);
            let ce = strip_edge_punct(e1);
            if c1.len() >= 2 && c2.len() >= 2 && ce.len() >= 4 {
                let joined = format!("{}{}", c1.to_ascii_lowercase(), c2.to_ascii_lowercase());
                let target_alnum: String = ce
                    .chars()
                    .filter(|c| c.is_alphanumeric())
                    .map(|c| c.to_ascii_lowercase())
                    .collect();
                let max_len = joined.chars().count().max(target_alnum.chars().count());
                if max_len >= 4
                    && char_edit_distance(&joined, &target_alnum) * 100 <= max_len * 35
                {
                    let phrase = format!("{} {}", c1.to_ascii_lowercase(), c2.to_ascii_lowercase());
                    pairs.push((phrase, ce.to_string()));
                }
            }
            ti += 2;
            ei += 1;
            i += 2;
            continue;
        }

        match ops[i] {
            AlignOp::Same | AlignOp::Sub(_, _) => {
                ti += 1;
                ei += 1;
            }
            AlignOp::Del => ti += 1,
            AlignOp::Ins => ei += 1,
        }
        i += 1;
    }
    pairs
}

fn strip_edge_punct(tok: &str) -> &str {
    tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '\'')
}

pub(crate) fn evidence_file_path() -> PathBuf {
    if let Ok(path) = std::env::var("WHISPER_EVIDENCE_FILE") {
        if !path.trim().is_empty() {
            return PathBuf::from(path);
        }
    }
    let state = std::env::var("XDG_STATE_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            std::env::var("HOME")
                .map(|h| PathBuf::from(h).join(".local/state"))
                .unwrap_or_else(|_| PathBuf::from("/tmp"))
        });
    state.join("whisper-overlay").join("pending-evidence.json")
}

pub(crate) fn promotion_threshold() -> u64 {
    std::env::var("WHISPER_PROMOTION_THRESHOLD")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map(|v| v.max(1))
        .unwrap_or(DEFAULT_PROMOTION_THRESHOLD)
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct EvidenceEntry {
    original: String,
    preferred: String,
    kind: String,
    count: u64,
    last_seen_ms: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct EvidenceFile {
    entries: BTreeMap<String, EvidenceEntry>,
}

fn load_evidence(path: &Path) -> EvidenceFile {
    fs::read_to_string(path)
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or_default()
}

fn save_evidence(path: &Path, file: &EvidenceFile) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    let body = serde_json::to_string_pretty(file)?;
    fs::write(&tmp, body)?;
    fs::rename(&tmp, path)
}

fn is_already_promoted(learning_path: &Path, original: &str, preferred: &str, threshold: u64) -> bool {
    let file = crate::learning::load_learning_file(learning_path);
    let in_patterns = file
        .patterns
        .iter()
        .any(|(k, v)| k.eq_ignore_ascii_case(original) && v.eq_ignore_ascii_case(preferred));
    if in_patterns {
        return true;
    }
    file.corrections.iter().any(|c| {
        c.original.eq_ignore_ascii_case(original)
            && c.preferred.eq_ignore_ascii_case(preferred)
            && c.usage_count >= threshold
            && !c.scope.eq_ignore_ascii_case("contextual")
    })
}

/// Stages ambient (any-app) correction pairs through quarantine until they reach
/// `threshold` independent observations, then promotes them into `decision.patterns`.
/// Returns the quarantine keys that were promoted (so their `pending-evidence`
/// quarantine rows can be cleared from `learning-data.json`).
pub(crate) fn stage_ambient_decision(
    learning_path: &Path,
    evidence_path: &Path,
    decision: &mut LessonDecision,
    now_ms: u64,
    threshold: u64,
) -> Vec<String> {
    if decision.patterns.is_empty() {
        return Vec::new();
    }
    let mut store = load_evidence(evidence_path);
    let mut promoted_patterns: Vec<Pattern> = Vec::new();
    let mut promoted_keys: Vec<String> = Vec::new();
    let mut promoted_words: HashSet<String> = HashSet::new();
    let mut store_changed = false;

    for pattern in std::mem::take(&mut decision.patterns) {
        let orig_lower = pattern.key.trim().to_ascii_lowercase();
        let pref_lower = pattern.surface.trim().to_ascii_lowercase();
        let kind = if pattern.kind.is_empty() {
            "spelling".to_string()
        } else {
            pattern.kind.clone()
        };
        let qkey = format!("{kind}|{orig_lower}=>{pref_lower}");

        if threshold <= 1 || is_already_promoted(learning_path, &orig_lower, &pref_lower, threshold) {
            for w in pattern.surface.split_whitespace() {
                promoted_words.insert(w.to_ascii_lowercase());
            }
            promoted_patterns.push(pattern);
            promoted_keys.push(qkey);
            continue;
        }

        let entry = store
            .entries
            .entry(qkey.clone())
            .or_insert_with(|| EvidenceEntry {
                original: orig_lower.clone(),
                preferred: pattern.surface.clone(),
                kind: kind.clone(),
                count: 0,
                last_seen_ms: now_ms,
            });
        entry.count = entry.count.saturating_add(1);
        entry.preferred = pattern.surface.clone();
        entry.last_seen_ms = now_ms;
        store_changed = true;

        if entry.count >= threshold {
            store.entries.remove(&qkey);
            for w in pattern.surface.split_whitespace() {
                promoted_words.insert(w.to_ascii_lowercase());
            }
            promoted_patterns.push(pattern);
            promoted_keys.push(qkey);
        } else {
            decision.quarantined.push(QuarantineEntry {
                key: qkey,
                original: orig_lower,
                preferred: pref_lower,
                kind,
                reason: PENDING_EVIDENCE_REASON.to_string(),
            });
        }
    }

    decision.patterns = promoted_patterns;
    // Keep custom_words only for promoted patterns.
    decision
        .custom_words
        .retain(|w| promoted_words.contains(&w.to_ascii_lowercase()));

    if store_changed {
        let _ = save_evidence(evidence_path, &store);
    }
    promoted_keys
}

/// Removes `pending-evidence` quarantine rows from `learning-data.json` once promoted.
pub(crate) fn clear_pending_quarantine(root: &mut Map<String, Value>, promoted_keys: &[String]) {
    if promoted_keys.is_empty() {
        return;
    }
    let Some(quarantine) = root
        .get_mut("quarantine")
        .and_then(|value| value.as_array_mut())
    else {
        return;
    };
    quarantine.retain(|row| {
        let key = row.get("key").and_then(|v| v.as_str()).unwrap_or("");
        let reason = row.get("reason").and_then(|v| v.as_str()).unwrap_or("");
        !(reason == PENDING_EVIDENCE_REASON && promoted_keys.iter().any(|k| k == key))
    });
}

/// Tracks newly executed commands in Fish shell history for terminal dictations.
#[derive(Debug, Clone)]
pub(crate) struct FishHistoryCursor {
    path: PathBuf,
    offset: usize,
}

impl FishHistoryCursor {
    pub(crate) fn open_default() -> Option<Self> {
        let path = if let Ok(p) = std::env::var("WHISPER_FISH_HISTORY_FILE") {
            PathBuf::from(p)
        } else {
            let data = std::env::var("XDG_DATA_HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|_| {
                    std::env::var("HOME")
                        .map(|h| PathBuf::from(h).join(".local/share"))
                        .unwrap_or_else(|_| PathBuf::from("/tmp"))
                });
            data.join("fish/fish_history")
        };
        Self::open_at(path)
    }

    pub(crate) fn open_at(path: PathBuf) -> Option<Self> {
        let len = fs::metadata(&path).ok()?.len() as usize;
        Some(Self { path, offset: len })
    }

    pub(crate) fn take_new_commands(&mut self) -> Vec<String> {
        let Ok(bytes) = fs::read(&self.path) else {
            return Vec::new();
        };
        if bytes.len() <= self.offset {
            if bytes.len() < self.offset {
                self.offset = bytes.len();
            }
            return Vec::new();
        }
        let slice = String::from_utf8_lossy(&bytes[self.offset..]);
        self.offset = bytes.len();
        let mut cmds = Vec::new();
        for line in slice.lines() {
            if let Some(raw) = line.strip_prefix("- cmd: ") {
                let unescaped = raw.replace("\\n", "\n").replace("\\\\", "\\");
                let trimmed = unescaped.trim();
                if !trimmed.is_empty() && !looks_like_secret(trimmed) {
                    cmds.push(trimmed.to_string());
                }
            }
        }
        cmds
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_path(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        std::env::temp_dir().join(format!("whisper-capture-{tag}-{nanos}.json"))
    }

    #[test]
    fn secret_fields_and_lines_are_skipped() {
        assert!(is_secret_field(ROLE_PASSWORD_TEXT, "text", ""));
        assert!(is_secret_field(61, "password text", ""));
        assert!(is_secret_field(61, "text", "Enter API Key"));
        assert!(is_secret_field(79, "entry", "Master Password"));
        assert!(!is_secret_field(61, "text", "Message input"));

        assert!(looks_like_secret("export API_KEY=supersecret123"));
        assert!(looks_like_secret("curl -H 'Authorization: Bearer ghp_abc123456'"));
        assert!(looks_like_secret("mysql -u root --password=hunter2"));
        assert!(looks_like_secret("echo mypass | sudo -S pacman -Syu"));
        assert!(!looks_like_secret("check stratacorrect logs on vic-studio"));
    }

    #[test]
    fn anchor_extracts_edited_segment_from_multiline_note() {
        let baseline = "Line one
Today I checked stratacorect in Logseq.
Line three";
        let typed = "Today I checked stratacorect in Logseq.";
        let anchor = anchor_for_typed(baseline, typed);
        let current = "Line one
Today I checked StrataCorrect in Logseq.
Line three";
        let extracted = extract_edited_segment(&anchor, typed, current);
        assert_eq!(
            extracted.as_deref(),
            Some("Today I checked StrataCorrect in Logseq.")
        );
    }

    #[test]
    fn plausibility_rejects_whole_rewrites_and_deletions() {
        assert!(is_plausible_correction(
            "check stratacorect logs today",
            "check StrataCorrect logs today"
        ));
        assert!(is_plausible_correction("strata correct", "StrataCorrect"));
        assert!(!is_plausible_correction(
            "check stratacorect logs today",
            "completely different sentence about dinner"
        ));
        assert!(!is_plausible_correction(
            "check stratacorect logs today",
            "check"
        ));
        assert!(!is_plausible_correction("same text", "same text"));
    }

    #[test]
    fn phrase_extractor_catches_split_compound_words() {
        let pairs = extract_phrase_pairs(
            "please open strata correct now",
            "please open StrataCorrect now",
        );
        assert_eq!(
            pairs,
            vec![("strata correct".to_string(), "StrataCorrect".to_string())]
        );

        let pairs2 = extract_phrase_pairs(
            "push the dot files repo",
            "push the dotfiles repo",
        );
        assert_eq!(
            pairs2,
            vec![("dot files".to_string(), "dotfiles".to_string())]
        );
    }

    #[test]
    fn ambient_staging_quarantines_first_edit_and_promotes_second() {
        let learning_path = temp_path("learn");
        let evidence_path = temp_path("evid");

        let mut d1 = crate::learning::decide_lesson(
            "open stratacorect now",
            "open StrataCorrect now",
            1_000,
        );
        assert_eq!(d1.patterns.len(), 1);
        let promoted1 = stage_ambient_decision(&learning_path, &evidence_path, &mut d1, 1_000, 2);
        assert!(promoted1.is_empty(), "first stray edit must not promote");
        assert!(d1.patterns.is_empty(), "first stray edit stays out of patterns");
        assert!(
            d1.quarantined
                .iter()
                .any(|q| q.reason == PENDING_EVIDENCE_REASON && q.original == "stratacorect"),
            "first stray edit is recorded in quarantine as pending-evidence"
        );

        let mut d2 = crate::learning::decide_lesson(
            "open stratacorect again",
            "open StrataCorrect again",
            2_000,
        );
        let promoted2 = stage_ambient_decision(&learning_path, &evidence_path, &mut d2, 2_000, 2);
        assert_eq!(promoted2.len(), 1, "second observation promotes the rule");
        assert_eq!(d2.patterns.len(), 1);
        assert_eq!(d2.patterns[0].surface, "StrataCorrect");

        let _ = fs::remove_file(&learning_path);
        let _ = fs::remove_file(&evidence_path);
    }

    #[test]
    fn fish_history_cursor_reads_only_new_non_secret_commands() {
        let path = temp_path("fish");
        fs::write(&path, "- cmd: ls -la\n  when: 100\n").unwrap();
        let mut cursor = FishHistoryCursor::open_at(path.clone()).unwrap();
        assert!(cursor.take_new_commands().is_empty());

        fs::write(
            &path,
            "- cmd: ls -la\n  when: 100\n- cmd: export API_KEY=secret\n  when: 101\n- cmd: git commit -m StrataCorrect\n  when: 102\n",
        )
        .unwrap();
        let cmds = cursor.take_new_commands();
        assert_eq!(cmds, vec!["git commit -m StrataCorrect".to_string()]);
        let _ = fs::remove_file(&path);
    }
}

