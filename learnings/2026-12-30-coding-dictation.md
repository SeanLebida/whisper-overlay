# Coding dictation (dev glossary vs code-mode symbols)

## What changed
- `src/keyboard.rs`: `code mode` / `dictate code` cue (strip before refine); `glossary-coding.txt` merged on every dictation; `coding-commands.txt`, `CODE_PUNCTUATE_RULES`, and HUD spoken-command mapping stay cue-gated; offline finalize helper.
- `src/app.rs`: listening/refining HUD applies spoken commands only when a coding cue is present.
- `~/.config/whisper-overlay/coding-commands.txt` and `glossary-coding.txt`; glossary header documents always-on dev terms vs symbol cues.

## Why it mattered
Ordinary dictation should recognize development language used with coding agents (stack names, land/review/worktree phrasing), not only prose. Spoken punctuation and identifiers still need an explicit code-mode cue so “open paren” in conversation is not rewritten.

## Gotchas / pitfalls
- Coding symbols live in `coding-commands.txt`, merged only after the cue. Rebuild/install overlay binary before Rust changes are live; glossary config files are re-read each dictation without restart.
- Nemotron server, memory caps, and `glossary_rescore.py` unchanged.

## Verification
- `cargo test --bin whisper-overlay -q -- --test-threads=8` (0 failed).
- `venv-nemo/bin/python nemotron-shim/test_glossary_rescore.py` and `test_nemotron_stt_memory.py`.