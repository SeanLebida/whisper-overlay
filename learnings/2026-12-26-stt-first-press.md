# STT first Mod+R after heal restart

## What changed

- `src/app.rs` rebuilds the cpal input stream on each dictation connect and after stream errors, with a bounded pre-roll buffer during connect and model lock.
- `session_terminal_should_type` gates refine-and-type so `flush_done` and empty `result` never open typing.
- `~/.local/bin/hud-stt-heal` defers overlay or STT restarts while `overlay.held` exists, not only while :7007 is established.

## Why it mattered

After heal or PipeWire restart, the first hold could hit a dead ALSA handle while connect/lock dropped mic samples, so the server logged `flush_done` with nothing typed and the second press worked once audio settled.

## Gotchas / pitfalls

- Rebuild is asynchronous; connect waits up to ~1s for `stream_live` before aborting dictation with a microphone error.
- Pre-roll is capped at three seconds mono 16 kHz; very slow lock waits may trim the oldest connect-phase audio.

## Verification

- `cargo test --bin whisper-overlay -q -- --test-threads=8` (includes `flush_done_and_empty_result_do_not_open_typing` and preroll cap tests).