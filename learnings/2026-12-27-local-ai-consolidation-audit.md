# Local AI consolidation audit and polish

## What changed
- `src/keyboard.rs`, `src/lesson.rs`: Unified local `:8080` chat-completions calls behind `LOCAL_LLM_MODEL` (`"local-fast"`) and `post_local_llm_chat` with RFC-compliant HTTP 200 status checking and `Transfer-Encoding: chunked` decoding. Fixed `request_judge` in `src/lesson.rs` to include `"model": "local-fast"` and updated `judge_json` to strip `<think>...</think>` blocks. Applied word-budget / hearing-clamp only to `punctuate` mode (not `answer` mode).
- `src/keyboard.rs`: Merged `learned-glossary.txt` into `load_glossary_name_terms` (so local near-miss repairs honor learned terms too), eliminated duplicate glossary reads per live HUD update, standardized XDG config path resolution via `whisper_config_dir`, and fixed `parse_commands_config` / `fix_punctuation_spacing` to preserve trailing spaces in command replacements like `bullet point = \n- `.
- `src/dataset.rs`, `src/app.rs`, `src/keyboard.rs`: Added `dataset::discard_flushed_audio` and called it on every abandoned, empty, or error flush; switched flush-time dataset copying to `dataset::copy_if_enabled` so opt-out runs allocate zero dataset buffers; excluded spoken Q&A `answer` passes from NeMo dataset recording; and cleaned up orphan `.wav` files if `manifest.jsonl` append fails.
- `src/style.css`, `src/app.rs`: Restored a built-in Noctalia top-dropdown fallback stylesheet in `src/style.css` (was 0 bytes in `51dea66`), emitted Noctalia `"refining"` state when entering the refine pass, hardened `XDG_RUNTIME_DIR` / `HOME` path fallbacks with a PID-scoped atomic temp file, and updated HUD tests.

## Why it mattered
- Under `llama-swap` on `:8080`, omitting `"model"` in `src/lesson.rs::request_judge` caused every grammar/learning judge call to fail with HTTP 400, and raw HTTP/1.1 parsing needed chunked-encoding tolerance for Go's reverse proxy.
- Recording spoken Q&A answers into `manifest.jsonl` would pair question audio with answer prose and poison NeMo fine-tuning data, while abandoned flushes leaked up to 8 × 9.6 MiB in `dataset::STASH`.
- An empty `src/style.css` broke default styling whenever `whisper-overlay overlay` was launched without `--style`.

## Gotchas / pitfalls
- Do not modify `Cargo.toml` / `Cargo.lock` without updating `cargoHash` in `nix/packages/whisper-overlay.nix`.
- `parse_commands_config` must not call `.trim()` on the entire line before `split_once('=')`, or intentional trailing spaces in replacements like `bullet point = \n- ` are silently dropped.
- `XDG_CONFIG_HOME` / `XDG_RUNTIME_DIR` set to an empty string must fall back to defaults per the XDG spec rather than resolving relative paths against CWD.

## Verification
- `cargo test --bin whisper-overlay -- --test-threads=8`: 144 passed, 0 failed (7 new tests covering chunked/status HTTP parsing, judge `local-fast` routing and `<think>` stripping, merged learned-glossary name filtering, trailing-space spoken commands, dataset discard & manifest-error WAV cleanup, and Noctalia HUD state JSON clipping).
- `cargo clippy --all-targets`: 0 warnings in all touched and consolidated code.
- `cargo build --release --bin whisper-overlay`: clean release build.
