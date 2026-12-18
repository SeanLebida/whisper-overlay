## What changed

`src/app.rs` pins the dictation caption to a fixed 52-character column (`width_chars` and `max_width_chars` via `hud_caption_width_chars`), turns off horizontal expand on `main_box` and `live_text`, and tracks `session_max_height` so the HUD window only grows during one dictation. `bump_hud_layout_height_if_grown` measures the main box after markup updates; height resets on `Connected`, `HideWindow`, and `Disconnected` when not typing.

## Why it mattered

Partial ASR text reflowed the panel as words arrived, so the bottom-anchored HUD jumped even when the spoken content was stable. A fixed column width and monotonic height keep the caption readable while Mod+R is held.

## Gotchas / pitfalls

Do not reintroduce a per-frame `queue_draw` tick; layout changes already call `queue_resize` on visible updates. Reset height only on session boundaries listed above, not on every partial, or short lines will leave empty vertical space. Bottom anchor and the 200px margin behavior are unchanged.

## Verification

`unset GIT_DIR GIT_WORK_TREE` then `cargo test --bin whisper-overlay -q -- --test-threads=8`: 112 passed; only allowed failure `lesson::tests::judge_system_text_is_the_bonsai_prompt`. No repo lint target.