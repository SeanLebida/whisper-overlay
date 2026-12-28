## What changed

- `hud_markup_for_corrected` always paints glyphs from the corrected plain string (positional ASR colors only); `hud_plain_from_markup` unescapes Pango entities for assertions.
- On session `result`, the HUD gets an interim `apply_eous_design_phrase` markup before Bonsai returns; `UiAction::Refined` still replaces it with `dictation_corrected_plain`.
- `typing_session_id` plus `refined_hud_session_accepted` keep `Refined` and `HideWindow` tied to the dictation that queued typing when reconnect bumps `session_id`.
- `should_apply_live_model_result_to_hud` continues to block live ASR after `typing_pending` or `refined_hud_active`.

## Why it mattered

Live ASR spans kept showing raw `EOS` letters (often orange confidence) while ydotool pasted `EOUS` from `dictation_corrected_plain`. Sometimes `Refined` was dropped after `ShowWindow` incremented `session_id`, so the overlay never swapped to corrected glyphs.

## Gotchas / pitfalls

- Phrase preview on `result` is not full clear-grammar polish; wait for `Refined` for the final typed line when Bonsai edits matter.
- Do not revert `clamp_refine_hearing` hearing-guard behavior for bare `EOS` outside design/spell cues.
- HUD tests for the screenshot sentence should use `apply_eous_design_phrase` so learned clear-grammar does not rewrite `the`/`tax` in fixtures.

## Verification

- `cargo test --bin whisper-overlay -q -- --test-threads=8` (allowed fail: `lesson::tests::judge_system_text_is_the_bonsai_prompt`).
- `cargo install --path . --force` to `~/.cargo/bin/whisper-overlay`; `systemctl --user restart whisper-overlay.service hud-stt-heal.timer`.