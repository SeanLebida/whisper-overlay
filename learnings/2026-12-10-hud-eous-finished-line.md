## What changed

- `apply_eous_design_phrase` in `keyboard.rs` now maps EOS/IOS (any case) before `design` to `EOUS design`, rewrites tokens after `spelling out` (including collapsed `IO S`), keeps bare `EOS` and `spell EOUS`, and preserves trailing punctuation on rewritten tokens.
- HUD and typing still share `dictation_corrected_plain` after Bonsai polish (`polish_after_refine` → surfaces → grammar → phrase once).
- Tests cover the 12:49 screenshot sentence, `Ios design`, unchanged bare `EOS`, and HUD plain text parity with the corrected string.

## Why it mattered

The 12:49 utterance ASR/hearing was Ios/IOS; phrase logic only handled `eos`+`design`, so the post-`Refined` HUD could still show green `eos design` and orange `EOS` while paste already carried `EOUS`.

## Gotchas / pitfalls

- `clamp_refine_hearing` stays before phrase inside `polish_after_refine`; the final phrase pass on `corrected` is idempotent and must not rewrite bare `EOS`.
- Quoted or punctuated tokens (`"IOS.`) rely on `replace_token_spelling` so periods survive on `EOUS.`
- Live partials while the key is held stay raw ASR; only the post-`Refined` line must match what ydotool types.

## Verification

- `cargo test --bin whisper-overlay -q -- --test-threads=8` (86 passed; allowed fail: `lesson::tests::judge_system_text_is_the_bonsai_prompt`).
- Release binary installed to `~/.cargo/bin/whisper-overlay`; `whisper-overlay.service` and `hud-stt-heal.timer` restarted.