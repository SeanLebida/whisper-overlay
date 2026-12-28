## What changed

- `glossary_rescore.py`: subprocess whisper worker clears `PYTHONPATH`, drains stderr to `DEVNULL`, and is preferred over inline import so `venv-nemo` services load `small.en` via `/usr/bin/python3`.
- `keyboard.rs`: `apply_eous_design_phrase` runs after `clamp_refine_hearing` (including word-budget fallback) so `EOS design` types as `EOUS design`.
- `glossary.txt`: added phrase `EOUS design`.

## Why it mattered

- Nemotron heard EOS for the spoken brand; rescore never ran because the inline `whisper` import failed under the shim, and the worker subprocess could block on a full stderr pipe.
- Word-budget fallback typed raw ASR without Bonsai, so overlay-side phrase fix was required for the HUD and ydotool.

## Gotchas / pitfalls

- Hearing clamp still maps isolated `eos`↔`eous`; phrase rewrite must stay after clamp or invented letters get reverted.
- Bare `EOS` in non-`design` contexts must not change; only the `EOS`+`design` bigram rewrites.

## Verification

- `PYTHONPATH=…/nemotron-shim venv-nemo/bin/python3 -c 'from glossary_rescore import get_rescore_backend; …'` → worker backend, no `No module named whisper`.
- `cargo test --bin whisper-overlay -q -- --test-threads=8` and `nemotron-shim/test_glossary_rescore.py`.