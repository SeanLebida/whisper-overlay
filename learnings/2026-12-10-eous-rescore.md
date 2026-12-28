# Nemotron shim glossary rescore (EOUS)

## What changed
- `nemotron-shim/glossary_rescore.py`: slice-level openai-whisper rescore for glossary prefix tokens after Nemotron decode.
- `nemotron-shim/faster_whisper/__init__.py`: final pass (`la>3`) calls rescore before returning segments.
- `nemotron-shim/test_glossary_rescore.py`: four mocked-backend unit tests.

## Why it mattered
- Nemotron RNNT ignores `initial_prompt`; short names like EOUS arrive as Eos without acoustic evidence for the trailing letters.
- Bonsai and `clamp_refine_hearing` intentionally keep EOS when the user said EOS; decode-time bias was unavailable.
- Per-token slice rescoring can upgrade only when a local whisper pass prefers the full glossary term with better logprob.

## Gotchas / pitfalls
- Rescore runs only on the final transcriber, not realtime preview (`la<=3`).
- Requires `~/.cache/whisper/*.pt` and system `/usr/bin/python3` openai-whisper when the STT venv has no whisper module.
- Prefix matches (EOS vs EOUS) still rescore; the short-prompt run must win or long logprob must beat short to avoid changing EOS.
- At most three tokens and slices under ~100 ms are skipped; latency adds up to six tiny-whisper passes worst case.

## Verification
- `PYTHONPATH=nemotron-shim venv-nemo/bin/python nemotron-shim/test_glossary_rescore.py` → 4 passed.
- `systemctl --user restart whisper-stt-server.service` after deploy.