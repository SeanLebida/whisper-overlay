# STT memory bounds (preview window, flush reset, rescore cap)

## What changed
- Live Nemotron server (`~/.local/share/whisper-stt/nemotron-stt-server.py`): rolling preview window, CUDA cache release after transcribe, flush resets session buffers without tearing down the TCP session.
- `nemotron-shim/glossary_rescore.py`: RSS skip threshold, tail-truncated relisten payloads, whisper worker restart cadence.
- User unit drop-in `whisper-stt-server.service.d/50-memory.conf`: `MemoryHigh=6G`, `MemoryMax=8G`, `MemorySwapMax=1536M`.
- Tests: `test_nemotron_stt_memory.py`, extended `test_glossary_rescore.py`.

## Why it mattered
- Preview transcribed the entire growing utterance every ~250 ms and glossary rescore shipped full utterance audio to a long-lived worker, driving multi‑GB RAM and swap during long dictations.

## Gotchas / pitfalls
- Memory limits apply only after `daemon-reload` and a service restart; this land writes the drop-in only so the live server keeps running.
- Running server still serves the pre-edit Python until restarted separately.

## Verification
- `python test_nemotron_stt_memory.py` and `python nemotron-shim/test_glossary_rescore.py` from `~/.local/share/whisper-stt`.
- Confirm preview `transcribe` calls use at most `PREVIEW_WINDOW_SAMPLES` without loading the GPU model in unit tests.