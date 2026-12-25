# Qwen3 ASR 1.7B

[Qwen3 ASR 1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) provides multilingual transcription with a separate word aligner. It uses the shared ONNX Runtime add-on.

Use checkpoint `7278e1e70fe206f11671096ffdd38061171dd6e5`.

Run `python scripts/pack_qwen.py CHECKPOINT OUTPUT` on the downloaded checkpoint with PyTorch, Transformers, safetensors, NumPy and ONNX installed. The voice activity graph is shared with Orukeet. Voice activity selects cuts for long recordings.

Compare the generated `addon.json` against the catalogue before releasing the graphs and notice. Shared files and licences are pinned separately in the manifest.
