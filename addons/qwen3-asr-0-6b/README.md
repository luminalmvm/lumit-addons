# Qwen3 ASR 0.6B

[Qwen3 ASR 0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) provides compact multilingual transcription with a separate word aligner. It uses the shared ONNX Runtime add-on.

Use checkpoint `5eb144179a02acc5e5ba31e748d22b0cf3e303b0`.

Run `python scripts/pack_qwen.py CHECKPOINT OUTPUT` on the downloaded checkpoint with PyTorch, Transformers, safetensors, NumPy and ONNX installed. The voice activity graph is shared with Orukeet. Voice activity selects cuts for long recordings.

Compare the generated `addon.json` against the catalogue before releasing the graphs and notice. Shared files and licences are pinned separately in the manifest.
