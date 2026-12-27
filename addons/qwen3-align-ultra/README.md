# Qwen3 ForcedAligner Ultra

[Qwen3 ForcedAligner Ultra](https://huggingface.co/17slever17/Qwen3-ForcedAligner-Ultra) provides word timing with local acoustic refinement, including Cantonese. It uses the shared ONNX Runtime add-on.

Use checkpoint `fa80cacbd5bd0e1c1513103395f5012e63d0fd07`.

Run `python scripts/pack_qwen.py CHECKPOINT OUTPUT` on the downloaded checkpoint with PyTorch, Transformers, safetensors, NumPy and ONNX installed. The conversion also requires the checkpoint’s `qwen_fa_ultra` 0.1.1 companion wheel for the local boundary head.

Compare the generated `addon.json` against the catalogue before releasing the graphs and notice. Shared files and licences are pinned separately in the manifest.
