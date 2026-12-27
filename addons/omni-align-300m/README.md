# Omnilingual CTC 300M v2

[Omnilingual CTC 300M v2](https://huggingface.co/iljab/omniASR-CTC-300M-v2) provides word timing for Macedonian, Malay and Persian. It uses the shared ONNX Runtime add-on.

Use checkpoint `5fa9ca6b018566a9196c8e88eab689db84b7972a`.

Run `python scripts/pack_omni.py CHECKPOINT OUTPUT` on the downloaded checkpoint with PyTorch, Transformers, safetensors, NumPy and ONNX installed.

Compare the generated `addon.json` against the catalogue before releasing the graphs and notice. Shared files and licences are pinned separately in the manifest.
