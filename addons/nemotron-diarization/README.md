# Speaker Diarization

One optional pack serves every transcription language. It runs locally on the shared ONNX Runtime. Single-speaker transcription does not require the pack.

- [Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) estimates independent speaker activity from 128 mel bands. The offline ONNX graph takes 2,720 frames and the valid length. Lumit supplies context on both sides of each interior window.
- [SR-CorrNet](https://huggingface.co/leok7v/sr-corrnet-ss) separates only concurrent voices. The converted model takes mono audio at 16 kHz and a request for two to five voices. Keep the upstream MIT licence with the model.
- [3D-Speaker ERes2Net](https://github.com/luminalmvm/lumit-addons/releases/tag/eres2net-2024-10-14) matches voices across windows. The manifest reuses the Apache-2.0 sherpa-onnx export.

## Preparing the release

Use the [Ultra V2 checkpoint](https://huggingface.co/17slever17/Nemotron-3.5-ForcedAligner-Ultra-V2/tree/9c07ef0d53d33916f9ad57ce6765c9c20f4bf8e1) with its bundled Nemotron diarizer and the matching features.bin from the alignment pack. Install nemotron_fa_ultra 0.7.0, PyTorch, ONNX, safetensors, NumPy, SciPy, PyYAML and rotary-embedding-torch 0.9.2.

In a staging directory called SR, place the [upstream](https://github.com/dmlguq456/SR_CorrNet_SS) model.py, module.py and network.py, the MIT LICENSE and the variable speaker checkpoint and its configuration as sr.safetensors and sr.yml. Run the exporter in a separate Python process.

    python scripts/pack_diarization.py CHECKPOINT features.bin SR OUTPUT

Verify the sizes and SHA-256 hashes of the four output files against addon.json before staging the nemotron-diarization-1.0 release. Keep model binaries outside the catalogue. Regenerate index.json after changing a manifest.
