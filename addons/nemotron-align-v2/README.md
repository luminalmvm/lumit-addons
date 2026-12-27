# Nemotron Word Alignment

This pack converts [Nemotron 3.5 ForcedAligner Ultra V2](https://huggingface.co/17slever17/Nemotron-3.5-ForcedAligner-Ultra-V2/tree/9c07ef0d53d33916f9ad57ce6765c9c20f4bf8e1)
to ONNX opset 18. The [base model](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B)
and the checkpoint declare OpenMDW-1.1. Keep the upstream notices with the release.
No Python runtime or separate inference library is needed in Lumit.

Lumit supplies a 16 kHz mono passage and a proposed transcript. The encoder
takes 128 mel bands, padded to a multiple of eight frames. Its seven parts
pass the hidden state directly between sessions. The CTC graph accepts the
last encoder state and a vector of token IDs. It returns one log score per
requested ID and frame, and the 1280-channel hidden state. ID zero selects
the strongest speech token, excluding the unknown, separator and blank IDs.

The dense and local heads consume 10 ms acoustic features and word context.
The fusion graphs choose the word boundaries in milliseconds. The tokenizer
uses the checkpoint's SentencePiece model. The feature file contains little-endian
float32 arrays in this order.

| Data | Dimensions |
| --- | --- |
| Encoder window and filter bank | 400, 128 × 257 |
| Local window and filter bank | 400, 80 × 257 |
| Local mean and standard deviation | 91 each |
| Dense mean and standard deviation | 80 each |

## Preparing the release

Use the pinned checkpoint above, including the companion wheel in
`companion/dist/`. The exporter was tested with Python 3.11 or newer,
PyTorch 2.13.0, NumPy 2.3.5, ONNX 1.22.0, SentencePiece 0.2.2,
safetensors 0.8.0 and nemotron-fa-ultra 0.7.0. Export on CPU.

```
python scripts/pack_nemotron.py <checkpoint-directory> <new-staging-directory>
```

Compare the generated manifest with this directory's `addon.json`. Check
the exported boundaries against the original model and verify the sizes and
SHA-256 digests before publishing the files as release assets for
`nemotron-align-v2-1.0`. Keep the model assets out of Git. Run
`python scripts/check.py --fetch --only nemotron-align-v2` after publication.
