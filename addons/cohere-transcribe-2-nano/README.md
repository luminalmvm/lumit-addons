# Cohere Transcribe 2.0 Nano

[Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) transcribes speech with word timing.
This pack uses INT8 weights based on the
[ONNX Community export](https://huggingface.co/onnx-community/cohere-transcribe-2.0-nano-ONNX).
The original model and the export are Apache-2.0 licensed.

The encoder takes `input_features` with 128 mel bands and returns
`last_hidden_state` (1024 channels), `word_timestamp_logits` and
`word_boundary_logits`. The decoder takes `input_ids`, `encoder_hidden_states`,
and `past_key_values.*`, and returns `logits` and `present.*`.
The two tokenizers map transcription and alignment tokens separately.


## Preparing the release

From the repository root, use Python 3.11 or later with NumPy 2.3.5 and
ONNX 1.22.0. Choose separate cache and output directories outside the checkout.

```
python scripts/pack_cohere_nano.py <input-cache> <output-folder>
```

The converter uses pinned FP32 weights and the Q4 graph’s choice of matrices.
It writes symmetric eight-bit weights in blocks of 32 and verifies every file
against the manifest. The output folder also works with **Install from file**.

Before publishing the catalogue entry, attach the four generated
`*_int8.onnx` and `*_int8.onnx_data` files to the
`cohere-transcribe-2-nano-1.1` release. Credit Cohere and ONNX Community,
identify the INT8 conversion and include their applicable licence and notices.
Verify the published assets with
`python scripts/check.py --fetch --only cohere-transcribe-2-nano`.
