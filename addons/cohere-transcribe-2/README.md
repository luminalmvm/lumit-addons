# Cohere Transcribe 2.0

[Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) transcribes speech with word timing.
This pack uses Q4 weights based on the
[ONNX Community export](https://huggingface.co/onnx-community/cohere-transcribe-2.0-ONNX).
The original model and the export are Apache-2.0 licensed.

The encoder takes `input_features` with 128 mel bands and returns
`last_hidden_state` (1024 channels), `word_timestamp_logits` and
`word_boundary_logits`. The decoder takes `input_ids`, `encoder_hidden_states`,
and `past_key_values.*`, and returns `logits` and `present.*`.
The two tokenizers map transcription and alignment tokens separately.
