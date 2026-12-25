# GigaAM v4

[GigaAM v4](https://huggingface.co/ai-sage/GigaAM-v4) transcribes Russian,
including mixed Russian and English. The [CTC model and vocabularies](https://huggingface.co/istupakov/gigaam-v4-onnx)
and the [voice detector](https://huggingface.co/istupakov/gigaam-vad-onnx) are
MIT-licensed ONNX exports by istupakov.

The detector takes `features` and `lengths` and emits `logits`. The FP16 CTC
model takes `features` and `feature_lengths` and returns `e2e_log_probs`,
`raw_log_probs` and `encoded_lengths`. Both use 64 feature channels.
