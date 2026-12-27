# Orukeet

[Orukeet](https://huggingface.co/oruk/orukeet) provides additional European
languages. Oruk AI adapted NVIDIA Parakeet TDT 0.6B v3. The combined INT8
export includes the [attribution and scope](https://huggingface.co/oruk/orukeet/blob/1fb87865d4f49b9b8b805e8c70d38200a229a07d/onnx/combined-v0.1.0-int8/NOTICE.md)
and separate licences for the weights (CC BY-SA 4.0), preprocessor (CC BY 4.0)
and converter (MIT).

The preprocessor turns `waveforms` and `waveforms_lens` into `features`
and `features_lens`. The encoder takes `audio_signal` with 128 mel bands and
`length`, and returns `outputs` and `encoded_lengths`. The joint decoder takes
`encoder_outputs`, `targets`, `target_length` and `input_states_*`, and returns
`outputs`, `prednet_lengths` and `output_states_*`.

[Silero VAD v6.2.1](https://github.com/snakers4/silero-vad/tree/v6.2.1)
(MIT) helps choose split points. It takes `input`, `state` and `sr`, and
returns `output` and `stateN`.
