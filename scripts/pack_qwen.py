"""Convert Qwen3 ASR or ForcedAligner Ultra to Lumit ONNX graphs."""

from pathlib import Path
import argparse
import gc
import json

from safetensors.torch import load_file
import torch
from qwen_graph import encoder, decoder
from speech_manifest import prepare


def dictionary(src, dest, alignment):
    from transformers import Qwen2TokenizerFast

    tok = Qwen2TokenizerFast.from_pretrained(str(src), local_files_only=True)
    vocab = json.loads((src / "vocab.json").read_bytes())
    merges = (src / "merges.txt").read_text(encoding="utf-8").splitlines()[1:]

    def encode(s):
        return tok.encode(s, add_special_tokens=False)

    if alignment:
        params = dict(
            prefix=encode("<|audio_start|>"),
            suffix=encode("<|audio_end|>"),
            stamp=encode("<timestamp>")[0],
        )
    else:
        languages = dict(
            zip(
                "zh en yue ar de fr es pt id it ko ru th vi ja tr hi ms nl sv da fi pl cs tl fa el hu mk ro".split(),
                "Chinese English Cantonese Arabic German French Spanish Portuguese Indonesian Italian Korean Russian Thai Vietnamese Japanese Turkish Hindi Malay Dutch Swedish Danish Finnish Polish Czech Filipino Persian Greek Hungarian Macedonian Romanian".split(),
            )
        )
        params = dict(
            prefix=encode(
                "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|>"
            ),
            suffix=encode("<|audio_end|><|im_end|>\n<|im_start|>assistant\n"),
            language={
                code: encode("language " + name + "<asr_text>")
                for code, name in languages.items()
            },
            stop=json.loads((src / "generation_config.json").read_bytes())[
                "eos_token_id"
            ],
        )
    (dest / "pieces.json").write_text(
        json.dumps(dict(params, model=dict(vocab=vocab, merges=merges)))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    src, dest = args.checkpoint, args.output
    dest.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((src / "config.json").read_bytes())["thinker_config"]
    alignment = "forced_aligner" in cfg["model_type"]
    dictionary(src, dest, alignment)
    torch.set_num_threads(3)
    weights = {}
    for part in sorted(src.glob("*.safetensors")):
        weights.update(load_file(part))
    for fn, conf in [(encoder, cfg["audio_config"]), (decoder, cfg)]:
        path = dest / (fn.__name__ + ".onnx")
        print(path, flush=True)
        if fn is encoder:
            fn(weights, conf, path)
        else:
            fn(weights, conf, path, alignment)
        gc.collect()
    if alignment:
        from qwen_boundary import export

        export(src, dest)
    name = (
        "qwen3-align-ultra"
        if alignment
        else {
            1024: "qwen3-asr-0-6b",
            2048: "qwen3-asr-1-7b",
        }[cfg["text_config"]["hidden_size"]]
    )
    prepare(dest, name)


if __name__ == "__main__":
    main()
