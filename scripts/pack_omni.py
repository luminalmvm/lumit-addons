"""Convert iljab/omniASR-CTC-300M-v2 for the shared Lumit runtime."""

import argparse
import json
from pathlib import Path

import torch
from transformers import Wav2Vec2ForCTC
from speech_manifest import prepare


class Encoder(torch.nn.Module):
    def __init__(self, path):
        super().__init__()
        self.net = Wav2Vec2ForCTC.from_pretrained(
            path, local_files_only=True, attn_implementation="eager"
        ).eval()

    def forward(self, samples, symbols):
        logits = self.net(samples).logits[0].float()
        return logits.index_select(1, symbols)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    vocab = json.loads((args.checkpoint / "vocab.json").read_bytes())
    torch.set_num_threads(3)
    model = Encoder(args.checkpoint).eval()
    assert model.net.config.pad_token_id == 0 and vocab[" "] == 4
    (args.output / "vocab.json").write_text(json.dumps(vocab, sort_keys=True))
    with torch.inference_mode():
        torch.onnx.export(
            model,
            (torch.zeros(1, 32000), torch.arange(5)),
            args.output / "alignment.onnx",
            input_names=["samples", "symbols"],
            output_names=["scores"],
            dynamic_axes={
                "samples": {1: "samples_n"},
                "symbols": {0: "vocab"},
                "scores": {0: "frames", 1: "vocab"},
            },
            dynamo=False,
            opset_version=17,
        )
    prepare(args.output, "omni-align-300m")


if __name__ == "__main__":
    main()
