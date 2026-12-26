import argparse
from pathlib import Path
import shutil
import sys
import tempfile

import onnx
from safetensors.torch import load_file
import torch
import yaml
from nemotron_fa_ultra.minimal_sortformer import MinimalSortformer


class Turns(torch.nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        self.m = MinimalSortformer.from_pretrained(
            checkpoint, device="cpu", dtype=torch.float32
        ).eval()

    def forward(self, mel, length):
        return self.m.forward_mel(mel, length.long(), online=False)[0]


def separator(source, tmp, dest):
    for stem, output in [
        ("model", "nsr_model"),
        ("module", "nsr_module"),
        ("network", "sr_network"),
    ]:
        code = (
            (source / (stem + ".py"))
            .read_text(encoding="utf-8")
            .split("if __name__")[0]
        )
        code = code.replace("from sr_corrnet.utils.decorators import logger_wraps", "")
        code = code.replace("from .modules.module import", "from nsr_module import")
        code = code.replace("from .network import", "from sr_network import")
        (tmp / (output + ".py")).write_text(code, encoding="utf-8")
    sys.path.insert(0, str(tmp))
    from nsr_model import Model, AttractorSplit
    from sr_corrnet import export

    old = AttractorSplit.get_2d_sinusoids
    AttractorSplit.get_2d_sinusoids = lambda self, t, f, c: old(self, t, 65, c)
    try:
        model = Model(
            **yaml.safe_load((source / "sr.yml").read_bytes())["config"]["model"]
        )
    finally:
        AttractorSplit.get_2d_sinusoids = old
    model.load_state_dict(load_file(source / "sr.safetensors"))
    export(model.eval(), dest)
    shutil.copyfile(source / "LICENSE", dest / "sr-licence.txt")


def main():
    parser = argparse.ArgumentParser()
    for arg in ("checkpoint", "features", "separator", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    name = args.output / "diarization.onnx"
    with torch.no_grad():
        torch.onnx.export(
            Turns(args.checkpoint).eval(),
            (torch.randn(1, 128, 2720), torch.tensor([2720.0])),
            name,
            input_names=["mel", "length"],
            output_names=["activity"],
            opset_version=17,
            dynamo=False,
        )
        onnx.checker.check_model(name)
        shutil.copyfile(args.features, args.output / "features.bin")
        licence = Path(__file__).resolve().parents[1] / "licences/OpenMDW-1.1.txt"
        shutil.copyfile(licence, args.output / licence.name)
        with tempfile.TemporaryDirectory() as tmp:
            separator(args.separator, Path(tmp), args.output)


if __name__ == "__main__":
    main()
