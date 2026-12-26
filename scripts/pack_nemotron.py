"""Export the local Ultra V2 checkpoint into a Lumit Addon staging directory."""

import argparse
import gc
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper
import sentencepiece
from safetensors import safe_open
from safetensors.torch import load_file
from nemotron_fa_ultra import acoustic
import torch
from torch import nn
from nemotron_fa_ultra import NemotronForcedAligner
from nemotron_fa_ultra.hybrid import Dense, Fusion

torch.set_num_threads(3)
torch.backends.mha.set_fastpath_enabled(False)


class Part(nn.Module):
    def __init__(self, e, i, j):
        super().__init__()
        self.first = i == 0
        self.last = j == len(e.layers)
        if self.first:
            self.pre = e.pre_encode
            self.norm = e.embed_norm
            self.scale = e.xscale or 1.0
        self.blocks = e.layers[i:j]
        if self.last:
            self.final = e.final_norm
            self.out = e.out_proj

    def forward(self, x):
        if self.first:
            x = self.pre.proj(
                x.transpose(1, 2).reshape(1, -1, self.pre.proj.in_features)
            )
            x = self.norm(x * self.scale)
        for layer in self.blocks:
            x = layer(x)
        if self.last:
            x = self.final(x)
            if self.out is not None:
                x = self.out(x)
            x = x.transpose(1, 2)
        return x


class CTC(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c

    def forward(self, x, indices):
        c = self.c
        y = c.upsample(x)
        if c.use_transformer:
            skip = y
            y = c.transformer.embed_norm(
                y.transpose(1, 2) * (c.transformer.xscale or 1.0)
            )
            for b in c.transformer.layers:
                y = b(y)
            y = c.transformer.final_norm(y).transpose(1, 2)
            if c.residual:
                y = skip + c.residual_scale * y
        logits = c.decoder_layers(y).transpose(1, 2) / c.temperature
        return torch.log_softmax(logits, dim=-1)[0].index_select(-1, indices), y[
            0
        ].transpose(0, 1)


class Start(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.h = h

    def forward(self, a, b, c, d, e, f):
        return self.h(
            a, context=b, context_valid=c, curves=d, audio_valid=e, peak_relative=f
        )[0]


class End(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.h = h

    def forward(self, x, y, z):
        return self.h(
            torch.cat([x[:, :, :82], z.unsqueeze(-1), x[:, :, 83:]], -1), y, z
        )


class DenseV2(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.h = h

    def forward(self, x, h, m, ctx):
        logits, keys = self.h(x, h, m)
        return logits, self.h.word_scores(keys, ctx)


keys = ["z", "l", "d", "mask", "t", "bad", "fallback", "lo", "hi"]


class Fuse(nn.Module):
    def __init__(self, h, method):
        super().__init__()
        self.h = h
        self.method = method

    def forward(self, *args):
        b = dict(zip(keys, args))
        b["f"] = torch.zeros_like(b["d"])
        return self.h(b, self.method)[0]


def export(dest, key, model, inputs, axes, outputs):
    f = dest / (key + ".onnx")

    print("exporting", key)
    names = ["x" + str(i) for i in range(len(inputs))]
    dynamic = {
        k: {i: "d" + str(j) + "x" + str(i) for i in ax}
        for j, (k, ax) in enumerate(zip(names + outputs, axes))
    }
    model.eval().requires_grad_(False)
    torch.onnx.export(
        model,
        inputs,
        str(f),
        opset_version=18,
        dynamo=False,
        input_names=names,
        output_names=outputs,
        dynamic_axes=dynamic,
        do_constant_folding=True,
        verbose=False,
    )
    print(key, round(f.stat().st_size / 2**20, 2))
    gc.collect()


def build(root, dest):
    with torch.no_grad():
        a = NemotronForcedAligner.from_pretrained(
            root, device="cpu", dtype=torch.float32, local_files_only=True, hybrid=False
        )
        z = torch.randn

        def mb(*shape):
            return torch.ones(*shape, dtype=torch.bool)

        e = a.model.encoder
        n = len(e.layers)
        ch = e.pre_encode.proj.out_features
        factor = e.pre_encode.subsampling_factor
        mel = e.pre_encode.proj.in_features // factor
        print("dims", n, ch, factor, mel, a.model.ctc.temperature)
        for i in range(0, n, 5):
            j = min(n, i + 5)
            mod = Part(e, i, j)
            inp = z(1, mel, 30 * factor) if not i else z(1, 30, ch)
            export(
                dest,
                "enc" + str(i),
                mod,
                (inp,),
                [[2 if not i else 1], [2 if j == n else 1]],
                ["out"],
            )
        del mod, e, a.model.encoder
        gc.collect()
        export(
            dest,
            "ctc",
            CTC(a.model.ctc),
            (z(1, 1280, 48), torch.arange(14, dtype=torch.long)),
            [[2], [0], [0, 1], [0, 1]],
            ["scores", "hidden"],
        )
        export(
            dest,
            "start",
            Start(a.head),
            (z(4, 49, 91), z(4, 4, 1280), mb(4, 4), z(4, 49, 2), mb(4, 49), z(4)),
            [[0]] * 7,
            ["out"],
        )
        export(
            dest,
            "end",
            End(a.end_head),
            (z(4, 77, 98), z(4, 4, 1280), z(4, 77)),
            [[0]] * 4,
            ["out"],
        )
        ck = torch.load(
            root / "dense_boundary.pt", map_location="cpu", weights_only=True
        )
        d = Dense("word", ck["width"])
        d.load_state_dict(ck["state_dict"])
        export(
            dest,
            "dense",
            DenseV2(d),
            (z(1, 200, 80), z(1, 50, 1280), mb(1, 200), z(1, 14, 1280)),
            [[1], [1], [1], [1], [1], [1, 3]],
            ["logits", "scores"],
        )
        ck = torch.load(
            root / "adaptive_fusion.pt", map_location="cpu", weights_only=True
        )
        for i, tag in enumerate(["start", "end"]):
            m = Fusion(i, True, False)
            m.load_state_dict(ck[tag])
            t = 33 if i == 0 else 61
            export(
                dest,
                tag + "fusion",
                Fuse(m, ck[tag + "_cfg"]["method"]),
                (
                    z(4, 15),
                    z(4, t),
                    z(4, t),
                    mb(4, t),
                    z(4, t),
                    mb(4),
                    z(4),
                    z(4),
                    z(4),
                ),
                [[0]] * 10,
                ["out"],
            )


def wildcard(path, sp):
    graph = onnx.load(path)
    g = graph.graph
    gather = next(n for n in g.node if "scores" in n.output)
    gather.output[0] = "chosen"
    mask = np.zeros(sp.get_piece_size() + 1, dtype=np.float32)
    mask[[0, sp.piece_to_id("▁"), -1]] = -np.inf
    for name, value in [
        ("omit", mask),
        ("axis", np.array([1], np.int64)),
        ("unknown", np.array(0, np.int64)),
    ]:
        g.initializer.append(numpy_helper.from_array(value, name))
    g.node.extend(
        [
            helper.make_node("Add", [gather.input[0], "omit"], ["speech"]),
            helper.make_node("ReduceMax", ["speech", "axis"], ["peak"], keepdims=1),
            helper.make_node("Equal", ["x1", "unknown"], ["wildcard"]),
            helper.make_node("Where", ["wildcard", "peak", "chosen"], ["scores"]),
        ]
    )
    onnx.checker.check_model(graph)
    onnx.save(graph, path)


def prepare(root, dest):
    companion = Path(acoustic.__file__).parent
    for name in ("NeMo-LICENSE.txt", "THIRD_PARTY_NOTICES.md"):
        shutil.copyfile(companion / "licenses" / name, dest / name)
    licence = Path(__file__).resolve().parents[1] / "licences/OpenMDW-1.1.txt"
    shutil.copyfile(licence, dest / licence.name)
    shutil.copyfile(root / "README.md", dest / "model-card.md")
    source = (companion / "minimal_audio.py").read_text(encoding="utf-8")
    notice = source.split('"""', 1)[0].strip()
    if "Ryan Leary" not in notice:
        raise ValueError("Check upstream notices before exporting this version")
    (dest / "audio-notice.txt").write_bytes(
        (
            "\n".join(line.removeprefix("#").lstrip() for line in notice.splitlines())
            + "\n"
        ).encode()
    )
    with safe_open(str(root / "model.safetensors"), framework="pt") as f:
        key = next(k for k in f.keys() if k.endswith("tokenizer.model_proto"))
        proto = f.get_tensor(key).numpy().tobytes()
        fb, window = [
            f.get_tensor("perception.preprocessor.featurizer." + k)
            for k in ("fb", "window")
        ]
    sp = sentencepiece.SentencePieceProcessor(model_proto=proto)
    if sp.unk_id() != 0 or sp.get_piece_size() != 23862:
        raise ValueError("Unexpected tokenizer")
    (dest / "tokenizer.model").write_bytes(proto)
    local = load_file(root / "start_local_head.safetensors")
    dense = torch.load(
        root / "dense_boundary.pt", map_location="cpu", weights_only=True
    )
    with (dest / "features.bin").open("wb") as out:
        for value in [
            window.float(),
            fb.float(),
            acoustic._cached_hann(400),
            acoustic._mel_filterbank(acoustic.BoundaryConfig()),
            local["normalizer.mean"].float(),
            local["normalizer.std"].float(),
            dense["mean"].float(),
            dense["std"].float(),
        ]:
            np.asarray(value, dtype="<f4").tofile(out)
    wildcard(dest / "ctc.onnx", sp)


def manifest(dest):
    name = "nemotron-align-v2"
    version = "1.0"
    home = "https://huggingface.co/17slever17/Nemotron-3.5-ForcedAligner-Ultra-V2"
    downloads = []
    for f in sorted(dest.iterdir()):
        if f.name == "addon.json":
            continue
        with f.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        downloads.append(
            dict(
                url=f"https://github.com/luminalmvm/lumit-addons/releases/download/{name}-{version}/{f.name}",
                sha256=sha,
                size=f.stat().st_size,
                unpack="file",
                dest=f.name,
            )
        )
    data = dict(
        format=1,
        id=name,
        kind="model",
        name="Nemotron Word Alignment",
        version=version,
        summary="Precise word timing for transcription and corrected text",
        licence="OpenMDW-1.1",
        licence_url=home,
        homepage=home,
        size=sum(d["size"] for d in downloads),
        requires=["runtime"],
        platforms={"any": dict(downloads=downloads)},
        model=dict(task="alignment", arch="nemotron"),
    )
    (dest / "addon.json").write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=False)
    build(args.checkpoint, args.destination)
    prepare(args.checkpoint, args.destination)
    manifest(args.destination)
