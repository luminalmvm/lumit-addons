import torch
from torch.nn import functional as F
from scipy.signal import firwin
from nsr_model import RotaryEmbedding
import sr_network
import onnx
import numpy as np
from onnx import helper as h, numpy_helper as arr


def constant(m, name, value):
    m.graph.initializer.append(arr.from_array(np.asarray(value), name))
    return name


def protect_short_convolution(m, j):
    i, n = next(
        (i, n) for i, n in enumerate(m.graph.node) if n.name == f"/embed/embed.{j}/Conv"
    )

    def key(s):
        return f"embed{j}_{s}"

    def c(name, v):
        return constant(m, key(name), np.array(v, dtype=np.int64))

    z = c("zero", [0])
    nodes = [
        h.make_node("Shape", [n.input[0]], [key("length")], start=2, end=3),
        h.make_node("Sub", [c("minimum", [320]), key("length")], [key("missing")]),
        h.make_node("Max", [z, key("missing")], [key("extra")]),
        h.make_node(
            "Concat", [c("before", [0] * 6), key("extra"), z], [key("pads")], axis=0
        ),
        h.make_node(
            "Pad", [n.input[0], key("pads")], [key("features")], mode="constant"
        ),
    ]
    end = h.make_node(
        "Slice", [key("result"), z, key("length"), c("axis", [2])], [n.output[0]]
    )
    n.input[0] = key("features")
    n.output[0] = key("result")
    m.graph.node.insert(i + 1, end)
    for node in reversed(nodes):
        m.graph.node.insert(i, node)


def normalize_last_hop(m):
    i, n = next(
        (i, n) for i, n in enumerate(m.graph.node) if n.name == "/ConvTranspose"
    )
    dest = n.output[0]
    n.output[0] = "ola"

    def c(name, v):
        return constant(m, name, np.array([v], dtype=np.int64))

    axis = c("time_axis", 2)
    tail = c("last_hop", -64)
    taper = constant(m, "hann_tail", np.hanning(129)[64:128].astype("f"))
    nodes = [
        h.make_node("Slice", ["ola", c("begin", 0), tail, axis], ["body"]),
        h.make_node("Slice", ["ola", tail, c("end", 2**63 - 1), axis], ["final"]),
        h.make_node("Div", ["final", taper], ["corrected"]),
        h.make_node("Concat", ["body", "corrected"], [dest], axis=2),
    ]
    for z in reversed(nodes):
        m.graph.node.insert(i + 1, z)


def fix(name):
    m = onnx.load(name)
    for node in m.graph.node:
        if node.op_type == "Transpose":
            for attr in node.attribute:
                if attr.name == "perm":
                    attr.ints[:] = [v % len(attr.ints) for v in attr.ints]
                    assert sorted(attr.ints) == list(range(len(attr.ints)))
    for j in (0, 2):
        protect_short_convolution(m, j)
    normalize_last_hop(m)
    onnx.checker.check_model(m)
    onnx.save(m, name)
    return name


def rot(self, x):
    t = (
        torch.arange(x.shape[-2], device=x.device, dtype=torch.float32)[:, None]
        * self.freqs.float()[None, :]
    )
    a, b = x[..., ::2], x[..., 1::2]
    c, s = t.cos().to(x), t.sin().to(x)
    return torch.stack((a * c - b * s, b * c + a * s), -1).flatten(-2)


def rms(self, x):
    return (
        x.float()
        * torch.rsqrt(x.float().square().mean(-1, True) + 1.1920928955078125e-7)
    ).to(x) * self.weight


class MHA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        q, k, v = [
            a.reshape(a.shape[0], a.shape[1], 4, 32).transpose(1, 2) for a in args
        ]
        return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)

    @staticmethod
    def symbolic(g, q, k, v):
        return g.op(
            "com.microsoft::MultiHeadAttention", q, k, v, num_heads_i=4
        ).setType(q.type())


def att(self, x, attn_mask=None):
    q, k, v = self.get_qkv(x)
    if self.rope is not None:
        q, k = self.apply_rope(q, k)
    return self.aggregate_heads(
        MHA.apply(
            *[p.transpose(1, 2).reshape(x.shape[0], x.shape[1], 128) for p in (q, k, v)]
        )
    )


class Export(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.register_buffer(
            "fir",
            torch.tensor(firwin(41, 0.5, window=("kaiser", 5.0)), dtype=torch.float32)[
                None, None
            ],
        )
        self.register_buffer("patch", torch.eye(9).reshape(9, 1, 3, 3))
        w = torch.hann_window(128).sqrt()
        b = torch.fft.rfft(torch.eye(128), dim=1).T
        a = torch.cat([b.real, b.imag]) * w / 8
        self.register_buffer("dft", a[:, None])
        d = a.clone()
        d[[0, 64, 65, 129]] *= 0.5
        self.register_buffer("inv", d[:, None])
        self.register_buffer("pe", m.sinusoids(65, 128)[None, None])
        self.register_buffer("pt", m.spk_split.pe_tf[:, :1, :64].contiguous())
        self.register_buffer("pf", m.spk_split.pe_tf[:1, :, 64:].contiguous())
        m.half()

    def forward(self, wave, speakers):
        m = self.m
        z = F.conv1d(wave[:, None], self.fir, padding=20, stride=2)
        z = z / (((z - z.mean()).square().sum() / (z.shape[-1] - 1)).sqrt() + 1e-8)
        s = F.conv1d(F.pad(z, (64, 64), "reflect"), self.dft, stride=64)
        r, i = s[:, :65, None, :].transpose(1, 2), s[:, 65:, None, :].transpose(1, 2)
        pr = F.conv2d(r, self.patch, padding=1)
        pi = F.conv2d(i, self.patch, padding=1)
        scale = torch.sqrt((r.square() + i.square()).mean(-1, True) + 1e-12)
        x, y, u, v = r / scale, i / scale, pr / scale, pi / scale
        den = torch.sqrt(torch.sqrt(x * x + y * y) * torch.sqrt(u * u + v * v) + 1e-12)
        h = (
            torch.stack(((x * u + y * v) / den, (y * u - x * v) / den), 2)
            .flatten(1, 2)
            .transpose(2, 3)
        )
        h = m.encoder.layer_norm(
            m.encoder.embed(h.to(m.spk_split.spk_query)).permute(0, 2, 3, 1)
        )
        h = m.enc_block(h + self.pe.to(h))
        p = m.spk_split
        kv = p.layernorm(h)
        kv = torch.cat(
            (kv[..., :64] + self.pt[: h.shape[1]].to(h), kv[..., 64:] + self.pf.to(h)),
            -1,
        )
        a = p.dec(p.spk_query, kv.reshape(1, -1, 128)).float()
        a = a[:, 1 : 1 + speakers[0].long()]
        a = (a / (a.square().sum(-1, True).sqrt() + 1e-8)).to(h)
        h = m.layernorm(p.split(h, a))
        d = m.decoder_forward(h)[0]
        mask = m.filter_estim.mask(d).float()
        a, b = mask[..., 0].transpose(-1, -2), mask[..., 1].transpose(-1, -2)
        spec = torch.cat(((a * pr - b * pi).sum(1), (a * pi + b * pr).sum(1)), 1)
        v = F.conv_transpose1d(spec, self.inv, stride=64)[:, :, 64 : 64 + z.shape[-1]]
        return F.conv_transpose1d(
            v, 2 * self.fir, padding=20, stride=2, output_padding=1
        )[:, 0, : wave.shape[1]]


def export(m, folder):
    torch.nn.RMSNorm.forward = rms
    RotaryEmbedding.rotate_queries_or_keys = rot
    for block in (m.enc_block, m.dec_block):
        for t in block:
            for s in t.time_block.modules():
                if isinstance(s, sr_network.MultiHeadSelfAttention):
                    s.forward = att.__get__(s)
    for s in m.modules():
        if isinstance(s, RotaryEmbedding):
            s.freqs.requires_grad_(False)
    net = Export(m).eval()
    name = folder / "sr-corrnet.onnx"
    torch.onnx.export(
        net,
        (torch.randn(1, 4352), torch.tensor([2.0])),
        name,
        dynamo=False,
        opset_version=17,
        input_names=["wave", "speakers"],
        output_names=["tracks"],
        dynamic_axes={
            "wave": {1: "samples"},
            "tracks": {0: "speakers_out", 1: "samples"},
        },
    )

    name = fix(name)
    return name
