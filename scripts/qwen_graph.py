"""ONNX operators shared by Qwen3 speech recognition and forced alignment."""

import math
import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper
import torch


class Graph:
    def __init__(self, weights):
        self.weights = weights
        self.nodes = []
        self.params = []
        self.inputs = []
        self.outputs = []

    def node(self, op, *args, **attrs):
        dest = f"v{len(self.nodes)}"
        self.nodes.append(h.make_node(op, args, [dest], **attrs))
        return dest

    def const(self, value):
        name = f"p{len(self.params)}"
        if isinstance(value, torch.Tensor):
            value = value.numpy()
        self.params.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def feed(self, name, shape, dtype=T.FLOAT):
        self.inputs.append(h.make_tensor_value_info(name, dtype, shape))
        return name

    def output(self, x, name, shape):
        self.nodes.append(h.make_node("Identity", [x], [name]))
        self.outputs.append(h.make_tensor_value_info(name, T.FLOAT, shape))

    def save(self, path):
        graph = h.make_graph(
            self.nodes, path.stem, self.inputs, self.outputs, self.params
        )
        model = h.make_model(
            graph,
            opset_imports=[h.make_opsetid("", 17), h.make_opsetid("com.microsoft", 1)],
            ir_version=9,
        )
        onnx.save(model, path)
        onnx.checker.check_model(str(path))

    def reshape(self, x, *shape):
        return self.node("Reshape", x, self.const(list(shape)))

    def perm(self, x, *perm):
        return self.node("Transpose", x, perm=perm)

    def half(self, w):
        return self.node("Cast", self.const(w.half().contiguous()), to=T.FLOAT)

    def linear(self, x, key, *, packed=False):
        w = self.weights[key + ".weight"]
        if packed:
            n, k = w.shape
            assert k % 32 == 0
            pieces, scales = [], []
            for part in w.split(1024):
                data = part.float().reshape(-1, k // 32, 32)
                scale = (data.abs().amax(-1) / 7).clamp(min=1e-10)
                u = (data / scale.unsqueeze(-1)).round().add_(8).clamp_(0, 15).byte()
                pieces.append(u[:, :, ::2] | (u[:, :, 1::2] << 4))
                scales.append(scale)
            y = self.node(
                "MatMulNBits",
                x,
                self.const(torch.cat(pieces)),
                self.const(torch.cat(scales).flatten()),
                domain="com.microsoft",
                bits=4,
                block_size=32,
                K=k,
                N=n,
            )
        else:
            y = self.node("MatMul", x, self.half(w.T))
        if key + ".bias" in self.weights:
            y = self.node("Add", y, self.const(self.weights[key + ".bias"].float()))
        return y

    def attention(self, q, k, v, mask, d):
        scores = self.node("MatMul", q, self.perm(k, 0, 2, 1))
        logits = self.node("Mul", scores, self.const(np.float32(1 / math.sqrt(d))))
        probs = self.node("Softmax", self.node("Add", logits, mask), axis=-1)
        return self.perm(self.node("MatMul", probs, v), 1, 0, 2)

    def norm(self, x, prefix):
        w = self.const(self.weights[prefix + ".weight"].float())
        if prefix + ".bias" in self.weights:
            b = self.const(self.weights[prefix + ".bias"].float())
            return self.node("LayerNormalization", x, w, b, epsilon=1e-5)
        square = self.node("ReduceMean", self.node("Mul", x, x), axes=[-1])
        rms = self.node("Sqrt", self.node("Add", square, self.const(np.float32(1e-6))))
        return self.node("Mul", w, self.node("Div", x, rms))

    def gelu(self, x):
        a = self.node("Erf", self.node("Mul", x, self.const(np.float32(2**-0.5))))
        b = self.node("Mul", x, self.const(np.float32(0.5)))
        return self.node("Mul", b, self.node("Add", a, self.const(np.float32(1))))


def encoder(weights, config, path):
    g = Graph(weights)
    width = config["d_model"]
    heads = config["encoder_attention_heads"]
    d = width // heads
    audio = "thinker.audio_tower."
    x = g.feed("mel", ["chunks", 1, 128, 100])
    indices = g.feed("positions", ["frames"], T.INT64)
    mask = g.feed("mask", ["frames", "frames"])
    for i in range(1, 4):
        k = audio + f"conv2d{i}"
        x = g.gelu(
            g.node(
                "Conv",
                x,
                g.const(weights[k + ".weight"].float()),
                g.const(weights[k + ".bias"].float()),
                strides=[2, 2],
                pads=[1, 1, 1, 1],
            )
        )
    x = g.linear(g.reshape(g.perm(x, 0, 3, 1, 2), -1, 13, 480 * 16), audio + "conv_out")
    inc = math.log(10000) / (width // 2 - 1)
    pos = torch.arange(13)[:, None] * torch.exp(-inc * torch.arange(width // 2).float())
    x = g.node("Add", x, g.const(torch.cat([pos.sin(), pos.cos()], -1)))
    x = g.node("Gather", g.reshape(x, -1, width), indices)
    for i in range(config["encoder_layers"]):
        layer = audio + f"layers.{i}."
        y = g.norm(x, layer + "self_attn_layer_norm")
        q, k, v = [
            g.perm(
                g.reshape(
                    g.linear(y, layer + "self_attn." + a + "_proj"), -1, heads, d
                ),
                1,
                0,
                2,
            )
            for a in "qkv"
        ]
        y = g.reshape(g.attention(q, k, v, mask, d), -1, width)
        x = g.node("Add", x, g.linear(y, layer + "self_attn.out_proj"))
        y = g.norm(x, layer + "final_layer_norm")
        x = g.node(
            "Add", x, g.linear(g.gelu(g.linear(y, layer + "fc1")), layer + "fc2")
        )
    x = g.norm(x, audio + "ln_post")
    x = g.linear(g.gelu(g.linear(x, audio + "proj1")), audio + "proj2")
    g.output(x, "encoded", ["frames", config["output_dim"]])
    g.save(path)


def decoder(weights, config, path, alignment):
    g = Graph(weights)
    t = config["text_config"]
    width = t["hidden_size"]
    layers = t["num_hidden_layers"]
    assert t["head_dim"] == 128 and t["num_attention_heads"] == 16
    assert t["num_key_value_heads"] == 8 and t["rope_theta"] == 1000000
    pre = g.feed("prefix", ["pre"], T.INT64)
    audio = g.feed("audio", ["frames", width])
    post = g.feed("suffix", ["post"], T.INT64)
    cos = g.feed("cos", ["steps", 128])
    sin = g.feed("sin", ["steps", 128])
    mask = g.feed("mask", ["steps", "total"])
    read = g.feed("read", ["slots"], T.INT64)
    if not alignment:
        past = g.feed("past", [layers * 2, 8, "before", 128])
    cache = []
    tok = g.const(weights["thinker.model.embed_tokens.weight"].half())

    def embed(ids):
        return g.node("Cast", g.node("Gather", tok, ids), to=T.FLOAT)

    x = g.node("Concat", embed(pre), audio, embed(post), axis=0)
    rotate = g.const(np.r_[64:128, 0:64].astype(np.int64))
    sign = g.const(np.repeat(np.array([-1, 1], dtype=np.float32), 64))
    repeat = g.const(np.repeat(np.arange(8, dtype=np.int64), 2))
    for i in range(layers):
        layer = f"thinker.model.layers.{i}."

        def linear(hid, key):
            return g.linear(hid, layer + key, packed=not alignment)

        y = g.norm(x, layer + "input_layernorm")
        states = []
        for j, a in enumerate("qkv"):
            heads = 16 if j == 0 else 8
            f = g.reshape(linear(y, "self_attn." + a + "_proj"), -1, heads, 128)
            if j < 2:
                f = g.norm(f, layer + "self_attn." + a + "_norm")
            f = g.perm(f, 1, 0, 2)
            if j < 2:
                r = g.node("Mul", g.node("Gather", f, rotate, axis=2), sign)
                f = g.node("Add", g.node("Mul", f, cos), g.node("Mul", r, sin))
            if j:
                if not alignment:
                    prev = g.node("Gather", past, g.const(np.int64(len(cache))))
                    f = g.node("Concat", prev, f, axis=1)
                    cache.append(g.node("Unsqueeze", f, g.const([0])))
                f = g.node("Gather", f, repeat)
            states.append(f)
        y = g.reshape(g.attention(*states, mask, 128), -1, 2048)
        x = g.node("Add", x, linear(y, "self_attn.o_proj"))
        y = g.norm(x, layer + "post_attention_layernorm")
        gate = linear(y, "mlp.gate_proj")
        gate = g.node("Mul", gate, g.node("Sigmoid", gate))
        y = g.node("Mul", gate, linear(y, "mlp.up_proj"))
        x = g.node("Add", x, linear(y, "mlp.down_proj"))
    out = g.norm(g.node("Gather", x, read), "thinker.model.norm")
    logits = g.linear(out, "thinker.lm_head", packed=not alignment)
    if alignment:
        g.output(logits, "scores", ["slots", config["classify_num"]])
        g.output(out, "hidden", ["slots", width])
    else:
        indices = g.node("ArgMax", logits, axis=-1, keepdims=0)
        g.output(g.node("Cast", indices, to=T.FLOAT), "token", ["slots"])
        g.output(
            g.node("Concat", *cache, axis=0), "next", [layers * 2, 8, "total", 128]
        )
    g.save(path)
