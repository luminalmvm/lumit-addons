"""Package the optional Ultra acoustic boundary head as an ONNX session."""

import numpy as np
import torch
from qwen_fa_ultra.features import _mel_filterbank
from qwen_fa_ultra.head import decode_offsets, load_local_head


class Boundary(torch.nn.Module):
    def __init__(self, path):
        super().__init__()
        self.head, stats, _ = load_local_head(path)
        self.mean = torch.tensor(stats.mean)
        self.std = torch.tensor(stats.std)
        self.mel = torch.tensor(_mel_filterbank(16000, 512, 80)).T
        self.window = torch.tensor(np.hanning(400), dtype=torch.float32)
        dft = torch.fft.rfft(torch.eye(400), n=512)
        self.dft = torch.cat([dft.real, dft.imag], 1)

    def forward(self, samples, centers, hidden):
        starts = centers[:, None] + torch.arange(-20, 21)[None, :] * 160
        ix = starts[:, :, None] + torch.arange(-200, 200)[None, None, :]
        frames = samples[ix.clamp(0, samples.shape[0] - 1)]
        frames = frames * ((ix >= 0) & (ix < samples.shape[0])).float() * self.window
        rms = (frames.square().mean(-1, keepdim=True) + 1e-6).sqrt().log()
        power = (frames @ self.dft).reshape(-1, 41, 2, 257).square().sum(2)
        mel = (power @ self.mel).clamp(min=1e-6).log()
        mag = power.sqrt()
        spectrum = mag.clamp(min=1e-6).log()
        bands = (spectrum - spectrum.mean(-1, keepdim=True))[:, :, 1:].reshape(
            -1, 41, 4, 64
        )
        diff = (bands[:, 1:] - bands[:, :-1]).abs().mean(-1)
        flux = (mag[:, 1:] - mag[:, :-1]).relu().sum(-1, keepdim=True)
        flux = flux / (mag[:, :-1].sum(-1, keepdim=True) + 1e-6)

        def prepend(x):
            return torch.cat([torch.zeros_like(x[:, :1]), x], 1)

        feats = torch.cat(
            [
                mel,
                rms,
                prepend(rms[:, 1:] - rms[:, :-1]),
                prepend(flux),
                prepend(diff),
                torch.cat([diff, torch.zeros_like(diff[:, :1])], 1),
            ],
            -1,
        )
        feats = (feats - self.mean) / self.std
        mid = hidden.reshape(-1, 2, 1024).mean(1)
        pad = torch.zeros_like(mid[:1])
        around = torch.stack(
            [mid, torch.cat([pad, mid[:-1]]), torch.cat([mid[1:], pad])], 1
        )
        indices = torch.arange(centers.shape[0])
        slots = indices // 2
        context = torch.cat([hidden[:, None, :], around[slots]], 1)
        ones = torch.ones_like(indices)
        mask = torch.stack([ones, ones, slots > 0, slots + 1 < mid.shape[0]], 1).float()
        values = self.head(feats, context, mask, indices % 2)
        return decode_offsets(values["boundary_logits"])


def export(src, dest):
    torch.backends.mha.set_fastpath_enabled(False)
    model = Boundary(src / "local_head").eval()
    with torch.inference_mode():
        torch.onnx.export(
            model,
            (torch.zeros(32000), torch.arange(8) * 1280, torch.zeros(8, 1024)),
            dest / "boundary.onnx",
            input_names=["samples", "centers", "hidden"],
            output_names=["offsets"],
            dynamic_axes={
                "samples": {0: "length"},
                "centers": {0: "edges"},
                "hidden": {0: "edges"},
                "offsets": {0: "edges"},
            },
            opset_version=17,
            dynamo=False,
        )
