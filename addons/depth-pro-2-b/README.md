# Depth Pro 2 B

The Depth effect uses this when its Model row is set to Depth Pro 2. It guesses how far
away every pixel is, with sharper edges than Depth Anything, and the sky reads as far.

Apple's licence allows non-commercial research and academic use only. The pack sets
`non_commercial`, Lumit asks before installing it, and it is format 2 so builds that
cannot ask leave it out.

The file is `onnx/384x672/auto_b_fp16.onnx` from the `christianengel/DepthPro2-focal-ONNX`
model page, pinned to one revision. It is an unofficial export of `apple/DepthPro2-B`
with Apple's focal length network in front, so no camera details are needed.

| Tensor | Shape | Notes |
| --- | --- | --- |
| `pixel_values` | [1, 3, 384, 672] | RGB in 0..1, not normalised, a fixed size |
| `depth_meters` | [1, 384, 672] | depth in metres, infinite for the sky |

The graph takes one size only, so every frame is stretched to 672 by 384 and the plane
stretched back. Lumit reads the plane as one over the distance, so nearer is larger and
the sky comes out as zero. The focal length the graph also returns is not used.

When it was added, DirectML would not load this graph and it ran on the processor, a
little under a second a frame.
