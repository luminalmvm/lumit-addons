# Depth Anything V3 Large

The Depth effect uses this to guess how far away every pixel is, the same as Small and
Base. It is the largest and most accurate of the three, and the slowest. When more than
one is installed, the largest runs.

The weights are CC BY-NC 4.0, so this pack is for non-commercial use only. It sets
`non_commercial`, Lumit asks before installing it, and it is format 2 so builds that
cannot ask leave it out.

The files are the ONNX export from the `onnx-community/depth-anything-v3-large` model
page, pinned to one revision. That export was made from the first Large release,
`depth-anything/DA3-LARGE`, which is where the licence comes from. The later
`DA3-LARGE-1.1` is Apache-2.0, but there is no export of it from the same source yet.

The weights sit in two files. `model.onnx` is the graph and `model.onnx_data` holds the
numbers, and the graph finds them by that name, so both stay together in the folder.

| Tensor | Shape | Notes |
| --- | --- | --- |
| `pixel_values` | [1, 1, 3, h, w] | ImageNet mean and std, h and w multiples of 14, 504 on the long side |
| `predicted_depth` | [1, 1, h, w] | a distance, bigger is further, relative to this frame only |

Lumit reads the plane as one over the distance, so nearer is larger. The model's other
outputs (confidence, camera pose) are not used.
