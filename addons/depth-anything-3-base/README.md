# Depth Anything V3 Base

The Depth effect uses this to guess how far away every pixel is, the same as Small. It
is about four times the size and its depth is more accurate, at the cost of a slower
run. If both are installed, Base is the one that runs.

The files are the ONNX export from the `onnx-community/depth-anything-v3-base` model
page, pinned to one revision. Depth Anything 3 Base carries its own Apache-2.0 licence
and is trained on public academic datasets. The `onnx-community` Large export is not
listed: it was made from the first Large release, which is CC BY-NC.

The weights sit in two files. `model.onnx` is the graph and `model.onnx_data` holds the
numbers, and the graph finds them by that name, so both stay together in the folder.

| Tensor | Shape | Notes |
| --- | --- | --- |
| `pixel_values` | [1, 1, 3, h, w] | ImageNet mean and std, h and w multiples of 14, 504 on the long side |
| `predicted_depth` | [1, 1, h, w] | a distance, bigger is further, relative to this frame only |

Lumit reads the plane as one over the distance, so nearer is larger. The model's other
outputs (confidence, camera pose) are not used.
