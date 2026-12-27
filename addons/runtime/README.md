# Model runtime

All model packs share ONNX Runtime 1.24.4. Lumit loads one copy when first
needed and chooses a provider for each model. The same runtime supports
CPU execution. No Python installation is needed.

Windows takes `onnxruntime.dll` and `onnxruntime_providers_shared.dll` from the NuGet
package `Microsoft.ML.OnnxRuntime.DirectML`, and `DirectML.dll` from
`Microsoft.AI.DirectML` 1.15.4. Linux takes the core and shared library from
`Microsoft.ML.OnnxRuntime.Gpu.Linux` so CUDA can be added later. The CPU package
cannot load the CUDA provider. macOS takes the library from
`Microsoft.ML.OnnxRuntime`, signed again
with Lumit's Developer ID and kept on this repository's releases, since Lumit only loads
libraries signed by its own team. It includes Core ML on Apple silicon.

On Windows and Linux the same addon includes Microsoft's
[WebGPU provider](https://pypi.org/project/onnxruntime-ep-webgpu/0.6.0/).
The wheel is a ZIP archive. Lumit extracts the native provider and notices.
It uses Vulkan through the system loader and the installed graphics driver.
For a provider update, check the minimum ONNX Runtime version and run speech
inference with the packaged library before changing the pins.

ONNX Runtime and the WebGPU provider are MIT. DirectML carries its own Microsoft
licence. The corresponding licence and notice files are installed beside the libraries.

Intel Macs get no block here, since ONNX Runtime stopped shipping an `osx-x64` build
after 1.23.

The Windows archives total 222 MiB and install about 48 MiB.

| Platform | Libraries installed |
| --- | --- |
| windows-x86_64 | onnxruntime.dll, onnxruntime_providers_shared.dll, DirectML.dll, onnxruntime_providers_webgpu.dll |
| macos-aarch64 | libonnxruntime.dylib |
| linux-x86_64 | libonnxruntime.so, libonnxruntime_providers_shared.so, libonnxruntime_providers_webgpu.so |

## Optional NVIDIA acceleration

Only an explicit install adds the CUDA 12 provider from the matching ONNX Runtime
GPU NuGet archive and the CUDA and cuDNN libraries from NVIDIA's PyPI wheels.
The archives are fetched from the publishers. The addon installs selected libraries
and licences only. A compatible NVIDIA driver is required. See the [CUDA terms](https://docs.nvidia.com/cuda/eula/index.html)
and [cuDNN terms](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/eula.html).

The platform's `cuda` block records the extra downloads and the installed size.
Lumit writes `enabled` only to the local manifest. The base and extension must
use the same ONNX Runtime release. Check both installations and removal before
updating the catalogue. Test the base on a machine without the extra libraries.
