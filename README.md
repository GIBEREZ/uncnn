![ncnn](images/128-ncnn.png)

# uncnn

**English** | [简体中文](README.zh.md)

![Unreal Engine 5.7](https://img.shields.io/badge/Unreal_Engine-5.7-313131.svg?style=for-the-badge&logo=unrealengine)
![Win64](https://img.shields.io/badge/platform-Win64-0078D4.svg?style=for-the-badge)
[![ncnn](https://img.shields.io/badge/ncnn-CPU_%2B_Vulkan-4078C0.svg?style=for-the-badge)](https://github.com/Tencent/ncnn/releases)
[![CUDA via ncnn-cuda](https://img.shields.io/badge/CUDA-via_ncnn--cuda-76B900.svg?style=for-the-badge&logo=nvidia&logoColor=white)](https://github.com/GIBEREZ/ncnn-cuda)

uncnn brings [ncnn](https://github.com/Tencent/ncnn) inference to Unreal Engine 5 on Windows x64.

uncnn supports CPU and Vulkan with standard ncnn builds and CUDA through a custom [ncnn-cuda](https://github.com/GIBEREZ/ncnn-cuda) integration.

Use **Piper VITS** to turn Chinese dialogue into speech and **NVIDIA Audio2Face-3D** to generate facial animation from audio. Both run locally.

Each model has its own C++ API, build rules and assets. Enable either model, use both together, or call ncnn directly from your own module.

To use CUDA, link the CUDA dependencies in your UE module and set `net.opt.use_cuda = true` before loading the model. The bundled Piper VITS and Audio2Face-3D modules do not enable CUDA.

---

## Core Release

[Download uncnn Core](https://github.com/GIBEREZ/uncnn/releases/latest) for a source plugin without model modules, weights or prebuilt ncnn binaries. Extract `uncnn-core-<version>.zip` into `Plugins/` and follow the [Core installation guide](Tools/Core/README.md). The model examples below use the full repository.

To build the ZIP and SHA-256 checksum in `dist/`, run the following command from the full checkout with Python 3.9+ or double-click `Tools/PackageCore.cmd` on Windows.

```shell
python Tools/package_core.py
```

Maintainers can add `--tag` in a clean checkout to create a local `core-v<VersionName>` tag from the packaged files. This keeps GitHub's source archives model-free. The tool does not push tags or publish releases.

---

## Quick Start

From the directory containing your `.uproject`, clone the plugin into your UE5 C++ project.

```shell
git clone https://github.com/GIBEREZ/uncnn.git Plugins/uncnn
```

Download a [prebuilt ncnn package for Windows](https://github.com/Tencent/ncnn/releases) or use your own MSVC x64 Release build (`/MD`). Copy **one extracted folder** into `Plugins/uncnn/Source/ThirdParty/`, alongside `ncnnLibrary/`. The repository includes the model weights. You supply the ncnn package.

```text
Plugins/uncnn/Source/ThirdParty/
├── ncnnLibrary/
│   └── ncnnLibrary.Build.cs
└── ncnn_vulkan_20261219/
    ├── include/ncnn/
    │   ├── net.h
    │   ├── platform.h
    │   └── ...
    └── lib/
        ├── ncnn.lib
        ├── glslang.lib
        └── SPIRV.lib
```

The example uses a static Vulkan build. Keep the complete folder, including its headers and libraries. The plugin recognizes `ncnn_vulkan_*` and `ncnn-*-windows-*` and automatically selects `x64/` when present.

Both models are off by default. To try the example below, enable both before the first build in your project's `Config/DefaultGame.ini`.

```ini
[/Script/UncnnRuntime.UncnnSettings]
bEnablePiperVits=True
bEnableAudio2Face3D=True
```

Close the editor, regenerate project files from the `.uproject` and build the **Development Editor** target for **Win64**. Repeat these steps when switching ncnn packages.

In the editor, check that **uncnn** is enabled under **Edit → Plugins**. You can change the model settings under **Project Settings → Plugins → uncnn**. Rebuild the project after changing them.

---

## Models

| Model | Input | Output | C++ API |
| --- | --- | --- | --- |
| [Piper VITS](Source/Business/UncnnPiperVits/Models/) | Chinese text | 22,050 Hz mono PCM, 16-bit | [FUncnnSpeech](Source/Business/UncnnPiperVits/Public/UncnnSpeech.h) |
| [Audio2Face-3D v2.3.1 Claire](Source/Business/UncnnAudio2Face3D/Models/) | Mono PCM | 52 ARKit blend shape weights at 30 fps | [FUncnnAudio2Face3D](Source/Business/UncnnAudio2Face3D/Public/UncnnAudio2Face3D.h) |

Audio2Face-3D uses Vulkan FP32 when available and falls back to the CPU if the Vulkan model fails to load. For a complete clip, `SynthesizeFromPcm` handles resampling and padding. For a single frame, `EvaluateAudioWindow` takes exactly 8,320 float samples at 16 kHz (0.52 seconds).

---

## C++ Example

Add both model modules in your game module's `.Build.cs` constructor. Direct dependencies are always built. To use only one model, enable it in the settings and keep only its dependency.

```csharp
PrivateDependencyModuleNames.AddRange(new[] { "UncnnPiperVits", "UncnnAudio2Face3D" });
```

Pass the PCM from Piper directly to Audio2Face-3D. Both calls are synchronous. For interactive dialogue, run them on a worker thread.

```cpp
#include "UncnnSpeech.h"
#include "UncnnAudio2Face3D.h"

bool BuildDialogue(const FString& Text, TArray<int16>& Samples, int32& SampleRate,
                   TArray<FUncnnAudio2Face3DFrame>& Frames)
{
    Frames.Reset();
    if (!FUncnnSpeech::SynthesizeChinese(Text, Samples, SampleRate))
        return false;

    const FUncnnAudio2Face3DEmotion Emotion{};
    return FUncnnAudio2Face3D::SynthesizeFromPcm(Samples, SampleRate, Emotion, Frames);
}
```

Play `Samples` at `SampleRate`. Use each frame's `TimeSeconds` to synchronize `ArkitWeights` with playback. Map weights to the character's morph targets in the order returned by `GetArkitBlendShapeNames()`.

---

## Build

[The build rules](Source/ThirdParty/ncnnLibrary/ncnnLibrary.Build.cs) select headers and libraries from the same package. Check the build log for the selected path.

| Package | Required files | Build log |
| --- | --- | --- |
| Static | `include/ncnn/`, `lib/ncnn.lib` and the package's dependency libraries | `uncnn: static ncnn` |
| Shared | `include/ncnn/`, `lib/ncnn.lib` and `bin/ncnn.dll` | `uncnn: shared ncnn` |

Static builds run without `ncnn.dll`. For shared builds, Unreal copies the DLL to `Binaries/Win64/ncnn/` in the plugin and stages it with the game. Builds that use MSVC OpenMP also need its runtime on the target machine.

To use your own model, keep both bundled models disabled, add `ncnnLibrary` to your module's `PrivateDependencyModuleNames` and include `<ncnn/net.h>`. Load your `.param` and `.bin` files through the ncnn C++ API.

---

## Third-Party Licenses

- [ncnn](Source/ThirdParty/ncnnLibrary/LICENSE.txt)
- [NVIDIA Open Model License for Audio2Face-3D](Source/Business/UncnnAudio2Face3D/Models/NVIDIA-Open-Model-License.pdf)
