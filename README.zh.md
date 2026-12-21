![ncnn](images/128-ncnn.png)

# uncnn

[English](README.md) | **简体中文**

![Unreal Engine 5.7](https://img.shields.io/badge/Unreal_Engine-5.7-313131.svg?style=for-the-badge&logo=unrealengine)
![Win64](https://img.shields.io/badge/platform-Win64-0078D4.svg?style=for-the-badge)
[![ncnn](https://img.shields.io/badge/ncnn-CPU_%2B_Vulkan-4078C0.svg?style=for-the-badge)](https://github.com/Tencent/ncnn/releases)
[![通过 ncnn-cuda 接入 CUDA](https://img.shields.io/badge/CUDA-via_ncnn--cuda-76B900.svg?style=for-the-badge&logo=nvidia&logoColor=white)](https://github.com/GIBEREZ/ncnn-cuda)

uncnn 是一个面向 Windows x64 的 Unreal Engine 5 插件，让你在 UE5 项目中用 [ncnn](https://github.com/Tencent/ncnn) 做本地推理。

uncnn 目前支持 CPU 和 Vulkan、CUDA（需在自定义模块中接入 [ncnn-cuda](https://github.com/GIBEREZ/ncnn-cuda)）。

用 **Piper VITS** 把中文台词合成为语音，再用 **NVIDIA Audio2Face-3D** 从语音生成面部动画。两个模型各自提供 C++ 接口、构建规则和模型资源，可以单独启用，也可以配合使用。你还可以在自己的模块中直接调用 ncnn。

使用 CUDA 时，需在 UE 模块中链接 CUDA 依赖，并在加载模型前设置 `net.opt.use_cuda = true`。内置的 Piper VITS 和 Audio2Face-3D 模块目前未启用 CUDA。

---

## 纯净版下载

[下载 uncnn 纯净版](https://github.com/GIBEREZ/uncnn/releases/latest)。源码包不包含模型业务代码、权重或 ncnn 预编译包。将 `uncnn-core-<版本号>.zip` 解压到项目的 `Plugins/` 目录，按[纯净版安装说明](Tools/Core/README.zh.md)接入自己的 ncnn 包。下文的模型示例使用完整版仓库。

要自行打包，可在 Windows 下双击 `Tools/PackageCore.cmd`，或在完整版仓库根目录使用 Python 3.9 及以上版本执行以下命令。ZIP 和 SHA-256 校验文件会生成在 `dist/` 目录。

```shell
python Tools/package_core.py
```

维护者可在干净的工作区追加 `--tag`，根据打包内容创建本地标签 `core-v<VersionName>`，使 GitHub 自动生成的源码压缩包也只含纯净版文件。工具不会自动推送标签或发布版本。

---

## 快速上手

在 UE5 C++ 项目的 `.uproject` 所在目录执行以下命令。

```shell
git clone https://github.com/GIBEREZ/uncnn.git Plugins/uncnn
```

从 [ncnn Releases](https://github.com/Tencent/ncnn/releases) 下载 Windows 预编译包，或使用自己编译的 MSVC x64 Release 版本（`/MD`）。仓库已包含两个模型的权重，ncnn 预编译包需要自行准备。

将解压后的**一个完整文件夹**复制到 `Plugins/uncnn/Source/ThirdParty/`，与 `ncnnLibrary/` 并列。下面以 Vulkan 静态包为例。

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

保留包内的头文件和全部依赖库。插件识别 `ncnn_vulkan_*` 和 `ncnn-*-windows-*` 两种目录名。包内有 `x64/` 子目录时，插件会自动从中读取文件。

两个模型默认关闭。要运行下方示例，可以在首次编译前将以下配置写入项目的 `Config/DefaultGame.ini`。

```ini
[/Script/UncnnRuntime.UncnnSettings]
bEnablePiperVits=True
bEnableAudio2Face3D=True
```

关闭编辑器，右键 `.uproject` 重新生成项目文件，选择 **Development Editor** 和 **Win64** 编译项目。更换 ncnn 包后也要重新生成项目文件并编译。

打开编辑器，在 **编辑 → 插件** 中确认已启用 **uncnn**。也可以在 **项目设置 → 插件 → uncnn** 中勾选所需模型，修改后重新编译项目。

---

## 模型

| 模型 | 输入 | 输出 | C++ 接口 |
| --- | --- | --- | --- |
| [Piper VITS](Source/Business/UncnnPiperVits/Models/) | 中文文本 | 22,050 Hz、16 位单声道 PCM | [FUncnnSpeech](Source/Business/UncnnPiperVits/Public/UncnnSpeech.h) |
| [Audio2Face-3D v2.3.1 Claire](Source/Business/UncnnAudio2Face3D/Models/) | 单声道 PCM | 每秒 30 帧，每帧 52 个 ARKit 表情权重 | [FUncnnAudio2Face3D](Source/Business/UncnnAudio2Face3D/Public/UncnnAudio2Face3D.h) |

Audio2Face-3D 优先使用 Vulkan FP32。没有可用的 Vulkan 设备或模型加载失败时，会尝试使用 CPU。

处理整段音频时，`SynthesizeFromPcm` 会自动重采样并在首尾补零。只计算一帧时，`EvaluateAudioWindow` 需要恰好 8,320 个 16 kHz 浮点采样，时长为 0.52 秒。

---

## C++ 示例

在游戏模块的 `.Build.cs` 构造函数中加入两个模型的依赖。直接依赖的模块会参与编译。只用一个模型时，在设置中选中它，并且只保留对应的依赖。

```csharp
PrivateDependencyModuleNames.AddRange(new[] { "UncnnPiperVits", "UncnnAudio2Face3D" });
```

将 Piper 输出的 PCM 直接交给 Audio2Face-3D。两个接口都是同步调用，交互式对话建议放到工作线程执行。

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

播放时按 `SampleRate` 读取 `Samples`，根据每帧的 `TimeSeconds` 将口型与声音同步。`GetArkitBlendShapeNames()` 返回的名称与 `ArkitWeights` 一一对应，可按名称映射到角色的变形目标（Morph Target）。

---

## 构建

[构建规则](Source/ThirdParty/ncnnLibrary/ncnnLibrary.Build.cs) 从同一个包中读取头文件和库。编译日志会显示实际使用的包路径。

| 包类型 | 所需文件 | 编译日志 |
| --- | --- | --- |
| 静态包 | `include/ncnn/`、`lib/ncnn.lib` 及包内依赖库 | `uncnn: static ncnn` |
| 动态包 | `include/ncnn/`、`lib/ncnn.lib` 和 `bin/ncnn.dll` | `uncnn: shared ncnn` |

静态包无需 `ncnn.dll`。使用动态包时，UE 会将 DLL 复制到插件的 `Binaries/Win64/ncnn/` 并随游戏打包。启用了 MSVC OpenMP 的版本还需要目标机器具备相应的运行库。

接入自己的模型时，可以关闭两个内置模型，在模块的 `PrivateDependencyModuleNames` 中加入 `ncnnLibrary`，包含 `<ncnn/net.h>`，通过 ncnn C++ 接口加载自己的 `.param` 和 `.bin` 文件。

---

## 第三方许可

- [ncnn](Source/ThirdParty/ncnnLibrary/LICENSE.txt)
- [NVIDIA Audio2Face-3D 开放模型许可](Source/Business/UncnnAudio2Face3D/Models/NVIDIA-Open-Model-License.pdf)
