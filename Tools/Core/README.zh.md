# uncnn 纯净版

[English](README.md) | **简体中文**

适用于 Windows x64 上的 Unreal Engine 5 C++ 工程，包含 `ncnnLibrary` 构建规则和 `UncnnRuntime` 运行模块。ncnn 预编译包、模型和推理业务代码均需自行提供。

## 安装

1. 将解压后的 `uncnn` 文件夹放到项目的 `Plugins/` 下，确认存在 `Plugins/uncnn/uncnn.uplugin`。从完整版切换时，请先将旧插件目录移出项目，避免残留文件。
2. 下载 [ncnn Windows x64 预编译包](https://github.com/Tencent/ncnn/releases)，或使用自己编译的 MSVC Release 包。将一个完整的 `ncnn-*-windows-*` 或 `ncnn_vulkan_*` 文件夹复制到 `Plugins/uncnn/Source/ThirdParty/` 下，与 `ncnnLibrary/` 并列。包内有 `x64/` 子目录时会自动选用。
3. 在工程中启用 **uncnn**，右键 `.uproject` 重新生成项目文件，再编译 Win64 编辑器目标。更换 ncnn 包后也要重新生成项目文件并编译。

```text
Plugins/uncnn/
  uncnn.uplugin
  Source/ThirdParty/
    ncnnLibrary/
    ncnn_vulkan_win64/
      include/ncnn/net.h
      lib/ncnn.lib
```

请保留预编译包中的全部头文件和依赖库。静态包无需 `ncnn.dll`。动态包需自带 `bin/ncnn.dll`，UE 会将它复制到插件运行目录并随游戏打包。

## 使用 ncnn

在游戏模块的 `.Build.cs` 构造函数中添加依赖。

```csharp
PrivateDependencyModuleNames.Add("ncnnLibrary");
```

在 C++ 文件中包含 `<ncnn/net.h>` 即可调用 ncnn 接口。模型文件和推理逻辑由自己的模块管理。可参考[完整版仓库](https://github.com/GIBEREZ/uncnn)中的业务示例和 [ncnn 许可](Source/ThirdParty/ncnnLibrary/LICENSE.txt)。
