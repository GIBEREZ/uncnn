# uncnn Core

**English** | [简体中文](README.zh.md)

Source plugin for Unreal Engine 5 C++ projects on Windows x64. It provides the `ncnnLibrary` build rules and the `UncnnRuntime` module. Bring your own ncnn package and models.

## Install

1. Place the extracted folder at `Plugins/uncnn/` beside your project's `.uproject`. Check that `Plugins/uncnn/uncnn.uplugin` exists. Replace any previous plugin folder completely to avoid leftover files.
2. Extract a [Windows x64 ncnn release](https://github.com/Tencent/ncnn/releases) or use your own MSVC Release build. Copy exactly one complete `ncnn-*-windows-*` or `ncnn_vulkan_*` folder into `Plugins/uncnn/Source/ThirdParty/`. Keep `ncnnLibrary/` in place. The build selects the `x64/` subdirectory automatically when present.
3. Enable **uncnn** in the project, regenerate project files and rebuild the Win64 editor target. Repeat the last two steps after changing ncnn packages.

```text
Plugins/uncnn/
  uncnn.uplugin
  Source/ThirdParty/
    ncnnLibrary/
    ncnn_vulkan_win64/
      include/ncnn/net.h
      lib/ncnn.lib
```

Keep the entire package, including any additional static libraries. With a shared build, include `bin/ncnn.dll`. Unreal stages the DLL automatically. A static build needs no ncnn DLL.

## Use ncnn

Add the dependency in the constructor of your game module's `.Build.cs`.

```csharp
PrivateDependencyModuleNames.Add("ncnnLibrary");
```

Include `<ncnn/net.h>` in your C++ file and use the ncnn API directly. Your module handles model files and inference. See the [full repository](https://github.com/GIBEREZ/uncnn) for model integrations and the [ncnn license](Source/ThirdParty/ncnnLibrary/LICENSE.txt) for third-party notices.
