# uncnn

面向 Unreal Engine 5 的 Windows x64 ncnn 推理插件。各业务模块提供自己的推理接口，并可通过宿主项目的插件设置独立选择是否参与构建。

## 获取与构建

将仓库克隆到 UE5 C++ 项目的 `Plugins/uncnn` 目录，再使用项目对应的 UE5 版本重新构建。

```sh
git submodule update --init --recursive
```

`ncnn/` 通过 Git 子模块引用腾讯 ncnn 源码，供查看或重新编译。插件的 Windows 构建使用仓库随附的 ncnn 头文件、导入库和运行时 DLL。ncnn 许可见 `Source/ThirdParty/ncnnLibrary/LICENSE.txt`。

## 模型业务

Piper VITS 和 Audio2Face-3D 的模型资源随仓库提供，两个业务模块默认不参与构建。在 UE5 的项目设置中勾选所需模型，保存配置并重新构建，即可将对应的业务模块和模型资源纳入项目。

| 业务 | 本地资源目录 | 所需文件 |
|---|---|---|
| Piper VITS | `Source/Business/UncnnPiperVits/Models/` | `zh_enc_p`、`zh_dp`、`zh_flow`、`zh_dec` 对应的 `.ncnn.param` 和 `.ncnn.bin`，以及 `en-word_id.bin` 和 `zh-word_id.bin` |
| Audio2Face-3D | `Source/Business/UncnnAudio2Face3D/Models/` | `audio2face3d.ncnn.param`、`audio2face3d.ncnn.bin` 和 `Audio2Face3DPostProcess.bin` |
