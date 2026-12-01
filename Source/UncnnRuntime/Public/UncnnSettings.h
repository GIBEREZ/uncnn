#pragma once
#include "Engine/DeveloperSettings.h"
#include "UncnnSettings.generated.h"

// 配置写入宿主项目的 DefaultGame.ini，供下次源码构建读取。
UCLASS(Config=Game, DefaultConfig, meta=(DisplayName="uncnn"))
class UNCNNRUNTIME_API UUncnnSettings : public UDeveloperSettings
{
    GENERATED_BODY()
public:
    virtual FName GetCategoryName() const override { return TEXT("Plugins"); }

    /** 编译中文 Piper VITS 推理代码并将模型与字典加入游戏包。修改后须关闭编辑器并重新构建项目。 */
    UPROPERTY(Config, EditAnywhere, Category="Models", meta=(DisplayName="中文语音合成（Piper VITS）"))
    bool bEnablePiperVits = false;

    /** 编译 NVIDIA Audio2Face-3D v2.3.1-Claire 的 ncnn 推理代码并打包模型。修改后须重新构建项目。 */
    UPROPERTY(Config, EditAnywhere, Category="Models", meta=(DisplayName="实时面部动画（NVIDIA Audio2Face-3D）"))
    bool bEnableAudio2Face3D = false;
};
