#include "UncnnSpeech.h"
#include "UncnnPiper.h"
#include "Interfaces/IPluginManager.h"
#include "Misc/Paths.h"

bool FUncnnSpeech::HasPiperVits()
{
    return true; // 此接口仅在中文 VITS 模块参与构建时可用。
}

bool FUncnnSpeech::SynthesizeChinese(const FString& Text, TArray<int16>& Samples, int32& SampleRate)
{
    // 每次调用先清空输出，保证失败时不会留下上一次的音频。
    Samples.Reset();
    SampleRate = 0;
    // 从插件安装目录定位权重和发音字典，打包后也沿用此相对路径。
    const auto Plugin = IPluginManager::Get().FindPlugin(TEXT("uncnn"));
    if (Plugin && !Text.TrimStartAndEnd().IsEmpty())
    {
        const FString Directory = FPaths::ConvertRelativePathToFull(
            Plugin->GetBaseDir() / TEXT("Source/Business/UncnnPiperVits/Models"));
        if (UncnnSynthesizePiper(Directory, Text, Samples))
        {
            SampleRate = 22050;
            return true;
        }
    }
    return false;
}
