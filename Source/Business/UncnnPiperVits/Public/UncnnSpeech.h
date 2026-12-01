#pragma once

#include "CoreMinimal.h"

/** 中文 Piper VITS 的 UE C++ 入口，输入文本，输出用于播放的 PCM。 */
class UNCNNPIPERVITS_API FUncnnSpeech
{
public:
    /** 此模块参与构建时，返回 true。模型文件在首次合成时加载。 */
    static bool HasPiperVits();
    /** 同步合成一句台词。成功时返回 16 位单声道 PCM，采样率为 22050 Hz。 */
    static bool SynthesizeChinese(const FString& Text, TArray<int16>& Samples, int32& SampleRate);
};
