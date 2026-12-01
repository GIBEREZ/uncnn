#pragma once

#include "CoreMinimal.h"

/**
 * NVIDIA Audio2Face-3D v2.3.1-Claire 的显式情绪参数。
 *
 * 这些值对应模型输入向量最后 10 个情绪通道。全部为 0 时使用中性表情。
 */
struct UNCNNAUDIO2FACE3D_API FUncnnAudio2Face3DEmotion
{
    float Amazement = 0.0f;
    float Anger = 0.0f;
    float Cheekiness = 0.0f;
    float Disgust = 0.0f;
    float Fear = 0.0f;
    float Grief = 0.0f;
    float Joy = 0.0f;
    float OutOfBreath = 0.0f;
    float Pain = 0.0f;
    float Sadness = 0.0f;
};

/** 一个 Audio2Face-3D 推理结果。 */
struct UNCNNAUDIO2FACE3D_API FUncnnAudio2Face3DFrame
{
    /** 面部帧在原始音频中的时间，单位秒。 */
    double TimeSeconds = 0.0;

    /**
     * 52 个 ARKit 兼容权重，范围 0 到 1。
     * 顺序与 GetArkitBlendShapeNames() 完全一致。
     */
    TArray<float> ArkitWeights;

    /** 模型原始输出的 140 个皮肤 PCA 系数。 */
    TArray<float> SkinCoefficients;

    /** 模型原始输出的 10 个舌头 PCA 系数。 */
    TArray<float> TongueCoefficients;

    /** 15 个下颌参数。当前公开接口保留原始值，供自定义 Rig 使用。 */
    TArray<float> JawParameters;

    /** 4 个眼球参数。当前公开接口保留原始值，供自定义 Rig 使用。 */
    TArray<float> EyeRotation;

    /** 完整的 169 维模型输出。 */
    TArray<float> RawCoefficients;
};

/**
 * NVIDIA Audio2Face-3D 的 ncnn 业务接口。
 *
 * 接口使用 UE 类型。单窗口推理要求 16 kHz 浮点 PCM，整段合成由模块负责重采样。
 * 模型权重、ncnn 网络和 ARKit 后处理矩阵都从当前 Business 模块的 Models
 * 目录加载，不依赖宿主项目的其它文件。
 */
class UNCNNAUDIO2FACE3D_API FUncnnAudio2Face3D
{
public:
    static constexpr int32 SampleRate = 16000;
    static constexpr int32 WindowSamples = 8320;
    static constexpr int32 OutputFramesPerSecond = 30;
    static constexpr int32 RawCoefficientCount = 169;
    static constexpr int32 SkinCoefficientCount = 140;
    static constexpr int32 TongueCoefficientCount = 10;
    static constexpr int32 JawParameterCount = 15;
    static constexpr int32 EyeParameterCount = 4;
    static constexpr int32 ArkitWeightCount = 52;

    /** 尝试初始化模型与表情后处理资源，已加载时直接返回成功。 */
    static bool IsAvailable();

    /**
     * 计算一个 0.52 秒的推理窗口。
     *
     * AudioSamples 必须正好包含 8320 个 16 kHz 单声道浮点采样，推荐范围
     * [-1, 1]。当前接口会同步执行推理。
     */
    static bool EvaluateAudioWindow(const TArray<float>& AudioSamples,
                                    const FUncnnAudio2Face3DEmotion& Emotion,
                                    FUncnnAudio2Face3DFrame& OutFrame);

    /**
     * 将内存中的 PCM 合成为完整面部轨道。
     *
     * 输入可以为任意采样率，内部会重采样到 16 kHz。每一帧使用以当前时刻
     * 为中心的 8320 采样窗口，并在首尾补零，因此调用方不需要写临时 WAV。
     */
    static bool SynthesizeFromPcm(const TArray<int16>& MonoSamples, int32 InputSampleRate,
                                  const FUncnnAudio2Face3DEmotion& Emotion,
                                  TArray<FUncnnAudio2Face3DFrame>& OutFrames);

    /** 接收以 int32 容器存放的 PCM，饱和裁剪为 16 位后交给整段合成。 */
    static bool SynthesizeFromPcm32(const TArray<int32>& MonoSamples, int32 InputSampleRate,
                                    const FUncnnAudio2Face3DEmotion& Emotion,
                                    TArray<FUncnnAudio2Face3DFrame>& OutFrames);

    /** 返回 52 个输出通道的名称，例如 jawOpen、mouthPucker。 */
    static const TArray<FName>& GetArkitBlendShapeNames();

    /** 释放 ncnn 网络。模块卸载时也会自动调用。 */
    static void Shutdown();

private:
    static bool EvaluateWindowInternal(const float* AudioSamples, int32 AudioSampleCount,
                                       const FUncnnAudio2Face3DEmotion& Emotion, double TimeSeconds,
                                       FUncnnAudio2Face3DFrame& OutFrame);
};
