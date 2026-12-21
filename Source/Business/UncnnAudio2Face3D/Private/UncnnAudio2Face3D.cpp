#include "UncnnAudio2Face3D.h"

#include "Containers/StaticArray.h"
#include "HAL/CriticalSection.h"
#include "HAL/PlatformMisc.h"
#include "Interfaces/IPluginManager.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"

#include <ncnn/net.h>

#if NCNN_VULKAN
#include <ncnn/gpu.h>
#endif

DEFINE_LOG_CATEGORY_STATIC(LogUncnnAudio2Face3D, Log, All);

namespace
{
    // 这些常量与原始 ONNX 的音频特征分支对应，保持转换前后的输入一致。
    constexpr float AudioFeatureScale = 8.91202831f;
    constexpr float AutoCorrelationScale = 0.0015625f;
    constexpr int32 FeatureFrameCount = 25;
    constexpr int32 FeatureCount = 32;
    constexpr int32 FeatureWindowSamples = 640;
    constexpr int32 FeatureHopSamples = 320;

    const TCHAR* ModelRelativeDirectory = TEXT("Source/Business/UncnnAudio2Face3D/Models");
    const TCHAR* NcnnParamFileName = TEXT("audio2face3d.ncnn.param");
    const TCHAR* NcnnModelFileName = TEXT("audio2face3d.ncnn.bin");
    const TCHAR* PostProcessFileName = TEXT("Audio2Face3DPostProcess.bin");

    using FAudio2Face = FUncnnAudio2Face3D;
    static_assert(FeatureWindowSamples + (FeatureFrameCount - 1) * FeatureHopSamples == FAudio2Face::WindowSamples);

    struct FRuntimeState
    {
        ncnn::Net Network;
        TArray<int32> ActiveIndices;
        TArray<double> GramFactors;
        TArray<int32> PivotRows;
        TArray<float> RHSBasis;
    };

    struct FWindowInputs
    {
        ncnn::Mat Audio{FAudio2Face::WindowSamples, 1};
        ncnn::Mat Emotion{26, 1};
        ncnn::Mat Features{FeatureCount, FeatureFrameCount, 1};
    };

    // 加载、推理和释放共享同一把锁，退出时等待正在进行的单帧推理完成。
    FCriticalSection RuntimeMutex;
    TUniquePtr<FRuntimeState> RuntimeState;
#if NCNN_VULKAN
    bool bGpuInstanceRequested = false;
#endif

    uint32 ReadUInt32(const uint8*& Cursor)
    {
        uint32 Value = 0;
        FMemory::Memcpy(&Value, Cursor, sizeof(Value));
        Cursor += sizeof(Value);
        return Value;
    }

    TArray<FName> CreateArkitNames()
    {
        TArray<FName> Names;
        Names.Reserve(FUncnnAudio2Face3D::ArkitWeightCount);

        // 此顺序对应后处理资源的通道编号及公开结果数组。
        const TCHAR* SourceNames[] = {
            TEXT("eyeBlinkLeft"),      TEXT("eyeLookDownLeft"),    TEXT("eyeLookInLeft"),
            TEXT("eyeLookOutLeft"),    TEXT("eyeLookUpLeft"),      TEXT("eyeSquintLeft"),
            TEXT("eyeWideLeft"),       TEXT("eyeBlinkRight"),      TEXT("eyeLookDownRight"),
            TEXT("eyeLookInRight"),    TEXT("eyeLookOutRight"),    TEXT("eyeLookUpRight"),
            TEXT("eyeSquintRight"),    TEXT("eyeWideRight"),       TEXT("jawForward"),
            TEXT("jawLeft"),           TEXT("jawRight"),           TEXT("jawOpen"),
            TEXT("mouthClose"),        TEXT("mouthFunnel"),        TEXT("mouthPucker"),
            TEXT("mouthLeft"),         TEXT("mouthRight"),         TEXT("mouthSmileLeft"),
            TEXT("mouthSmileRight"),   TEXT("mouthFrownLeft"),     TEXT("mouthFrownRight"),
            TEXT("mouthDimpleLeft"),   TEXT("mouthDimpleRight"),   TEXT("mouthStretchLeft"),
            TEXT("mouthStretchRight"), TEXT("mouthRollLower"),     TEXT("mouthRollUpper"),
            TEXT("mouthShrugLower"),   TEXT("mouthShrugUpper"),    TEXT("mouthPressLeft"),
            TEXT("mouthPressRight"),   TEXT("mouthLowerDownLeft"), TEXT("mouthLowerDownRight"),
            TEXT("mouthUpperUpLeft"),  TEXT("mouthUpperUpRight"),  TEXT("browDownLeft"),
            TEXT("browDownRight"),     TEXT("browInnerUp"),        TEXT("browOuterUpLeft"),
            TEXT("browOuterUpRight"),  TEXT("cheekPuff"),          TEXT("cheekSquintLeft"),
            TEXT("cheekSquintRight"),  TEXT("noseSneerLeft"),      TEXT("noseSneerRight"),
            TEXT("tongueOut"),
        };

        for (const TCHAR* Name : SourceNames)
        {
            Names.Emplace(Name);
        }

        return Names;
    }

    // 复现原始 ONNX 的 25 × 32 音频特征。相同的 Hann 窗只计算一次。
    void BuildFeatureTensor(const float* AudioSamples, ncnn::Mat& OutFeatures)
    {
        static const TStaticArray<float, FeatureWindowSamples> HannWindow = []
        {
            TStaticArray<float, FeatureWindowSamples> Values;
            for (int32 Index = 0; Index < FeatureWindowSamples; ++Index)
            {
                Values[Index] = 0.5f - 0.5f * FMath::Cos(
                    2.0f * PI * static_cast<float>(Index) / static_cast<float>(FeatureWindowSamples - 1));
            }
            return Values;
        }();

        float Window[FeatureWindowSamples];
        ncnn::Mat FeaturePlane = OutFeatures.channel(0);
        for (int32 FrameIndex = 0; FrameIndex < FeatureFrameCount; ++FrameIndex)
        {
            const float* AudioFrame = AudioSamples + FrameIndex * FeatureHopSamples;
            float Mean = 0.0f;
            for (int32 Index = 0; Index < FeatureWindowSamples; ++Index)
            {
                Mean += AudioFrame[Index] * AudioFeatureScale;
            }
            Mean /= static_cast<float>(FeatureWindowSamples);

            for (int32 Index = 0; Index < FeatureWindowSamples; ++Index)
            {
                Window[Index] = (AudioFrame[Index] * AudioFeatureScale - Mean) * HannWindow[Index];
            }

            // 保留原实现的逐滞后累加顺序，避免改变模型输入的浮点舍入。
            float* FeatureRow = FeaturePlane.row(FrameIndex);
            for (int32 Lag = 0; Lag < FeatureCount; ++Lag)
            {
                float Correlation = 0.0f;
                const int32 CorrelationLength = FeatureWindowSamples - Lag;
                for (int32 Index = 0; Index < CorrelationLength; ++Index)
                {
                    Correlation += Window[Index] * Window[Index + Lag];
                }
                FeatureRow[Lag] = Correlation * AutoCorrelationScale;
            }
        }
    }

    bool PrepareInputs(const FUncnnAudio2Face3DEmotion& Emotion, FWindowInputs& Inputs)
    {
        if (Inputs.Audio.empty() || Inputs.Emotion.empty() || Inputs.Features.empty())
        {
            UE_LOG(LogUncnnAudio2Face3D, Error, TEXT("无法分配 Audio2Face-3D 输入张量。"));
            return false;
        }

        // 跳过训练集的 16 个隐式情绪通道，按模型顺序填写 10 个显式情绪值。
        constexpr int32 ImplicitChannelCount = 16;
        const float Values[] = {Emotion.Amazement, Emotion.Anger, Emotion.Cheekiness, Emotion.Disgust,
                                Emotion.Fear, Emotion.Grief, Emotion.Joy, Emotion.OutOfBreath,
                                Emotion.Pain, Emotion.Sadness};
        float* Dest = Inputs.Emotion;
        FMemory::Memzero(Dest, ImplicitChannelCount * sizeof(float));
        for (int32 Index = 0; Index < UE_ARRAY_COUNT(Values); ++Index)
        {
            if (!FMath::IsFinite(Values[Index]))
            {
                UE_LOG(LogUncnnAudio2Face3D, Warning, TEXT("Audio2Face-3D 情绪参数包含无效数值。"));
                return false;
            }
            Dest[ImplicitChannelCount + Index] = FMath::Clamp(Values[Index], 0.0f, 1.0f);
        }
        return true;
    }

    bool FactorArkitMatrix(FRuntimeState& State)
    {
        const int32 Dimension = State.ActiveIndices.Num();
        State.PivotRows.SetNumUninitialized(Dimension);

        // 系数矩阵对每帧都相同。保留选主元顺序和消元系数，逐帧只更新右侧向量。
        for (int32 Column = 0; Column < Dimension; ++Column)
        {
            int32 PivotRow = Column;
            double PivotMagnitude = FMath::Abs(State.GramFactors[Column * Dimension + Column]);
            for (int32 Row = Column + 1; Row < Dimension; ++Row)
            {
                const double Candidate = FMath::Abs(State.GramFactors[Row * Dimension + Column]);
                if (Candidate > PivotMagnitude)
                {
                    PivotMagnitude = Candidate;
                    PivotRow = Row;
                }
            }
            if (!FMath::IsFinite(PivotMagnitude) || PivotMagnitude < 1.0e-7)
            {
                return false;
            }

            State.PivotRows[Column] = PivotRow;
            double* UpperRow = State.GramFactors.GetData() + Column * Dimension;
            if (PivotRow != Column)
            {
                double* SwapRow = State.GramFactors.GetData() + PivotRow * Dimension;
                for (int32 Index = Column; Index < Dimension; ++Index)
                {
                    Swap(UpperRow[Index], SwapRow[Index]);
                }
            }

            for (int32 Row = Column + 1; Row < Dimension; ++Row)
            {
                double* LowerRow = State.GramFactors.GetData() + Row * Dimension;
                const double Factor = LowerRow[Column] / UpperRow[Column];
                LowerRow[Column] = Factor;
                for (int32 Index = Column + 1; Index < Dimension; ++Index)
                {
                    LowerRow[Index] -= Factor * UpperRow[Index];
                }
            }
        }
        return true;
    }

    bool SolveArkitWeights(const FRuntimeState& State, const float* SkinCoefficients, TArray<float>& OutWeights)
    {
        const int32 Dimension = State.ActiveIndices.Num();
        double Solution[FAudio2Face::ArkitWeightCount];

        for (int32 Row = 0; Row < Dimension; ++Row)
        {
            const float* Basis = State.RHSBasis.GetData() + Row * FAudio2Face::SkinCoefficientCount;
            double Sum = 0.0;
            for (int32 Coefficient = 0; Coefficient < FAudio2Face::SkinCoefficientCount; ++Coefficient)
            {
                Sum += static_cast<double>(Basis[Coefficient]) * SkinCoefficients[Coefficient];
            }
            Solution[Row] = Sum;
        }

        for (int32 Column = 0; Column < Dimension; ++Column)
        {
            const int32 PivotRow = State.PivotRows[Column];
            if (PivotRow != Column)
            {
                Swap(Solution[Column], Solution[PivotRow]);
            }
            for (int32 Row = Column + 1; Row < Dimension; ++Row)
            {
                Solution[Row] -= State.GramFactors[Row * Dimension + Column] * Solution[Column];
            }
        }

        for (int32 Row = Dimension - 1; Row >= 0; --Row)
        {
            const double* UpperRow = State.GramFactors.GetData() + Row * Dimension;
            double Value = Solution[Row];
            for (int32 Column = Row + 1; Column < Dimension; ++Column)
            {
                Value -= UpperRow[Column] * Solution[Column];
            }
            Solution[Row] = Value / UpperRow[Row];
            if (!FMath::IsFinite(Solution[Row]))
            {
                return false;
            }
        }

        OutWeights.Init(0.0f, FAudio2Face::ArkitWeightCount);
        for (int32 Row = 0; Row < Dimension; ++Row)
        {
            OutWeights[State.ActiveIndices[Row]] = FMath::Clamp(static_cast<float>(Solution[Row]), 0.0f, 1.0f);
        }
        return true;
    }

    bool LoadPostProcessData(const FString& FilePath, FRuntimeState& State)
    {
        TArray<uint8> FileData;
        if (!FFileHelper::LoadFileToArray(FileData, *FilePath))
        {
            UE_LOG(LogUncnnAudio2Face3D, Error, TEXT("无法读取 Audio2Face-3D 后处理数据：%s"), *FilePath);
            return false;
        }

        constexpr int32 SignatureSize = 8;
        constexpr int32 HeaderSize = SignatureSize + 5 * sizeof(uint32);
        constexpr int32 PoseCount = FAudio2Face::ArkitWeightCount;
        constexpr int32 ShapeCount = FAudio2Face::SkinCoefficientCount;
        constexpr int32 PoseBytes = PoseCount * sizeof(int32);
        constexpr int32 GramBytes = PoseCount * PoseCount * sizeof(float);
        constexpr int32 BasisBytes = PoseCount * ShapeCount * sizeof(float);
        if (FileData.Num() < HeaderSize || FMemory::Memcmp(FileData.GetData(), "A2F3D001", SignatureSize) != 0)
        {
            UE_LOG(LogUncnnAudio2Face3D, Error, TEXT("Audio2Face-3D 后处理数据签名或文件头无效。"));
            return false;
        }

        const uint8* Cursor = FileData.GetData() + SignatureSize;
        const uint32 Version = ReadUInt32(Cursor);
        const uint32 FilePoseCount = ReadUInt32(Cursor);
        const uint32 FileShapeCount = ReadUInt32(Cursor);
        const uint32 PoseNamesSize = ReadUInt32(Cursor);
        const uint32 PoseNamesCount = ReadUInt32(Cursor);
        if (Version != 1 || FilePoseCount != PoseCount || FileShapeCount != ShapeCount || PoseNamesCount != PoseCount)
        {
            UE_LOG(LogUncnnAudio2Face3D, Error, TEXT("Audio2Face-3D 后处理数据版本或维度不匹配。"));
            return false;
        }

        // 先用整数校验总长度，再移动游标，兼容已有的 v1 二进制模型资源。
        const int64 RequiredBytes = static_cast<int64>(HeaderSize) + PoseNamesSize + 2 * PoseBytes + GramBytes + BasisBytes;
        if (RequiredBytes > FileData.Num())
        {
            UE_LOG(LogUncnnAudio2Face3D, Error, TEXT("Audio2Face-3D 后处理数据被截断。"));
            return false;
        }

        Cursor += PoseNamesSize;
        int32 ActivePoses[PoseCount];
        FMemory::Memcpy(ActivePoses, Cursor, PoseBytes);
        Cursor += 2 * PoseBytes; // 当前后处理只使用启用标记，跳过对称索引表。
        const uint8* GramData = Cursor;
        const uint8* BasisData = Cursor + GramBytes;

        for (int32 Pose = 0; Pose < PoseCount; ++Pose)
        {
            if (ActivePoses[Pose] != 0)
            {
                State.ActiveIndices.Add(Pose);
            }
        }

        const int32 Dimension = State.ActiveIndices.Num();
        State.GramFactors.SetNumUninitialized(Dimension * Dimension);
        State.RHSBasis.SetNumUninitialized(Dimension * ShapeCount);
        for (int32 Row = 0; Row < Dimension; ++Row)
        {
            const int32 Pose = State.ActiveIndices[Row];
            float* Basis = State.RHSBasis.GetData() + Row * ShapeCount;
            FMemory::Memcpy(Basis, BasisData + Pose * ShapeCount * sizeof(float), ShapeCount * sizeof(float));
            for (int32 Feature = 0; Feature < ShapeCount; ++Feature)
            {
                if (!FMath::IsFinite(Basis[Feature]))
                {
                    UE_LOG(LogUncnnAudio2Face3D, Error, TEXT("Audio2Face-3D 后处理矩阵包含无效数值。"));
                    return false;
                }
            }

            for (int32 Column = 0; Column < Dimension; ++Column)
            {
                const int32 SourceIndex = Pose * PoseCount + State.ActiveIndices[Column];
                float Value = 0.0f;
                FMemory::Memcpy(&Value, GramData + SourceIndex * sizeof(float), sizeof(Value));
                if (!FMath::IsFinite(Value))
                {
                    UE_LOG(LogUncnnAudio2Face3D, Error, TEXT("Audio2Face-3D 后处理矩阵包含无效数值。"));
                    return false;
                }
                State.GramFactors[Row * Dimension + Column] = Value;
            }
        }

        if (!FactorArkitMatrix(State))
        {
            UE_LOG(LogUncnnAudio2Face3D, Error, TEXT("Audio2Face-3D 后处理矩阵无法求解。"));
            return false;
        }
        return true;
    }

    bool EnsureLoadedLocked()
    {
        if (IsEngineExitRequested())
        {
            return false;
        }
        if (RuntimeState.IsValid())
        {
            return true;
        }

        const TSharedPtr<IPlugin> Plugin = IPluginManager::Get().FindPlugin(TEXT("uncnn"));
        if (Plugin.IsValid() == false)
        {
            UE_LOG(LogUncnnAudio2Face3D, Error, TEXT("找不到 uncnn 插件。"));
            return false;
        }

        const FString ModelDirectory = FPaths::Combine(Plugin->GetBaseDir(), ModelRelativeDirectory);
        const FString ParamPath = FPaths::Combine(ModelDirectory, NcnnParamFileName);
        const FString ModelPath = FPaths::Combine(ModelDirectory, NcnnModelFileName);
        const FString PostProcessPath = FPaths::Combine(ModelDirectory, PostProcessFileName);

        // 网络和后处理数据全部加载成功后，再发布缓存状态。
        TUniquePtr<FRuntimeState> NewState = MakeUnique<FRuntimeState>();
        if (!LoadPostProcessData(PostProcessPath, *NewState))
        {
            return false;
        }
        ncnn::Net& Network = NewState->Network;
        Network.opt.num_threads = FMath::Clamp(FPlatformMisc::NumberOfCoresIncludingHyperthreads(), 1, 8);

        bool bTryVulkan = false;
#if NCNN_VULKAN
        bGpuInstanceRequested = true;
        if (ncnn::get_gpu_count() > 0)
        {
            const ncnn::VulkanDevice* Device = ncnn::get_gpu_device();
            if (Device && Device->is_valid())
            {
                Network.set_vulkan_device(Device);
                bTryVulkan = true;
            }
        }
#endif

        FTCHARToUTF8 ParamPathUtf8(*ParamPath);
        FTCHARToUTF8 ModelPathUtf8(*ModelPath);
        const auto LoadNetwork = [&](bool bUseVulkan)
        {
            // Vulkan 使用 FP32 的中间张量和计算，减少半精度造成的输出偏差。
            Network.opt.use_vulkan_compute = bUseVulkan;
            Network.opt.use_fp16_packed = !bUseVulkan;
            Network.opt.use_fp16_storage = !bUseVulkan;
            Network.opt.use_fp16_arithmetic = !bUseVulkan;
            return Network.load_param(ParamPathUtf8.Get()) == 0 && Network.load_model(ModelPathUtf8.Get()) == 0;
        };

        bool bLoaded = LoadNetwork(bTryVulkan);
        if (!bLoaded && bTryVulkan)
        {
            UE_LOG(LogUncnnAudio2Face3D, Warning, TEXT("Vulkan 模型加载失败，尝试使用 CPU 重新加载。"));
            Network.clear();
            bLoaded = LoadNetwork(false);
        }
        if (!bLoaded)
        {
            UE_LOG(LogUncnnAudio2Face3D, Error, TEXT("ncnn Audio2Face-3D 模型加载失败。"));
            return false;
        }

#if NCNN_VULKAN
        if (Network.opt.use_vulkan_compute)
        {
            int32 VulkanLayerCount = 0;
            for (const ncnn::Layer* Layer : Network.layers())
            {
                VulkanLayerCount += Layer->support_vulkan ? 1 : 0;
            }
            const FString DeviceName = UTF8_TO_TCHAR(Network.vulkan_device()->info.device_name());
            UE_LOG(LogUncnnAudio2Face3D, Display,
                   TEXT("Audio2Face-3D v2.3.1-Claire ncnn 模型已加载。后端：Vulkan FP32 (%s)，支持 Vulkan 的层：%d/%d。"),
                   *DeviceName, VulkanLayerCount, static_cast<int32>(Network.layers().size()));
        }
        else
#endif
        {
            UE_LOG(LogUncnnAudio2Face3D, Display, TEXT("Audio2Face-3D v2.3.1-Claire ncnn 模型已加载。后端：CPU。"));
        }
        RuntimeState = MoveTemp(NewState);
        return true;
    }

    bool EvaluateWindow(const float* AudioSamples, FWindowInputs& Inputs, double TimeSeconds,
                        FUncnnAudio2Face3DFrame& OutFrame)
    {
        // 输入缓冲区属于本次调用，可以在加锁前准备。模型和求解矩阵则由运行时锁保护。
        float* AudioDest = Inputs.Audio;
        FMemory::Memcpy(AudioDest, AudioSamples, FAudio2Face::WindowSamples * sizeof(float));
        BuildFeatureTensor(AudioSamples, Inputs.Features);

        FScopeLock Lock(&RuntimeMutex);
        if (!EnsureLoadedLocked())
        {
            return false;
        }

        const FRuntimeState& State = *RuntimeState;
        ncnn::Mat NetworkOutput;
        ncnn::Extractor Extractor = State.Network.create_extractor();
        if (Extractor.input("in0", Inputs.Audio) != 0 ||
            Extractor.input("in1", Inputs.Emotion) != 0 ||
            Extractor.input("in2", Inputs.Features) != 0 ||
            Extractor.extract("out0", NetworkOutput) != 0)
        {
            UE_LOG(LogUncnnAudio2Face3D, Error, TEXT("ncnn Audio2Face-3D 单帧推理失败。"));
            return false;
        }

        constexpr int32 OutputCount = FAudio2Face::RawCoefficientCount;
        if (NetworkOutput.empty() || NetworkOutput.c != 1 ||
            NetworkOutput.w * NetworkOutput.h * NetworkOutput.d != OutputCount ||
            NetworkOutput.elempack != 1 || NetworkOutput.elemsize != sizeof(float))
        {
            UE_LOG(LogUncnnAudio2Face3D, Error, TEXT("Audio2Face-3D 输出不是预期的 169 个连续 FP32 系数。"));
            return false;
        }

        const float* OutputValues = NetworkOutput;
        for (int32 Index = 0; Index < OutputCount; ++Index)
        {
            if (!FMath::IsFinite(OutputValues[Index]))
            {
                UE_LOG(LogUncnnAudio2Face3D, Error, TEXT("Audio2Face-3D 模型输出包含无效数值。"));
                return false;
            }
        }
        if (!SolveArkitWeights(State, OutputValues, OutFrame.ArkitWeights))
        {
            UE_LOG(LogUncnnAudio2Face3D, Error, TEXT("Audio2Face-3D 面部权重求解失败。"));
            return false;
        }

        constexpr int32 SkinCount = FAudio2Face::SkinCoefficientCount;
        constexpr int32 TongueCount = FAudio2Face::TongueCoefficientCount;
        constexpr int32 JawCount = FAudio2Face::JawParameterCount;
        constexpr int32 EyeCount = FAudio2Face::EyeParameterCount;
        static_assert(SkinCount + TongueCount + JawCount + EyeCount == OutputCount);
        OutFrame.TimeSeconds = TimeSeconds;
        OutFrame.RawCoefficients.Reset(OutputCount);
        OutFrame.RawCoefficients.Append(OutputValues, OutputCount);
        OutFrame.SkinCoefficients.Reset(SkinCount);
        OutFrame.SkinCoefficients.Append(OutputValues, SkinCount);
        OutFrame.TongueCoefficients.Reset(TongueCount);
        OutFrame.TongueCoefficients.Append(OutputValues + SkinCount, TongueCount);
        OutFrame.JawParameters.Reset(JawCount);
        OutFrame.JawParameters.Append(OutputValues + SkinCount + TongueCount, JawCount);
        OutFrame.EyeRotation.Reset(EyeCount);
        OutFrame.EyeRotation.Append(OutputValues + SkinCount + TongueCount + JawCount, EyeCount);
        return true;
    }
}

const TArray<FName>& FUncnnAudio2Face3D::GetArkitBlendShapeNames()
{
    static const TArray<FName> Names = CreateArkitNames();
    return Names;
}

bool FUncnnAudio2Face3D::IsAvailable()
{
    FScopeLock Lock(&RuntimeMutex);
    return EnsureLoadedLocked();
}

bool FUncnnAudio2Face3D::EvaluateAudioWindow(const TArray<float>& AudioSamples,
                                             const FUncnnAudio2Face3DEmotion& Emotion,
                                             FUncnnAudio2Face3DFrame& OutFrame)
{
    if (AudioSamples.Num() != WindowSamples)
    {
        return false;
    }

    for (const float Sample : AudioSamples)
    {
        if (!FMath::IsFinite(Sample))
        {
            UE_LOG(LogUncnnAudio2Face3D, Warning, TEXT("Audio2Face-3D 音频窗口包含无效数值。"));
            return false;
        }
    }

    FWindowInputs Inputs;
    return PrepareInputs(Emotion, Inputs) && EvaluateWindow(AudioSamples.GetData(), Inputs, 0.0, OutFrame);
}

bool FUncnnAudio2Face3D::SynthesizeFromPcm(const TArray<int16>& MonoSamples, int32 InputSampleRate,
                                           const FUncnnAudio2Face3DEmotion& Emotion,
                                           TArray<FUncnnAudio2Face3DFrame>& OutFrames)
{
    if (MonoSamples.IsEmpty() || InputSampleRate <= 0)
    {
        return false;
    }

    // 将输入 PCM 归一化，并用线性插值统一到模型要求的 16 kHz。
    const double ExactResampledCount = static_cast<double>(MonoSamples.Num()) * SampleRate / InputSampleRate;
    if (ExactResampledCount > MAX_int32)
    {
        return false;
    }
    const int32 ResampledCount = FMath::Max(1, FMath::RoundToInt(ExactResampledCount));

    TArray<float> Resampled;
    Resampled.SetNumUninitialized(ResampledCount);
    for (int32 OutputIndex = 0; OutputIndex < ResampledCount; ++OutputIndex)
    {
        const double SourcePosition = static_cast<double>(OutputIndex) * InputSampleRate / SampleRate;
        const int32 SourceIndex = FMath::FloorToInt(SourcePosition);
        const double Fraction = SourcePosition - SourceIndex;
        const int32 NextSourceIndex = FMath::Min(SourceIndex + 1, MonoSamples.Num() - 1);

        const float SampleA = MonoSamples[FMath::Clamp(SourceIndex, 0, MonoSamples.Num() - 1)] / 32768.0f;
        const float SampleB = MonoSamples[NextSourceIndex] / 32768.0f;
        Resampled[OutputIndex] = FMath::Lerp(SampleA, SampleB, static_cast<float>(Fraction));
    }

    // 整段音频按每秒 30 个目标时刻生成动画帧，逐帧同步计算。
    const double DurationSeconds = static_cast<double>(ResampledCount) / SampleRate;
    const int32 FrameCount = FMath::Max(1, FMath::CeilToInt(DurationSeconds * OutputFramesPerSecond));
    FWindowInputs Inputs;
    OutFrames.Reset();
    if (!PrepareInputs(Emotion, Inputs))
    {
        return false;
    }
    OutFrames.Reserve(FrameCount);

    float Window[WindowSamples];
    for (int32 FrameIndex = 0; FrameIndex < FrameCount; ++FrameIndex)
    {
        const int32 CenterSample =
            FMath::RoundToInt(static_cast<double>(FrameIndex) * SampleRate / OutputFramesPerSecond);
        // 以目标时刻为中心取窗，只对横跨音频首尾的窗口补零。
        const int32 WindowStart = CenterSample - WindowSamples / 2;
        const int32 AudioStart = FMath::Max(WindowStart, 0);
        const int32 AudioEnd = static_cast<int32>(
            FMath::Min<int64>(static_cast<int64>(WindowStart) + WindowSamples, ResampledCount));
        const int32 CopyCount = AudioEnd - AudioStart;
        if (CopyCount < WindowSamples)
        {
            FMemory::Memzero(Window, sizeof(Window));
        }
        FMemory::Memcpy(Window + (AudioStart - WindowStart), Resampled.GetData() + AudioStart,
                        CopyCount * sizeof(float));

        FUncnnAudio2Face3DFrame Frame;
        if (!EvaluateWindow(Window, Inputs, static_cast<double>(FrameIndex) / OutputFramesPerSecond, Frame))
        {
            OutFrames.Reset();
            return false;
        }

        // 直接读取上一帧的权重，避免每帧另存一份平滑状态。
        if (!OutFrames.IsEmpty())
        {
            const TArray<float>& PreviousWeights = OutFrames.Last().ArkitWeights;
            for (int32 WeightIndex = 0; WeightIndex < ArkitWeightCount; ++WeightIndex)
            {
                Frame.ArkitWeights[WeightIndex] =
                    FMath::Lerp(Frame.ArkitWeights[WeightIndex], PreviousWeights[WeightIndex], 0.3f);
            }
        }
        OutFrames.Add(MoveTemp(Frame));
    }

    return OutFrames.Num() > 0;
}

bool FUncnnAudio2Face3D::SynthesizeFromPcm32(const TArray<int32>& MonoSamples, int32 InputSampleRate,
                                             const FUncnnAudio2Face3DEmotion& Emotion,
                                             TArray<FUncnnAudio2Face3DFrame>& OutFrames)
{
    if (InputSampleRate <= 0)
    {
        return false;
    }

    TArray<int16> Converted;
    Converted.Reserve(MonoSamples.Num());
    for (int32 Sample : MonoSamples)
    {
        Converted.Add(static_cast<int16>(FMath::Clamp(Sample, -32768, 32767)));
    }
    return SynthesizeFromPcm(Converted, InputSampleRate, Emotion, OutFrames);
}

void FUncnnAudio2Face3D::Shutdown()
{
    FScopeLock Lock(&RuntimeMutex);
    RuntimeState.Reset();
#if NCNN_VULKAN
    // 静态链接时，各 UE 模块可能各自拥有 ncnn 实例。须在创建它的模块中先释放网络，再关闭 Vulkan。
    if (bGpuInstanceRequested)
    {
        ncnn::destroy_gpu_instance();
        bGpuInstanceRequested = false;
    }
#endif
}
