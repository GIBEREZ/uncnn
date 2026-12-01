#include "UncnnAudio2Face3D.h"

#include "HAL/CriticalSection.h"
#include "HAL/FileManager.h"
#include "HAL/PlatformMisc.h"
#include "Interfaces/IPluginManager.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"

#include "net.h"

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

    struct FRuntimeState
    {
        ncnn::Net Network;
        TArray<int32> ActivePoses;   // 标记参与求解的 ARKit 通道。
        TArray<int32> SymmetryPoses; // 从二进制资源读取的对称索引，当前求解流程未使用。
        TArray<float> Gram;          // 52 × 52 的线性系统系数矩阵。
        TArray<float> RHSBasis;      // 52 × 140 的矩阵，用皮肤系数构造方程右侧。
        FCriticalSection InferenceMutex;
    };

    // 加载和释放状态时使用此锁，网络提取另用实例内的 InferenceMutex。
    FCriticalSection RuntimeMutex;
    TUniquePtr<FRuntimeState> RuntimeState;

    uint32 ReadUInt32(const uint8*& Cursor, const uint8* End, bool& bValid)
    {
        if (bValid == false || Cursor + sizeof(uint32) > End)
        {
            bValid = false;
            return 0;
        }

        uint32 Value = 0;
        FMemory::Memcpy(&Value, Cursor, sizeof(Value));
        Cursor += sizeof(Value);
        return Value;
    }

    void AppendEmotionValue(TArray<float>& Values, float Value)
    {
        Values.Add(FMath::Clamp(Value, 0.0f, 1.0f));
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

    // 在 CPU 上复现原始 ONNX 的音频特征分支，生成 25 帧、每帧 32 个自相关特征。
    void BuildFeatureTensor(const float* AudioSamples, ncnn::Mat& OutFeatures)
    {
        OutFeatures.create(FeatureCount, FeatureFrameCount, 1);

        TArray<float> Window;
        Window.SetNumUninitialized(FeatureWindowSamples);

        for (int32 FrameIndex = 0; FrameIndex < FeatureFrameCount; ++FrameIndex)
        {
            const int32 WindowOffset = FrameIndex * FeatureHopSamples;

            // 对每个 640 采样点的子窗口先缩放并去均值。
            float Mean = 0.0f;
            for (int32 Index = 0; Index < FeatureWindowSamples; ++Index)
            {
                Mean += AudioSamples[WindowOffset + Index] * AudioFeatureScale;
            }
            Mean /= static_cast<float>(FeatureWindowSamples);

            for (int32 Index = 0; Index < FeatureWindowSamples; ++Index)
            {
                const float Hann = 0.5f - 0.5f * FMath::Cos(2.0f * PI * static_cast<float>(Index) /
                                                            static_cast<float>(FeatureWindowSamples - 1));
                Window[Index] = (AudioSamples[WindowOffset + Index] * AudioFeatureScale - Mean) * Hann;
            }

            // 对加窗后的音频计算滞后 0 到 31 的自相关。
            float* FeatureRow = OutFeatures.channel(0).row(FrameIndex);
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

    void BuildEmotionTensor(const FUncnnAudio2Face3DEmotion& Emotion, ncnn::Mat& OutEmotion)
    {
        TArray<float> Values;
        Values.Reserve(26);

        // 前 16 个通道来自训练集的隐式情绪数据库。当前业务接口使用中性值，
        // 最后 10 个通道由调用方显式控制。
        for (int32 Index = 0; Index < 16; ++Index)
        {
            Values.Add(0.0f);
        }

        AppendEmotionValue(Values, Emotion.Amazement);
        AppendEmotionValue(Values, Emotion.Anger);
        AppendEmotionValue(Values, Emotion.Cheekiness);
        AppendEmotionValue(Values, Emotion.Disgust);
        AppendEmotionValue(Values, Emotion.Fear);
        AppendEmotionValue(Values, Emotion.Grief);
        AppendEmotionValue(Values, Emotion.Joy);
        AppendEmotionValue(Values, Emotion.OutOfBreath);
        AppendEmotionValue(Values, Emotion.Pain);
        AppendEmotionValue(Values, Emotion.Sadness);

        OutEmotion.create(26, 1);
        float* Dest = OutEmotion;
        FMemory::Memcpy(Dest, Values.GetData(), Values.Num() * sizeof(float));
    }

    // 用带部分选主元的高斯消元求解表情权重。矩阵退化时返回失败。
    bool SolveLinearSystem(TArray<double> Matrix, TArray<double> RightHandSide, int32 Dimension,
                           TArray<double>& OutSolution)
    {
        OutSolution.SetNumZeroed(Dimension);

        for (int32 Column = 0; Column < Dimension; ++Column)
        {
            int32 PivotRow = Column;
            double PivotMagnitude = FMath::Abs(Matrix[Column * Dimension + Column]);

            for (int32 Row = Column + 1; Row < Dimension; ++Row)
            {
                const double Candidate = FMath::Abs(Matrix[Row * Dimension + Column]);
                if (Candidate > PivotMagnitude)
                {
                    PivotMagnitude = Candidate;
                    PivotRow = Row;
                }
            }

            if (PivotMagnitude < 1.0e-7)
            {
                return false;
            }

            if (PivotRow != Column)
            {
                for (int32 Index = Column; Index < Dimension; ++Index)
                {
                    Swap(Matrix[Column * Dimension + Index], Matrix[PivotRow * Dimension + Index]);
                }
                Swap(RightHandSide[Column], RightHandSide[PivotRow]);
            }

            const double Pivot = Matrix[Column * Dimension + Column];
            for (int32 Row = Column + 1; Row < Dimension; ++Row)
            {
                const double Factor = Matrix[Row * Dimension + Column] / Pivot;
                Matrix[Row * Dimension + Column] = 0.0;

                for (int32 Index = Column + 1; Index < Dimension; ++Index)
                {
                    Matrix[Row * Dimension + Index] -= Factor * Matrix[Column * Dimension + Index];
                }
                RightHandSide[Row] -= Factor * RightHandSide[Column];
            }
        }

        for (int32 Row = Dimension - 1; Row >= 0; --Row)
        {
            double Value = RightHandSide[Row];
            for (int32 Column = Row + 1; Column < Dimension; ++Column)
            {
                Value -= Matrix[Row * Dimension + Column] * OutSolution[Column];
            }

            const double Diagonal = Matrix[Row * Dimension + Row];
            if (FMath::Abs(Diagonal) < 1.0e-7)
            {
                return false;
            }
            OutSolution[Row] = Value / Diagonal;
        }

        return true;
    }

    void SolveArkitWeights(const FRuntimeState& State, const TArray<float>& RawCoefficients,
                           TArray<float>& OutWeights)
    {
        OutWeights.Init(0.0f, FUncnnAudio2Face3D::ArkitWeightCount);

        // 只将启用通道放入方程，其他通道保持初始零值。
        TArray<int32> ActiveIndices;
        ActiveIndices.Reserve(State.ActivePoses.Num());
        for (int32 Index = 0; Index < State.ActivePoses.Num(); ++Index)
        {
            if (State.ActivePoses[Index] != 0)
            {
                ActiveIndices.Add(Index);
            }
        }

        const int32 Dimension = ActiveIndices.Num();
        if (Dimension == 0)
        {
            return;
        }

        // 从资源中取启用通道对应的子矩阵，再用 140 维皮肤系数构造右侧向量。
        TArray<double> Matrix;
        TArray<double> RightHandSide;
        Matrix.SetNumUninitialized(Dimension * Dimension);
        RightHandSide.Init(0.0, Dimension);

        for (int32 Row = 0; Row < Dimension; ++Row)
        {
            const int32 PoseRow = ActiveIndices[Row];
            const float* BasisRow =
                State.RHSBasis.GetData() + PoseRow * FUncnnAudio2Face3D::SkinCoefficientCount;

            double RHS = 0.0;
            for (int32 Coefficient = 0; Coefficient < FUncnnAudio2Face3D::SkinCoefficientCount; ++Coefficient)
            {
                RHS += static_cast<double>(BasisRow[Coefficient]) * RawCoefficients[Coefficient];
            }
            RightHandSide[Row] = RHS;

            for (int32 Column = 0; Column < Dimension; ++Column)
            {
                const int32 PoseColumn = ActiveIndices[Column];
                Matrix[Row * Dimension + Column] =
                    State.Gram[PoseRow * FUncnnAudio2Face3D::ArkitWeightCount + PoseColumn];
            }
        }

        TArray<double> Solution;
        if (SolveLinearSystem(MoveTemp(Matrix), MoveTemp(RightHandSide), Dimension, Solution) == false)
        {
            UE_LOG(LogUncnnAudio2Face3D, Warning, TEXT("Audio2Face-3D 面部线性求解失败。"));
            return;
        }

        for (int32 Index = 0; Index < Dimension; ++Index)
        {
            const int32 PoseIndex = ActiveIndices[Index];
            OutWeights[PoseIndex] = FMath::Clamp(static_cast<float>(Solution[Index]), 0.0f, 1.0f);
        }
    }

    bool LoadPostProcessData(const FString& FilePath, FRuntimeState& State)
    {
        TArray<uint8> FileData;
        if (FFileHelper::LoadFileToArray(FileData, *FilePath) == false)
        {
            UE_LOG(LogUncnnAudio2Face3D, Error, TEXT("无法读取 Audio2Face-3D 后处理数据：%s"), *FilePath);
            return false;
        }

        const uint8* Cursor = FileData.GetData();
        const uint8* End = Cursor + FileData.Num();
        bool bValid = FileData.Num() >= 8 && FMemory::Memcmp(Cursor, "A2F3D001", 8) == 0;
        Cursor += 8;

        // 文件布局依次为签名、头部字段、名称表、两组通道索引及两个矩阵。
        const uint32 Version = ReadUInt32(Cursor, End, bValid);
        const uint32 PoseCount = ReadUInt32(Cursor, End, bValid);
        const uint32 ShapeCount = ReadUInt32(Cursor, End, bValid);
        const uint32 PoseNamesSize = ReadUInt32(Cursor, End, bValid);
        const uint32 PoseNamesCount = ReadUInt32(Cursor, End, bValid);

        if (bValid == false || Version != 1 || PoseCount != FUncnnAudio2Face3D::ArkitWeightCount ||
            ShapeCount != FUncnnAudio2Face3D::SkinCoefficientCount ||
            PoseNamesCount != FUncnnAudio2Face3D::ArkitWeightCount || Cursor + PoseNamesSize > End)
        {
            UE_LOG(LogUncnnAudio2Face3D, Error, TEXT("Audio2Face-3D 后处理数据头无效。"));
            return false;
        }

        Cursor += PoseNamesSize;

        const int32 PoseBytes = FUncnnAudio2Face3D::ArkitWeightCount * sizeof(int32);
        const int32 GramBytes =
            FUncnnAudio2Face3D::ArkitWeightCount * FUncnnAudio2Face3D::ArkitWeightCount * sizeof(float);
        const int32 RHSBytes =
            FUncnnAudio2Face3D::ArkitWeightCount * FUncnnAudio2Face3D::SkinCoefficientCount * sizeof(float);

        if (Cursor + PoseBytes * 2 + GramBytes + RHSBytes > End)
        {
            UE_LOG(LogUncnnAudio2Face3D, Error, TEXT("Audio2Face-3D 后处理数据被截断。"));
            return false;
        }

        State.ActivePoses.SetNumUninitialized(FUncnnAudio2Face3D::ArkitWeightCount);
        State.SymmetryPoses.SetNumUninitialized(FUncnnAudio2Face3D::ArkitWeightCount);
        State.Gram.SetNumUninitialized(FUncnnAudio2Face3D::ArkitWeightCount *
                                       FUncnnAudio2Face3D::ArkitWeightCount);
        State.RHSBasis.SetNumUninitialized(FUncnnAudio2Face3D::ArkitWeightCount *
                                           FUncnnAudio2Face3D::SkinCoefficientCount);

        FMemory::Memcpy(State.ActivePoses.GetData(), Cursor, PoseBytes);
        Cursor += PoseBytes;
        FMemory::Memcpy(State.SymmetryPoses.GetData(), Cursor, PoseBytes);
        Cursor += PoseBytes;
        FMemory::Memcpy(State.Gram.GetData(), Cursor, GramBytes);
        Cursor += GramBytes;
        FMemory::Memcpy(State.RHSBasis.GetData(), Cursor, RHSBytes);

        return true;
    }

    bool EnsureLoaded()
    {
        FScopeLock Lock(&RuntimeMutex);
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
        NewState->Network.opt.num_threads =
            FMath::Clamp(FPlatformMisc::NumberOfCoresIncludingHyperthreads(), 1, 8);
        NewState->Network.opt.use_vulkan_compute = false;
        NewState->Network.opt.use_fp16_packed = true;
        NewState->Network.opt.use_fp16_storage = true;
        NewState->Network.opt.use_fp16_arithmetic = true;

        FTCHARToUTF8 ParamPathUtf8(*ParamPath);
        FTCHARToUTF8 ModelPathUtf8(*ModelPath);
        if (NewState->Network.load_param(ParamPathUtf8.Get()) != 0 ||
            NewState->Network.load_model(ModelPathUtf8.Get()) != 0)
        {
            UE_LOG(LogUncnnAudio2Face3D, Error, TEXT("ncnn Audio2Face-3D 模型加载失败。"));
            return false;
        }

        if (LoadPostProcessData(PostProcessPath, *NewState) == false)
        {
            return false;
        }

        RuntimeState = MoveTemp(NewState);
        UE_LOG(LogUncnnAudio2Face3D, Display, TEXT("Audio2Face-3D v2.3.1-Claire ncnn 模型已加载。"));
        return true;
    }

    FUncnnAudio2Face3DEmotion ClampEmotion(const FUncnnAudio2Face3DEmotion& Emotion)
    {
        FUncnnAudio2Face3DEmotion Result = Emotion;
        Result.Amazement = FMath::Clamp(Result.Amazement, 0.0f, 1.0f);
        Result.Anger = FMath::Clamp(Result.Anger, 0.0f, 1.0f);
        Result.Cheekiness = FMath::Clamp(Result.Cheekiness, 0.0f, 1.0f);
        Result.Disgust = FMath::Clamp(Result.Disgust, 0.0f, 1.0f);
        Result.Fear = FMath::Clamp(Result.Fear, 0.0f, 1.0f);
        Result.Grief = FMath::Clamp(Result.Grief, 0.0f, 1.0f);
        Result.Joy = FMath::Clamp(Result.Joy, 0.0f, 1.0f);
        Result.OutOfBreath = FMath::Clamp(Result.OutOfBreath, 0.0f, 1.0f);
        Result.Pain = FMath::Clamp(Result.Pain, 0.0f, 1.0f);
        Result.Sadness = FMath::Clamp(Result.Sadness, 0.0f, 1.0f);
        return Result;
    }
}

const TArray<FName>& FUncnnAudio2Face3D::GetArkitBlendShapeNames()
{
    static const TArray<FName> Names = CreateArkitNames();
    return Names;
}

bool FUncnnAudio2Face3D::IsAvailable()
{
    return EnsureLoaded();
}

bool FUncnnAudio2Face3D::EvaluateAudioWindow(const TArray<float>& AudioSamples,
                                             const FUncnnAudio2Face3DEmotion& Emotion,
                                             FUncnnAudio2Face3DFrame& OutFrame)
{
    if (AudioSamples.Num() != WindowSamples)
    {
        return false;
    }

    return EvaluateWindowInternal(AudioSamples.GetData(), AudioSamples.Num(), Emotion, 0.0, OutFrame);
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
    const int32 ResampledCount = FMath::Max(
        1, FMath::RoundToInt(static_cast<double>(MonoSamples.Num()) * SampleRate / InputSampleRate));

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
    OutFrames.Reset(FrameCount);

    TArray<float> Window;
    Window.SetNumZeroed(WindowSamples);
    TArray<float> PreviousWeights;

    for (int32 FrameIndex = 0; FrameIndex < FrameCount; ++FrameIndex)
    {
        const int32 CenterSample =
            FMath::RoundToInt(static_cast<double>(FrameIndex) * SampleRate / OutputFramesPerSecond);
        // 以目标时刻为中心取 8320 个采样，越过音频边界的部分补零。
        const int32 WindowStart = CenterSample - WindowSamples / 2;

        for (int32 WindowIndex = 0; WindowIndex < WindowSamples; ++WindowIndex)
        {
            const int32 SourceIndex = WindowStart + WindowIndex;
            Window[WindowIndex] = Resampled.IsValidIndex(SourceIndex) ? Resampled[SourceIndex] : 0.0f;
        }

        FUncnnAudio2Face3DFrame Frame;
        if (EvaluateWindowInternal(Window.GetData(), Window.Num(), Emotion,
                                   static_cast<double>(FrameIndex) / OutputFramesPerSecond, Frame) == false)
        {
            OutFrames.Reset();
            return false;
        }

        // 用上一帧的权重做平滑，降低表情曲线的帧间抖动。
        if (PreviousWeights.Num() == ArkitWeightCount)
        {
            for (int32 WeightIndex = 0; WeightIndex < ArkitWeightCount; ++WeightIndex)
            {
                Frame.ArkitWeights[WeightIndex] =
                    FMath::Lerp(Frame.ArkitWeights[WeightIndex], PreviousWeights[WeightIndex], 0.3f);
            }
        }
        PreviousWeights = Frame.ArkitWeights;
        OutFrames.Add(MoveTemp(Frame));
    }

    return OutFrames.Num() > 0;
}

bool FUncnnAudio2Face3D::SynthesizeFromPcm32(const TArray<int32>& MonoSamples, int32 InputSampleRate,
                                             const FUncnnAudio2Face3DEmotion& Emotion,
                                             TArray<FUncnnAudio2Face3DFrame>& OutFrames)
{
    TArray<int16> Converted;
    Converted.Reserve(MonoSamples.Num());
    for (int32 Sample : MonoSamples)
    {
        Converted.Add(static_cast<int16>(FMath::Clamp(Sample, -32768, 32767)));
    }
    return SynthesizeFromPcm(Converted, InputSampleRate, Emotion, OutFrames);
}

bool FUncnnAudio2Face3D::EvaluateWindowInternal(const float* AudioSamples, int32 AudioSampleCount,
                                                const FUncnnAudio2Face3DEmotion& Emotion, double TimeSeconds,
                                                FUncnnAudio2Face3DFrame& OutFrame)
{
    if (AudioSampleCount != WindowSamples || EnsureLoaded() == false)
    {
        return false;
    }

    FRuntimeState* State = RuntimeState.Get();
    if (State == nullptr)
    {
        return false;
    }

    ncnn::Mat AudioInput(WindowSamples, 1);
    float* AudioDest = AudioInput;
    FMemory::Memcpy(AudioDest, AudioSamples, WindowSamples * sizeof(float));

    ncnn::Mat EmotionInput;
    BuildEmotionTensor(ClampEmotion(Emotion), EmotionInput);

    ncnn::Mat FeatureInput;
    BuildFeatureTensor(AudioSamples, FeatureInput);

    ncnn::Mat NetworkOutput;
    {
        FScopeLock Lock(&State->InferenceMutex);
        ncnn::Extractor Extractor = State->Network.create_extractor();
        // 三个输入依次为原始音频、情绪向量和外部计算的自相关特征。
        Extractor.input("in0", AudioInput);
        Extractor.input("in1", EmotionInput);
        Extractor.input("in2", FeatureInput);

        if (Extractor.extract("out0", NetworkOutput) != 0)
        {
            return false;
        }
    }

    const int32 OutputCount = NetworkOutput.w * NetworkOutput.h * NetworkOutput.d * NetworkOutput.c;
    if (OutputCount != RawCoefficientCount)
    {
        UE_LOG(LogUncnnAudio2Face3D, Error, TEXT("Audio2Face-3D 输出维度异常：%d，预期 %d。"), OutputCount,
               RawCoefficientCount);
        return false;
    }

    const float* OutputValues = NetworkOutput;
    OutFrame.TimeSeconds = TimeSeconds;
    OutFrame.RawCoefficients.SetNumUninitialized(RawCoefficientCount);
    FMemory::Memcpy(OutFrame.RawCoefficients.GetData(), OutputValues, RawCoefficientCount * sizeof(float));

    // 按模型固定布局拆出皮肤、舌头、下颌和眼球参数。
    OutFrame.SkinCoefficients.SetNumUninitialized(SkinCoefficientCount);
    FMemory::Memcpy(OutFrame.SkinCoefficients.GetData(), OutputValues, SkinCoefficientCount * sizeof(float));

    OutFrame.TongueCoefficients.SetNumUninitialized(TongueCoefficientCount);
    FMemory::Memcpy(OutFrame.TongueCoefficients.GetData(), OutputValues + SkinCoefficientCount,
                    TongueCoefficientCount * sizeof(float));

    const int32 JawOffset = SkinCoefficientCount + TongueCoefficientCount;
    OutFrame.JawParameters.SetNumUninitialized(JawParameterCount);
    FMemory::Memcpy(OutFrame.JawParameters.GetData(), OutputValues + JawOffset,
                    JawParameterCount * sizeof(float));

    const int32 EyeOffset = JawOffset + JawParameterCount;
    OutFrame.EyeRotation.SetNumUninitialized(EyeParameterCount);
    FMemory::Memcpy(OutFrame.EyeRotation.GetData(), OutputValues + EyeOffset,
                    EyeParameterCount * sizeof(float));

    SolveArkitWeights(*State, OutFrame.SkinCoefficients, OutFrame.ArkitWeights);
    return true;
}

void FUncnnAudio2Face3D::Shutdown()
{
    FScopeLock Lock(&RuntimeMutex);
    RuntimeState.Reset();
}
