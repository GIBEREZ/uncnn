#include "piper.h"
#include "UncnnPiper.h"
#include "Misc/ScopeLock.h"
#include "Modules/ModuleManager.h"

IMPLEMENT_MODULE(FDefaultModuleImpl, UncnnPiperVits)

bool UncnnSynthesizePiper(const FString& Directory, const FString& Text, TArray<int16>& Samples)
{
    // 同时到达的请求复用同一个模型实例，互斥锁将初始化和合成串行化。
    static FCriticalSection Mutex;
    static TUniquePtr<Piper> Model;
    FScopeLock Lock(&Mutex);
    if (!Model)
    {
        // 完成全部子模型的加载后才缓存实例，失败时下次调用可以重试。
        auto Candidate = MakeUnique<Piper>();
        if (Candidate->load(*Directory) != 0)
            return false;
        Model = MoveTemp(Candidate);
    }
    std::vector<short> Pcm;
    // 将 UE 字符串转成 UTF-8。参数依次是说话人、声学噪声、语速长度和时长扰动。
    Model->synthesize(TCHAR_TO_UTF8(*Text), 0, 0.667f, 1.f, 0.8f, Pcm);
    if (Pcm.empty())
        return false;
    Samples.Append(Pcm.data(), static_cast<int32>(Pcm.size()));
    return true;
}
