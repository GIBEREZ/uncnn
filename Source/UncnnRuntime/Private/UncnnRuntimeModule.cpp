// Copyright Epic Games, Inc. All Rights Reserved.

#include "UncnnRuntimeModule.h"

#include "Misc/CoreDelegates.h"

#if defined(UNCNN_NCNN_DLL_PATH)
#include "HAL/PlatformProcess.h"
#include "Interfaces/IPluginManager.h"
#include "Misc/Paths.h"
#endif

#if WITH_UNCNN_AUDIO2FACE3D
#include "UncnnAudio2Face3D.h"
#endif

void FUncnnRuntimeModule::StartupModule()
{
#if defined(UNCNN_NCNN_DLL_PATH)
    // 路径由 ncnnLibrary 根据实际选中的包提供。静态链接时不加载任何 ncnn DLL。
    const TSharedPtr<IPlugin> Plugin = IPluginManager::Get().FindPlugin(TEXT("uncnn"));
    const FString LibraryPath = Plugin.IsValid()
        ? FPaths::Combine(Plugin->GetBaseDir(), TEXT(UNCNN_NCNN_DLL_PATH))
        : FString();
    NcnnLibraryHandle = LibraryPath.IsEmpty() ? nullptr : FPlatformProcess::GetDllHandle(*LibraryPath);
    if (!NcnnLibraryHandle)
    {
        UE_LOG(LogTemp, Error, TEXT("uncnn 无法加载 %s"), *LibraryPath);
        return;
    }
#endif

#if WITH_UNCNN_AUDIO2FACE3D
    // 静态包也需要在引擎退出前释放 GPU 资源。
    EnginePreExitHandle = FCoreDelegates::OnEnginePreExit.AddStatic(&FUncnnAudio2Face3D::Shutdown);
#endif
}

void FUncnnRuntimeModule::ShutdownModule()
{
#if WITH_UNCNN_AUDIO2FACE3D
    if (EnginePreExitHandle.IsValid())
    {
        FCoreDelegates::OnEnginePreExit.Remove(EnginePreExitHandle);
        EnginePreExitHandle.Reset();
        FUncnnAudio2Face3D::Shutdown();
    }
#endif

#if defined(UNCNN_NCNN_DLL_PATH)
    if (NcnnLibraryHandle)
    {
        FPlatformProcess::FreeDllHandle(NcnnLibraryHandle);
        NcnnLibraryHandle = nullptr;
    }
#endif
}

IMPLEMENT_MODULE(FUncnnRuntimeModule, UncnnRuntime)
