// Copyright Epic Games, Inc. All Rights Reserved.

#include "UncnnRuntimeModule.h"
#include "Misc/MessageDialog.h"
#include "Modules/ModuleManager.h"
#include "Interfaces/IPluginManager.h"
#include "Misc/Paths.h"
#include "HAL/PlatformProcess.h"

#define LOCTEXT_NAMESPACE "FUncnnRuntimeModule"

void FUncnnRuntimeModule::StartupModule()
{
	// 这段代码将会在模块加载到内存后执行；具体时机由 .uplugin 文件中的模块加载阶段决定

	// FindPlugin 使用 .uplugin 的文件名 uncnn，模块名 UncnnRuntime 仅用于模块注册。
	TSharedPtr<IPlugin> Plugin = IPluginManager::Get().FindPlugin(TEXT("uncnn"));
	FString BaseDir = Plugin.IsValid() ? Plugin->GetBaseDir() : FString();

	// 组合第三方 DLL 的相对路径并尝试加载
	FString LibraryPath;
#if PLATFORM_WINDOWS
	LibraryPath = FPaths::Combine(*BaseDir, TEXT("Binaries"), TEXT("Win64"), TEXT("ncnn.dll"));
#endif // PLATFORM_WINDOWS

	ncnnLibraryHandle = !LibraryPath.IsEmpty() ? FPlatformProcess::GetDllHandle(*LibraryPath) : nullptr;

    // 自动化构建和游戏启动时通过日志报告结果，避免模态弹窗中断流程。
    if (!ncnnLibraryHandle)
    {
        UE_LOG(LogTemp, Error, TEXT("uncnn 无法加载 %s"), *LibraryPath);
    }
}

void FUncnnRuntimeModule::ShutdownModule()
{
	// 编辑器关闭或卸载模块时，释放启动阶段取得的句柄。

	if (!ncnnLibraryHandle)
	{
		return;
	}
	FPlatformProcess::FreeDllHandle(ncnnLibraryHandle);
	ncnnLibraryHandle = nullptr;
}

#undef LOCTEXT_NAMESPACE
	
IMPLEMENT_MODULE(FUncnnRuntimeModule, UncnnRuntime)
