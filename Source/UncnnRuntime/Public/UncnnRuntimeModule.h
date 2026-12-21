#pragma once

#include "Modules/ModuleManager.h"

#if WITH_UNCNN_AUDIO2FACE3D
#include "Delegates/Delegate.h"
#endif

/** 管理 ncnn 的运行时依赖和引擎退出时的资源释放。 */
class FUncnnRuntimeModule : public IModuleInterface
{
public:
    virtual void StartupModule() override;
    virtual void ShutdownModule() override;

private:
#if WITH_UNCNN_AUDIO2FACE3D
    FDelegateHandle EnginePreExitHandle;
#endif
#if defined(UNCNN_NCNN_DLL_PATH)
    void* NcnnLibraryHandle = nullptr;
#endif
};
