#pragma once

#include "Delegates/Delegate.h"
#include "Modules/ModuleManager.h"

/** 管理 ncnn 的运行时依赖和引擎退出时的资源释放。 */
class FUncnnRuntimeModule : public IModuleInterface
{
public:
    virtual void StartupModule() override;
    virtual void ShutdownModule() override;

private:
    FDelegateHandle EnginePreExitHandle;
#if defined(UNCNN_NCNN_DLL_PATH)
    void* NcnnLibraryHandle = nullptr;
#endif
};
