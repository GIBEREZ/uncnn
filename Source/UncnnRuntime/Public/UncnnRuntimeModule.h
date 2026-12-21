#pragma once

#include "Delegates/Delegate.h"
#include "Modules/ModuleManager.h"

/** 管理插件内 ncnn 动态库的加载与卸载。 */
class FUncnnRuntimeModule : public IModuleInterface
{
public:

	/** IModuleInterface 实现 */
	virtual void StartupModule() override;
	virtual void ShutdownModule() override;

private:
    void ReleaseNcnnVulkan();

    FDelegateHandle EnginePreExitHandle;

	/** 保存加载的第三方 DLL 句柄 */
	void* ncnnLibraryHandle = nullptr;
};
