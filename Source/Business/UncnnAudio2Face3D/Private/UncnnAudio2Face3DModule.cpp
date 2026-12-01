#include "Modules/ModuleManager.h"

#include "UncnnAudio2Face3D.h"

namespace
{
    class FUncnnAudio2Face3DModule final : public IModuleInterface
    {
    public:
        virtual void ShutdownModule() override
        {
            // 模块卸载时释放惰性加载的网络及后处理矩阵。
            FUncnnAudio2Face3D::Shutdown();
        }
    };
}

IMPLEMENT_MODULE(FUncnnAudio2Face3DModule, UncnnAudio2Face3D)
