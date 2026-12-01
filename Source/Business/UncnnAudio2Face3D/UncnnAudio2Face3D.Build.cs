using UnrealBuildTool;
using System.IO;

public class UncnnAudio2Face3D : ModuleRules
{
    public UncnnAudio2Face3D(ReadOnlyTargetRules Target) : base(Target)
    {
        // ncnn 头文件不使用 UE 的 PCH，避免 Windows 宏和 UE 宏互相污染。
        PCHUsage = PCHUsageMode.NoPCHs;
        bUseUnity = false;
        PrivateDefinitions.Add("NOMINMAX=1");

        PublicDependencyModuleNames.AddRange(new[] { "Core", "ncnnLibrary" });
        PrivateDependencyModuleNames.AddRange(new[] { "Projects" });
        PrivateIncludePaths.Add(Path.Combine(PluginDirectory, "Source/ThirdParty/ncnnLibrary/Public/ncnn"));

        // 将网络定义、权重和后处理资源作为独立文件暂存。
        string modelDirectory = Path.Combine(ModuleDirectory, "Models");
        foreach (string file in Directory.GetFiles(modelDirectory))
        {
            RuntimeDependencies.Add(file, StagedFileType.NonUFS);
        }
    }
}
