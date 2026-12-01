using UnrealBuildTool;
using System.IO;

public class UncnnPiperVits : ModuleRules
{
    public UncnnPiperVits(ReadOnlyTargetRules Target) : base(Target)
    {
        // 第三方推理实现独立编译，避免 UE 的 PCH 和宏污染 ncnn 头文件。
        PCHUsage = PCHUsageMode.NoPCHs;
        bUseUnity = false;
        PrivateDefinitions.Add("NOMINMAX=1");
        PublicDependencyModuleNames.Add("Core");
        PrivateDependencyModuleNames.AddRange(new[] { "Projects", "ncnnLibrary" });
        PrivateIncludePaths.Add(Path.Combine(PluginDirectory, "Source/ThirdParty/ncnnLibrary/Public/ncnn"));

        // 将网络权重和发音字典作为独立文件暂存，供运行时按路径读取。
        foreach (string file in Directory.GetFiles(Path.Combine(ModuleDirectory, "Models")))
        {
            RuntimeDependencies.Add(file, StagedFileType.NonUFS);
        }
    }
}
