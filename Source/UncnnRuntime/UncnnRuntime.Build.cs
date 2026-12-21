// Copyright Epic Games, Inc. All Rights Reserved.

using UnrealBuildTool;

public class UncnnRuntime : ModuleRules
{
    public UncnnRuntime(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;

        // Core 提供模块和平台接口，Projects 提供插件路径查询，ncnnLibrary 提供第三方库的链接与打包规则。
        PublicDependencyModuleNames.AddRange(new string[] { "Core", "ncnnLibrary", "Projects" });

        #region UncnnModels
        PublicDependencyModuleNames.AddRange(new[] { "CoreUObject", "DeveloperSettings" });
        // 这些开关同时控制业务模块依赖和模型打包；未启用时不编译对应推理源码。
        var project = Target.ProjectFile?.Directory;
        bool piperVitsEnabled = false;
        bool audio2Face3DEnabled = false;
        if (project != null)
        {
            ExternalDependencies.Add(System.IO.Path.Combine(project.FullName, "Config/DefaultGame.ini"));
            var config = ConfigCache.ReadHierarchy(ConfigHierarchyType.Game, project, Target.Platform);
            config.GetBool(
                "/Script/UncnnRuntime.UncnnSettings",
                "bEnablePiperVits",
                out piperVitsEnabled);
            config.GetBool(
                "/Script/UncnnRuntime.UncnnSettings",
                "bEnableAudio2Face3D",
                out audio2Face3DEnabled);
        }

        if (piperVitsEnabled && Target.Platform != UnrealTargetPlatform.Win64)
            throw new BuildException("中文 Piper VITS 当前只提供 Win64 版 ncnn 库。");
        if (audio2Face3DEnabled && Target.Platform != UnrealTargetPlatform.Win64)
            throw new BuildException("NVIDIA Audio2Face-3D 当前只提供 Win64 版 ncnn 库。");

        PublicDefinitions.Add("WITH_UNCNN_PIPER_VITS=" + (piperVitsEnabled ? "1" : "0"));
        PublicDefinitions.Add(
            "WITH_UNCNN_AUDIO2FACE3D=" + (audio2Face3DEnabled ? "1" : "0"));

        if (piperVitsEnabled)
            PublicDependencyModuleNames.Add("UncnnPiperVits");
        if (audio2Face3DEnabled)
            PublicDependencyModuleNames.Add("UncnnAudio2Face3D");
        #endregion
    }
}
