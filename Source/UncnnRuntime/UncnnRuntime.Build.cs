// Copyright Epic Games, Inc. All Rights Reserved.

using UnrealBuildTool;

public class UncnnRuntime : ModuleRules
{
    public UncnnRuntime(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;

        // Core 提供模块和平台接口，Projects 提供插件路径查询，ncnnLibrary 提供第三方库的链接与打包规则。
        PublicDependencyModuleNames.AddRange(new string[] { "Core", "ncnnLibrary", "Projects" });
    }
}
