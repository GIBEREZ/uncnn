// 外部模块描述预编译的 ncnn 库，UBT 不会编译此目录中的示例 C++ 文件。

using System.IO;
using UnrealBuildTool;

public class ncnnLibrary : ModuleRules
{
	public ncnnLibrary(ReadOnlyTargetRules Target) : base(Target)
	{
		Type = ModuleType.External;
		PublicSystemIncludePaths.Add("$(ModuleDir)/Public");

		if (Target.Platform == UnrealTargetPlatform.Win64)
		{
			// 添加导入库
			PublicAdditionalLibraries.Add(Path.Combine(ModuleDirectory, "x64", "Release", "ncnn.lib"));

			// 延迟加载 DLL，确保我们先自己定位好 DLL 的加载位置
			PublicDelayLoadDLLs.Add("ncnn.dll");

			// 打包时收集插件 Binaries/Win64 中已有的 DLL。
			RuntimeDependencies.Add("$(PluginDir)/Binaries/Win64/ncnn.dll");
		}
	}
}
