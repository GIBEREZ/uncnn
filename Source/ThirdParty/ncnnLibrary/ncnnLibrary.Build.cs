using System.IO;
using System.Linq;
using Microsoft.Extensions.Logging;
using UnrealBuildTool;

// 只接入用户已编译好的 ncnn。无需在 UE 构建过程中运行 CMake。
public class ncnnLibrary : ModuleRules
{
    public ncnnLibrary(ReadOnlyTargetRules Target) : base(Target)
    {
        Type = ModuleType.External;
        if (Target.Platform != UnrealTargetPlatform.Win64)
            return;

        string thirdParty = Path.Combine(PluginDirectory, "Source", "ThirdParty");
        string[] packages = Directory.GetDirectories(thirdParty, "ncnn_vulkan_*")
            .Concat(Directory.GetDirectories(thirdParty, "ncnn-*-windows-*")).ToArray();
        if (packages.Length == 0)
            throw new BuildException("uncnn 未找到 Win64 ncnn 预编译包。请将解压后的 ncnn_vulkan_* 或 ncnn-*-windows-* 文件夹复制到 {0}。", thirdParty);
        if (packages.Length > 1)
            throw new BuildException("uncnn 在 {0} 找到了多个 ncnn 包，请只保留一个。", thirdParty);

        // 官方 Windows 多架构包在 x64 子目录下提供头文件和库。
        string root = packages[0];
        if (Directory.Exists(Path.Combine(root, "x64")))
            root = Path.Combine(root, "x64");

        string include = Path.Combine(root, "include");
        string lib = Path.Combine(root, "lib");
        string headers = Path.Combine(include, "ncnn");
        RequireFile(Path.Combine(headers, "net.h"));
        RequireFile(Path.Combine(headers, "platform.h"));
        string exports = RequireFile(Path.Combine(headers, "ncnn_export.h"));
        PublicSystemIncludePaths.Add(include);
        PublicAdditionalLibraries.Add(RequireFile(Path.Combine(lib, "ncnn.lib")));

        // 静态库和 DLL 的导入库都叫 ncnn.lib，以同一包生成的导出头判断链接方式。
        bool shared = File.ReadAllText(exports).Contains("__declspec(dllimport)");
        Logger.LogInformation("uncnn: {NcnnMode} ncnn ({NcnnPath})", shared ? "shared" : "static", root);
        if (shared)
        {
            // 仅动态包需要将包内 DLL 暂存到插件的运行目录。
            const string dllPath = "Binaries/Win64/ncnn/ncnn.dll";
            string source = RequireFile(Path.Combine(root, "bin", "ncnn.dll"));
            RuntimeDependencies.Add("$(PluginDir)/" + dllPath, source, StagedFileType.NonUFS);
            PublicDelayLoadDLLs.Add("ncnn.dll");
            PublicDefinitions.Add("UNCNN_NCNN_DLL_PATH=\"" + dllPath + "\"");
            return;
        }

        PublicDefinitions.Add("NCNN_STATIC_DEFINE=1");
        // 不同版本的 Vulkan 静态包会把着色器编译器拆成不同的 .lib，仅链接当前包提供的依赖。
        foreach (string name in new[] {
            "glslang", "SPIRV", "glslang-default-resource-limits", "MachineIndependent",
            "OSDependent", "GenericCodeGen", "OGLCompiler", "HLSL", "SPIRV-Tools-opt", "SPIRV-Tools"
        })
        {
            string dependency = Path.Combine(lib, name + ".lib");
            if (File.Exists(dependency))
                PublicAdditionalLibraries.Add(RequireFile(dependency));
        }
    }

    private string RequireFile(string path)
    {
        if (!File.Exists(path))
            throw new BuildException("uncnn 缺少 {0}。请将完整的 Win64 ncnn 预编译包复制到 Source/ThirdParty/。", path);

        ExternalDependencies.Add(path);
        return path;
    }
}
