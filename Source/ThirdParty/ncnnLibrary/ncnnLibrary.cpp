#if defined _WIN32 || defined _WIN64
    #include <Windows.h>
    // Windows 平台导出符号宏
    #define NCNNLIBRARY_API __declspec(dllexport)
#else
    #include <stdio.h>
    #define NCNNLIBRARY_API
#endif

// 以 C 方式导出测试函数，供外部模块调用
extern "C" NCNNLIBRARY_API void ncnnFunction()
{
#if defined _WIN32 || defined _WIN64
    MessageBox(NULL, TEXT("Loaded ncnn.dll from Third Party Plugin sample."), TEXT("Third Party Plugin"), MB_OK);
#else
    printf("Loaded ncnn from Third Party Plugin sample");
#endif
}