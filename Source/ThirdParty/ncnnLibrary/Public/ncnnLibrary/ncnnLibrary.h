#pragma once

#ifdef _WIN32
	#ifdef NCNNLIBRARY_EXPORTS
		#define NCNNLIBRARY_API __declspec(dllexport)
	#else
		#define NCNNLIBRARY_API __declspec(dllimport)
	#endif
#else
	#define NCNNLIBRARY_API
#endif

// 声明导出的测试函数，外部模块可以通过该函数验证 DLL 是否已正确加载
extern "C" NCNNLIBRARY_API void ncnnFunction();
