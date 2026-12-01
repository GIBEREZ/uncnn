#pragma once

#include "CoreMinimal.h"

// UE 与 Piper 的内部桥接函数，将合成得到的 16 位单声道 PCM 追加到 Samples。
bool UncnnSynthesizePiper(const FString& Directory, const FString& Text, TArray<int16>& Samples);
