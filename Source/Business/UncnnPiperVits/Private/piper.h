// Tencent is pleased to support the open source community by making ncnn available.
//
// Copyright (C) 2025 THL A29 Limited, a Tencent company. All rights reserved.
//
// Licensed under the BSD 3-Clause License (the "License"); you may not use this file except
// in compliance with the License. You may obtain a copy of the License at
//
// https://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software distributed
// under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
// CONDITIONS OF ANY KIND, either express or implied. See the License for the
// specific language governing permissions and limitations under the License.

#ifndef PIPER_H
#define PIPER_H

#include <ncnn/net.h>

#include "simpleg2p.h"

// 按 VITS 的推理顺序调度多个 ncnn 子网络，输出 16 位 PCM。
class Piper
{
public:
    int load(const wchar_t* directory);

    void synthesize(const char* text, int speaker, float noise_scale, float length_scale, float noise_scale_w,
                    std::vector<short>& pcm);

protected:
    void path_attention(const ncnn::Mat& logw, const ncnn::Mat& m_p, const ncnn::Mat& logs_p,
                        float noise_scale, float length_scale, ncnn::Mat& z_p);

protected:
    SimpleG2P g2p; // 将 UTF-8 文本转换为模型的音素编号。
    bool has_multi_speakers;
    ncnn::Net emb_g; // 多说话人嵌入，当前加载的中文模型为单说话人。
    ncnn::Net enc_p; // 文本编码器，生成隐表示及潜变量参数。
    ncnn::Net dp;    // 时长预测器，预测各音素的帧数。
    ncnn::Net flow;  // 流模型，将对齐后的潜变量送入解码空间。
    ncnn::Net dec;   // 波形解码器。
};

#endif // PIPER_H
