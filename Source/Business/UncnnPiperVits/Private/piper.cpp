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

#include "piper.h"

#include <stdio.h>
#include <filesystem>
#include <algorithm>
#include <cmath>

#include <ncnn/mat.h>
#include <ncnn/net.h>
#include <ncnn/layer.h>
#include <ncnn/c_api.h>

// 按指定轴反转张量。音频合成主路径的模型注册见 Piper::load。
class Flip : public ncnn::Layer
{
public:
    Flip()
    {
        one_blob_only = true;
    }

    virtual int load_param(const ncnn::ParamDict& pd)
    {
        axes = pd.get(0, ncnn::Mat());

        if (axes.w > 4)
        {
            // 最多处理四维张量。
            return -1;
        }

        return 0;
    }

    virtual int forward(const ncnn::Mat& bottom_blob, ncnn::Mat& top_blob, const ncnn::Option& opt) const
    {
        if (axes.empty())
        {
            top_blob = bottom_blob;
            return 0;
        }

        const int dims = bottom_blob.dims;
        const int w = bottom_blob.w;
        const int h = bottom_blob.h;
        const int d = bottom_blob.d;
        const int channels = bottom_blob.c;

        int axes_flag[4] = {0};
        bool flip_w = false;
        bool flip_h = false;
        bool flip_d = false;
        bool flip_c = false;
        {
            const int* axes_ptr = axes;
            for (int i = 0; i < axes.w; i++)
            {
                int axis = axes_ptr[i];
                // 将从末尾计数的负轴编号转换为正轴编号。
                if (axis < 0)
                    axis += dims;
                axes_flag[axis] = 1;
            }

            if (dims == 1)
            {
                flip_w = true;
            }
            else if (dims == 2)
            {
                if (axes_flag[0] == 1)
                    flip_h = true;
                if (axes_flag[1] == 1)
                    flip_w = true;
            }
            else if (dims == 3)
            {
                if (axes_flag[0] == 1)
                    flip_c = true;
                if (axes_flag[1] == 1)
                    flip_h = true;
                if (axes_flag[2] == 1)
                    flip_w = true;
            }
            else if (dims == 4)
            {
                if (axes_flag[0] == 1)
                    flip_c = true;
                if (axes_flag[1] == 1)
                    flip_d = true;
                if (axes_flag[2] == 1)
                    flip_h = true;
                if (axes_flag[3] == 1)
                    flip_w = true;
            }
        }

        top_blob.create_like(bottom_blob, opt.blob_allocator);
        if (top_blob.empty())
            return -100;

#pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < channels; q++)
        {
            for (int z = 0; z < d; z++)
            {
                for (int i = 0; i < h; i++)
                {
                    int q2 = flip_c ? channels - 1 - q : q;
                    int z2 = flip_d ? d - 1 - z : z;
                    int i2 = flip_h ? h - 1 - i : i;

                    const float* ptr = bottom_blob.channel(q2).depth(z2).row(i2);
                    float* outptr = top_blob.channel(q).depth(z).row(i);

                    if (flip_w)
                    {
                        ptr += w - 1;
                        for (int j = 0; j < w; j++)
                        {
                            *outptr++ = *ptr--;
                        }
                    }
                    else
                    {
                        memcpy(outptr, ptr, w * sizeof(float));
                    }
                }
            }
        }

        return 0;
    }

public:
    ncnn::Mat axes;
};

DEFINE_LAYER_CREATOR(Flip)

// 为文本注意力的键（K）裁剪或补齐相对位置嵌入。
class relative_embeddings_k_module : public ncnn::Layer
{
public:
    relative_embeddings_k_module()
    {
        one_blob_only = true;
    }

    virtual int forward(const ncnn::Mat& bottom_blob, ncnn::Mat& top_blob, const ncnn::Option& opt) const
    {
        const int window_size = 4;

        const int wsize = bottom_blob.w;
        const int len = bottom_blob.h;
        const int num_heads = bottom_blob.c;

        top_blob.create(len, len, num_heads);

        top_blob.fill(0.f);

#pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < num_heads; q++)
        {
            const ncnn::Mat x0 = bottom_blob.channel(q);
            ncnn::Mat out0 = top_blob.channel(q);

            for (int i = 0; i < len; i++)
            {
                const float* xptr = x0.row(i) + std::max(0, window_size - i);
                float* outptr = out0.row(i) + std::max(i - window_size, 0);
                const int wsize2 = std::min(len, i - window_size + wsize) - std::max(i - window_size, 0);
                for (int j = 0; j < wsize2; j++)
                {
                    *outptr++ = *xptr++;
                }
            }
        }

        return 0;
    }
};

DEFINE_LAYER_CREATOR(relative_embeddings_k_module)

// 为文本注意力的值（V）裁剪或补齐相对位置嵌入。
class relative_embeddings_v_module : public ncnn::Layer
{
public:
    relative_embeddings_v_module()
    {
        one_blob_only = true;
    }

    virtual int forward(const ncnn::Mat& bottom_blob, ncnn::Mat& top_blob, const ncnn::Option& opt) const
    {
        const int window_size = 4;

        const int wsize = window_size * 2 + 1;
        const int len = bottom_blob.h;
        const int num_heads = bottom_blob.c;

        top_blob.create(wsize, len, num_heads);

        top_blob.fill(0.f);

#pragma omp parallel for num_threads(opt.num_threads)
        for (int q = 0; q < num_heads; q++)
        {
            const ncnn::Mat x0 = bottom_blob.channel(q);
            ncnn::Mat out0 = top_blob.channel(q);

            for (int i = 0; i < len; i++)
            {
                const float* xptr = x0.row(i) + std::max(i - window_size, 0);
                float* outptr = out0.row(i) + std::max(0, window_size - i);
                const int wsize2 = std::min(len, i - window_size + wsize) - std::max(i - window_size, 0);
                for (int j = 0; j < wsize2; j++)
                {
                    *outptr++ = *xptr++;
                }
            }
        }

        return 0;
    }
};

DEFINE_LAYER_CREATOR(relative_embeddings_v_module)

// 时长预测器的自定义分段有理二次样条变换。
class piecewise_rational_quadratic_transform_module : public ncnn::Layer
{
public:
    piecewise_rational_quadratic_transform_module()
    {
        one_blob_only = false;
    }

    virtual int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs,
                        const ncnn::Option& opt) const
    {
        const ncnn::Mat& h = bottom_blobs[0];
        const ncnn::Mat& x1 = bottom_blobs[1];
        ncnn::Mat& outputs = top_blobs[0];

        const int num_bins = 10;
        const int filter_channels = 192;
        const bool reverse = true;
        const float tail_bound = 5.0f;
        const float DEFAULT_MIN_BIN_WIDTH = 1e-3f;
        const float DEFAULT_MIN_BIN_HEIGHT = 1e-3f;
        const float DEFAULT_MIN_DERIVATIVE = 1e-3f;

        const int batch_size = x1.w;
        const int h_params_per_item = 2 * num_bins + (num_bins - 1); // 29

        outputs = x1.clone();

        float* out_ptr = outputs;

#pragma omp parallel for num_threads(opt.num_threads)
        for (int i = 0; i < batch_size; ++i)
        {
            const float current_x = ((const float*)x1)[i];

            const float* h_data = h.row(i);

            if (current_x < -tail_bound || current_x > tail_bound)
            {
                continue;
            }

            std::vector<float> unnormalized_widths(num_bins);
            std::vector<float> unnormalized_heights(num_bins);
            std::vector<float> unnormalized_derivatives(num_bins + 1);

            const float inv_sqrt_filter_channels = 1.0f / sqrtf(filter_channels);
            for (int j = 0; j < num_bins; ++j)
            {
                unnormalized_widths[j] = h_data[j] * inv_sqrt_filter_channels;
            }
            for (int j = 0; j < num_bins; ++j)
            {
                unnormalized_heights[j] = h_data[num_bins + j] * inv_sqrt_filter_channels;
            }
            for (int j = 0; j < num_bins - 1; ++j)
            {
                unnormalized_derivatives[j + 1] = h_data[2 * num_bins + j];
            }

            const float constant = logf(expf(1.f - DEFAULT_MIN_DERIVATIVE) - 1.f);
            unnormalized_derivatives[0] = constant;
            unnormalized_derivatives[num_bins] = constant;

            const float left = -tail_bound, right = tail_bound;
            const float bottom = -tail_bound, top = tail_bound;

            // 用 Softmax 归一化各段宽度，再映射到约束区间。
            std::vector<float> widths(num_bins);
            float w_max = -INFINITY;
            for (float val : unnormalized_widths)
                w_max = std::max(w_max, val);
            float w_sum = 0.f;
            for (int j = 0; j < num_bins; ++j)
            {
                widths[j] = expf(unnormalized_widths[j] - w_max);
                w_sum += widths[j];
            }
            for (int j = 0; j < num_bins; ++j)
            {
                widths[j] =
                    DEFAULT_MIN_BIN_WIDTH + (1.f - DEFAULT_MIN_BIN_WIDTH * num_bins) * (widths[j] / w_sum);
            }

            // 累积宽度得到各段的横坐标边界。
            std::vector<float> cumwidths(num_bins + 1);
            cumwidths[0] = left;
            float current_w_sum = 0.f;
            for (int j = 0; j < num_bins - 1; ++j)
            {
                current_w_sum += widths[j];
                cumwidths[j + 1] = left + (right - left) * current_w_sum;
            }
            cumwidths[num_bins] = right;

            // 归一化各段高度。
            std::vector<float> heights(num_bins);
            float h_max = -INFINITY;
            for (float val : unnormalized_heights)
                h_max = std::max(h_max, val);
            float h_sum = 0.f;
            for (int j = 0; j < num_bins; ++j)
            {
                heights[j] = expf(unnormalized_heights[j] - h_max);
                h_sum += heights[j];
            }
            for (int j = 0; j < num_bins; ++j)
            {
                heights[j] =
                    DEFAULT_MIN_BIN_HEIGHT + (1.f - DEFAULT_MIN_BIN_HEIGHT * num_bins) * (heights[j] / h_sum);
            }

            // 累积高度得到各段的纵坐标边界。
            std::vector<float> cumheights(num_bins + 1);
            cumheights[0] = bottom;
            float current_h_sum = 0.f;
            for (int j = 0; j < num_bins - 1; ++j)
            {
                current_h_sum += heights[j];
                cumheights[j + 1] = bottom + (top - bottom) * current_h_sum;
            }
            cumheights[num_bins] = top;

            // 用 Softplus 约束样条边界的导数为正。
            std::vector<float> derivatives(num_bins + 1);
            for (int j = 0; j < num_bins + 1; ++j)
            {
                float x = unnormalized_derivatives[j];
                derivatives[j] =
                    DEFAULT_MIN_DERIVATIVE + (x > 0 ? x + logf(1.f + expf(-x)) : logf(1.f + expf(x)));
            }

            // 根据正向或反向求值选择查找区间。
            int bin_idx = 0;
            if (reverse)
            {
                auto it = std::upper_bound(cumheights.begin(), cumheights.end(), current_x);
                bin_idx = std::distance(cumheights.begin(), it) - 1;
            }
            else
            {
                auto it = std::upper_bound(cumwidths.begin(), cumwidths.end(), current_x);
                bin_idx = std::distance(cumwidths.begin(), it) - 1;
            }
            bin_idx = std::max(0, std::min(bin_idx, num_bins - 1));

            // 读取所选区间的边界和样条系数。
            const float input_cumwidths = cumwidths[bin_idx];
            const float input_bin_widths = cumwidths[bin_idx + 1] - cumwidths[bin_idx];
            const float input_cumheights = cumheights[bin_idx];
            const float input_heights = cumheights[bin_idx + 1] - cumheights[bin_idx];
            const float input_derivatives = derivatives[bin_idx];
            const float input_derivatives_plus_one = derivatives[bin_idx + 1];
            const float delta = input_heights / input_bin_widths;

            // 应用样条变换，反向求值时解二次方程。
            if (reverse)
            {
                float a = (current_x - input_cumheights) *
                              (input_derivatives + input_derivatives_plus_one - 2 * delta) +
                          input_heights * (delta - input_derivatives);
                float b = input_heights * input_derivatives -
                          (current_x - input_cumheights) *
                              (input_derivatives + input_derivatives_plus_one - 2 * delta);
                float c = -delta * (current_x - input_cumheights);
                float discriminant = b * b - 4 * a * c;
                discriminant = std::max(0.f, discriminant);
                float root = (2 * c) / (-b - sqrtf(discriminant));
                out_ptr[i] = root * input_bin_widths + input_cumwidths;
            }
            else
            {
                float theta = (current_x - input_cumwidths) / input_bin_widths;
                float theta_one_minus_theta = theta * (1 - theta);
                float numerator =
                    input_heights * (delta * theta * theta + input_derivatives * theta_one_minus_theta);
                float denominator = delta + ((input_derivatives + input_derivatives_plus_one - 2 * delta) *
                                             theta_one_minus_theta);
                out_ptr[i] = input_cumheights + numerator / denominator;
            }
        }

        return 0;
    }
};

DEFINE_LAYER_CREATOR(piecewise_rational_quadratic_transform_module)

int Piper::load(const wchar_t* directory)
{
    g2p.clear();

    emb_g.clear();
    enc_p.clear();
    dp.clear();
    flow.clear();
    dec.clear();

    // 注册名称须与导出的网络定义一致，ncnn 加载参数时按该名称创建层。
    enc_p.register_custom_layer("piper.train.vits.attentions.relative_embeddings_k_module",
                                relative_embeddings_k_module_layer_creator);
    enc_p.register_custom_layer("piper.train.vits.attentions.relative_embeddings_v_module",
                                relative_embeddings_v_module_layer_creator);

    dp.register_custom_layer("piper.train.vits.modules.piecewise_rational_quadratic_transform_module",
                             piecewise_rational_quadratic_transform_module_layer_creator);

    // 使用宽字符路径，支持将项目放在中文目录下。
    auto load_net = [&](ncnn::Net& net, const wchar_t* name)
    {
        const std::wstring stem = (std::filesystem::path(directory) / name).wstring();
        return net.load_param((stem + L".ncnn.param").c_str()) == 0 &&
               net.load_model((stem + L".ncnn.bin").c_str()) == 0;
    };
    has_multi_speakers = false;
    if (!g2p.load(directory) || !load_net(enc_p, L"zh_enc_p") || !load_net(dp, L"zh_dp") ||
        !load_net(flow, L"zh_flow") || !load_net(dec, L"zh_dec"))
        return -1;

    return 0;
}

void Piper::synthesize(const char* text, int speaker_id, float noise_scale, float length_scale,
                       float noise_scale_w, std::vector<short>& pcm)
{
    // 1. 将文本转为音素编号，按模型要求写入整数张量。
    ncnn::Mat sequence;
    {
        std::vector<int> sequence_ids;
        g2p.phonemize(text, sequence_ids);

        if (sequence_ids.size() < 3 || sequence_ids.size() > 2048)
            return;
        const int sequence_length = (int)sequence_ids.size();

        sequence.create(sequence_length);
        memcpy(sequence, sequence_ids.data(), sequence_length * sizeof(int));
    }

    // 2. 编码音素序列，得到文本隐表示和潜变量的均值、对数标准差。
    ncnn::Mat x;
    ncnn::Mat m_p;
    ncnn::Mat logs_p;
    {
        ncnn::Extractor ex = enc_p.create_extractor();

        if (ex.input("in0", sequence) != 0)
            return;

        if (ex.extract("out0", x) != 0)
            return;
        if (ex.extract("out1", m_p) != 0)
            return;
        if (ex.extract("out2", logs_p) != 0)
            return;
    }

    // 多说话人模型可额外提供说话人嵌入，当前中文权重走单说话人路径。
    ncnn::Mat g;
    if (has_multi_speakers)
    {
        ncnn::Mat speaker_id_mat(1);
        {
            int* p = speaker_id_mat;
            p[0] = speaker_id;
        }

        ncnn::Extractor ex = emb_g.create_extractor();

        if (ex.input("in0", speaker_id_mat) != 0)
            return;

        if (ex.extract("out0", g) != 0)
            return;

        g = g.reshape(1, g.w);
    }

    // 3. 将文本隐表示和随机扰动送入时长预测器，得到对数时长。
    ncnn::Mat logw;
    {
        ncnn::Mat noise(x.w, 2);
        for (int i = 0; i < noise.w * noise.h; i++)
        {
            noise[i] = rand() / (float)RAND_MAX * noise_scale_w;
        }

        ncnn::Extractor ex = dp.create_extractor();

        if (ex.input("in0", x) != 0)
            return;
        if (ex.input("in1", noise) != 0)
            return;

        if (has_multi_speakers)
            if (ex.input("in2", g) != 0)
                return;

        if (ex.extract("out0", logw) != 0)
            return;
    }

    // 4. 按预测时长将音素对齐到声学帧，并在帧级生成潜变量。
    ncnn::Mat z_p;
    {
        path_attention(logw, m_p, logs_p, noise_scale, length_scale, z_p);
    }

    // 5. 通过流模型变换帧级潜变量。
    ncnn::Mat z;
    {
        ncnn::Extractor ex = flow.create_extractor();

        if (ex.input("in0", z_p) != 0)
            return;

        if (has_multi_speakers)
            if (ex.input("in1", g) != 0)
                return;

        if (ex.extract("out0", z) != 0)
            return;
    }

    // 6. 将潜变量解码为浮点波形。
    ncnn::Mat o;
    {
        ncnn::Extractor ex = dec.create_extractor();

        if (ex.input("in0", z) != 0)
            return;

        if (has_multi_speakers)
            if (ex.input("in1", g) != 0)
                return;

        if (ex.extract("out0", o) != 0)
            return;
    }

    // 7. 按峰值归一化波形，并限制到 [-1, 1]。
    {
        float volume = 1.f;
        float absmax = 0.f;
        for (int i = 0; i < o.w; i++)
        {
            absmax = std::max(absmax, std::fabs(o[i]));
        }
        if (absmax > 1e-8)
        {
            for (int i = 0; i < o.w; i++)
            {
                float v = o[i] / absmax * volume;
                v = std::min(std::max(v, -1.f), 1.f);
                o[i] = v;
            }
        }
    }

    // 8. 将浮点波形量化为 16 位 PCM。
    {
        pcm.resize(o.w);
        for (int i = 0; i < o.w; i++)
        {
            pcm[i] = (short)(o[i] * 32767);
        }
    }
}

void Piper::path_attention(const ncnn::Mat& logw, const ncnn::Mat& m_p, const ncnn::Mat& logs_p,
                           float noise_scale, float length_scale, ncnn::Mat& z_p)
{
    const int x_lengths = logw.w;

    // 编码器为每个音素输出同样数量的均值与对数标准差。
    const int depth = m_p.h;

    // 把对数时长恢复为整数帧数，length_scale 用于缩放发音时长。
    std::vector<int> w_ceil(x_lengths);
    int y_lengths = 0;
    for (int i = 0; i < x_lengths; i++)
    {
        w_ceil[i] = (int)ceilf(expf(logw[i]) * length_scale);
        y_lengths += w_ceil[i];
    }

    z_p.create(y_lengths, depth);

    for (int i = 0; i < depth; i++)
    {
        const float* m_p_ptr = m_p.row(i);
        const float* logs_p_ptr = logs_p.row(i);
        float* ptr = z_p.row(i);

        for (int j = 0; j < x_lengths; j++)
        {
            const float m = m_p_ptr[j];
            const float nl = expf(logs_p_ptr[j]) * noise_scale;
            const int duration = w_ceil[j];

            for (int k = 0; k < duration; k++)
            {
                ptr[k] = m + (rand() / (float)RAND_MAX) * nl;
            }
            ptr += duration;
        }
    }
}
