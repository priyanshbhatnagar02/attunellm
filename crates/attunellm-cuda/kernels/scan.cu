// Mamba 2's mixer. It must match the CPU reference in
// attunellm-cpu/src/scan.rs. Chunks come as `spans`, as in deltanet.cu.

#include "common.cuh"

namespace {

__device__ inline float silu(float x) { return x / (1.0f + expf(-x)); }

constexpr int MAX_TAPS = 8;
constexpr int THREADS = 256;    // of a head's block
constexpr int MOST_STATES = 64;  // a thread holds

// The shape of a mixer (attunellm_core's SelectiveScan).
struct Scan {
    int heads, head_dim, state, groups, taps;
    __host__ __device__ int inner() const { return heads * head_dim; }
    __host__ __device__ int conv() const { return inner() + 2 * groups * state; }
    __host__ __device__ int in_width() const { return inner() + conv() + heads; }
};

// A chunk's rows, clamped to the buffers' `max_rows`.
__device__ inline int span_rows(const unsigned int* s, int max_rows) {
    int first = static_cast<int>(s[0]);
    int n = static_cast<int>(s[1]);
    return first >= max_rows ? 0 : (n < max_rows - first ? n : max_rows - first);
}

// The causal convolution and SiLU: one thread per (chunk, channel), which keeps
// the last taps - 1 inputs. state: slots x (taps - 1) x channels, oldest first.
__global__ void scan_conv_kernel(const float* x, Scan m, const float* weight, const float* bias,
                                 const unsigned int* spans, int slots, int max_rows, float* state,
                                 float* y) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, width = m.conv(), keep = m.taps - 1;
    if (c >= width) return;
    const unsigned int* s = spans + 4 * blockIdx.y;
    const size_t first = s[0], in_width = m.in_width();
    const int n = span_rows(s, max_rows), slot = static_cast<int>(s[2]);
    if (slot >= slots) return;
    float* st = state + static_cast<size_t>(slot) * keep * width + c;
    float window[MAX_TAPS - 1], w[MAX_TAPS];
    for (int j = 0; j < m.taps; ++j) w[j] = weight[static_cast<size_t>(c) * m.taps + j];
    for (int j = 0; j < keep; ++j) window[j] = s[3] == 0 ? st[static_cast<size_t>(j) * width] : 0.0f;
    const float b = bias[c];
    const float* in = x + first * in_width + m.inner() + c;
    for (int t = 0; t < n; ++t, in += in_width) {
        float acc = b;
        for (int j = 0; j < keep; ++j) acc += w[j] * window[j];
        y[(first + t) * width + c] = silu(acc + w[keep] * *in);
        for (int j = 0; j + 1 < keep; ++j) window[j] = window[j + 1];
        window[keep - 1] = *in;
    }
    for (int j = 0; j < keep; ++j) st[static_cast<size_t>(j) * width] = window[j];
}

// The recurrence: one block per (chunk, head), a thread for each of a head's
// values and of `parts` parts of its states, which it holds from the chunk's
// first token to its last. Parts of a value are lanes next to each other.
// What the group writes and reads with is in shared memory, a token at a time.
__global__ void scan_kernel(const float* x, const float* y, Scan m, int parts, const float* decay,
                            const float* skip, const float* step_bias, const unsigned int* spans,
                            int slots, int max_rows, float* state, float* out) {
    extern __shared__ float both[];  // writes, then reads
    const int S = m.state, per = S / parts, head = blockIdx.x;
    const int thread = threadIdx.x, d = thread / parts, part = thread % parts;
    const bool works = d < m.head_dim;
    const unsigned int* s = spans + 4 * blockIdx.y;
    const size_t first = s[0], in_width = m.in_width(), conv = m.conv();
    const int n = span_rows(s, max_rows), slot = static_cast<int>(s[2]);
    if (slot >= slots || n <= 0) return;
    const int value = head * m.head_dim + d, group = head / (m.heads / m.groups);
    float* st = state + (static_cast<size_t>(slot) * m.inner() + value) * S + part * per;
    float h[MOST_STATES];
    for (int i = 0; i < per; ++i) h[i] = works && s[3] == 0 ? st[i] : 0.0f;
    const float a = decay[head], through = skip[head], more = step_bias[head];
    for (int t = 0; t < n; ++t) {
        const size_t row = first + t;
        const float* in = y + row * conv;
        for (int i = thread; i < 2 * S; i += blockDim.x) {
            int kind = i / S;  // 0 writes, 1 reads
            both[i] = in[m.inner() + (kind * m.groups + group) * S + i % S];
        }
        __syncthreads();
        float v = x[row * in_width + m.inner() + conv + head] + more;
        float step = fmaxf(v, 0.0f) + log1pf(expf(-fabsf(v)));
        float keep = expf(step * a);
        float sum = 0.0f;
        const float value_in = works ? in[value] : 0.0f;
        const float add = step * value_in;
        for (int i = 0; i < per; ++i) {
            h[i] = keep * h[i] + add * both[part * per + i];
            sum += h[i] * both[S + part * per + i];
        }
        for (int o = 1; o < parts; o *= 2) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if (works && part == 0) {
            float gate = x[row * in_width + value];
            out[row * m.inner() + value] = (sum + through * value_in) * silu(gate);
        }
        __syncthreads();
    }
    if (works)
        for (int i = 0; i < per; ++i) st[i] = h[i];
}

// RMSNorm of each group of heads, in place: one block per (row, group).
__global__ void scan_norm_kernel(const float* weight, float eps, int width, int groups, float* out) {
    extern __shared__ float sums[];  // one a warp
    const size_t at = (static_cast<size_t>(blockIdx.y) * groups + blockIdx.x) * width;
    float* row = out + at;
    const float* w = weight + static_cast<size_t>(blockIdx.x) * width;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) sum += row[i] * row[i];
    sum = warp_sum_all(sum);
    const int warps = blockDim.x / 32;
    if (threadIdx.x % 32 == 0) sums[threadIdx.x / 32] = sum;
    __syncthreads();
    sum = 0.0f;
    for (int i = 0; i < warps; ++i) sum += sums[i];
    const float scale = 1.0f / sqrtf(sum / static_cast<float>(width) + eps);
    for (int i = threadIdx.x; i < width; i += blockDim.x) row[i] *= scale * w[i];
}

}  // namespace

int atl_selective_scan(const float* x, int heads, int head_dim, int state_dim, int groups, int taps,
                       const float* conv, const float* conv_bias, const float* decay,
                       const float* skip, const float* step_bias, const float* norm, float eps,
                       const unsigned int* spans, int n_spans, int slots, int rows,
                       float* conv_state, float* state, float* scratch, float* out) {
    if (rows == 0 || n_spans == 0) return 0;
    const Scan m{heads, head_dim, state_dim, groups, taps};
    // As many parts as threads are left for, each of at least one state.
    int parts = 1;
    while (2 * parts * head_dim <= THREADS && 2 * parts <= state_dim && 2 * parts <= 32) parts *= 2;
    if (taps < 2 || taps > MAX_TAPS || head_dim > THREADS || state_dim / parts > MOST_STATES)
        return static_cast<int>(cudaErrorInvalidValue);
    const dim3 channels((m.conv() + BLOCK - 1) / BLOCK, n_spans);
    scan_conv_kernel<<<channels, BLOCK, 0, g_stream>>>(x, m, conv, conv_bias, spans, slots, rows,
                                                       conv_state, scratch);
    const dim3 each(heads, n_spans);
    scan_kernel<<<each, THREADS, 2 * state_dim * sizeof(float), g_stream>>>(
        x, scratch, m, parts, decay, skip, step_bias, spans, slots, rows, state, out);
    const dim3 norms(groups, rows);
    scan_norm_kernel<<<norms, THREADS, THREADS / 32 * sizeof(float), g_stream>>>(
        norm, eps, m.inner() / groups, groups, out);
    return launch_status();
}
