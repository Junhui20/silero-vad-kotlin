#include <jni.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#define FRAME 512
#define CONTEXT 64
#define PAD 64
#define WINDOW 256
#define HOP 128
#define BINS 129
#define HIDDEN 128
#define FRAMES 4

static const int CONV_IN[4]  = {129, 128, 64, 64};
static const int CONV_OUT[4] = {128, 64, 64, 128};

typedef struct {
    // Repacked conv weights: [outCh][3][inCh] for contiguous branchless dot products
    float *conv_w[4];
    float *conv_b[4];
    // LSTM: [4*HIDDEN][HIDDEN]
    float *w_ih;
    float *w_hh;
    float *b_sum; // b_ih + b_hh
    float *out_w;
    float out_b;
    // Precomputed FFT tables
    float hann[WINDOW];
    float cos_t[WINDOW / 2];
    float sin_t[WINDOW / 2];
    uint8_t bitrev[WINDOW];
} SileroWeights;

static inline float fast_sigmoid(float v) {
    return 1.0f / (1.0f + expf(-v));
}

static inline float dot(const float * restrict a, const float * restrict b, int n) {
#ifdef __ARM_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = vmlaq_f32(acc0, vld1q_f32(a + i),     vld1q_f32(b + i));
        acc1 = vmlaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    acc0 = vaddq_f32(acc0, acc1);
    for (; i + 4 <= n; i += 4) {
        acc0 = vmlaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float32x2_t sum2 = vadd_f32(vget_low_f32(acc0), vget_high_f32(acc0));
    float s = vget_lane_f32(vpadd_f32(sum2, sum2), 0);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
#else
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
#endif
}

// inp is [len + 2][inCh] with row 0 and row len+1 zeroed.
// out is [outLen + 2][outCh] when pad_out != 0, else [outLen][outCh].
static void conv1d_relu(const float * restrict inp, int inCh, int len,
                        const float * restrict w, const float * restrict b,
                        int outCh, int stride, float * restrict out, int pad_out) {
    int outLen = (len - 1) / stride + 1;
    if (pad_out) {
        memset(out, 0, (size_t)outCh * sizeof(float));
        memset(out + (size_t)(outLen + 1) * outCh, 0, (size_t)outCh * sizeof(float));
    }
    int base_row = pad_out ? 1 : 0;
    int klen = 3 * inCh;
    for (int t = 0; t < outLen; t++) {
        const float *in_ptr = inp + (size_t)(t * stride) * inCh;
        float *out_row = out + (size_t)(base_row + t) * outCh;
        for (int o = 0; o < outCh; o++) {
            float s = b[o] + dot(w + (size_t)o * klen, in_ptr, klen);
            out_row[o] = s > 0.0f ? s : 0.0f;
        }
    }
}

static void free_weights(SileroWeights *w) {
    if (!w) return;
    for (int k = 0; k < 4; k++) {
        free(w->conv_w[k]);
        free(w->conv_b[k]);
    }
    free(w->w_ih);
    free(w->w_hh);
    free(w->b_sum);
    free(w->out_w);
    free(w);
}

static int read_floats(const uint8_t *src, size_t total, size_t *pos, float *dst, size_t count) {
    size_t bytes = count * sizeof(float);
    if (*pos + bytes > total) return 0;
    memcpy(dst, src + *pos, bytes);
    *pos += bytes;
    return 1;
}

JNIEXPORT jlong JNICALL
Java_io_github_junhui20_silerovad_SileroVad_nativeLoadWeights(JNIEnv *env, jclass clazz, jbyteArray data) {
    (void)clazz;
    if (!data) return 0;
    jsize len = (*env)->GetArrayLength(env, data);
    if (len < 8) return 0;
    jbyte *bytes = (*env)->GetByteArrayElements(env, data, NULL);
    if (!bytes) return 0;

    const uint8_t *src = (const uint8_t *)bytes;
    size_t total = (size_t)len;
    size_t pos = 0;

    if (memcmp(src, "SVAD5", 5) != 0) {
        (*env)->ReleaseByteArrayElements(env, data, bytes, JNI_ABORT);
        return 0;
    }
    pos = 8;

    // Skip STFT basis [2 * BINS * WINDOW] floats (FFT computes the exact same periodic-Hann DFT)
    size_t basis_bytes = (size_t)(2 * BINS * WINDOW) * sizeof(float);
    if (pos + basis_bytes > total) {
        (*env)->ReleaseByteArrayElements(env, data, bytes, JNI_ABORT);
        return 0;
    }
    pos += basis_bytes;

    SileroWeights *w = (SileroWeights *)calloc(1, sizeof(SileroWeights));
    if (!w) {
        (*env)->ReleaseByteArrayElements(env, data, bytes, JNI_ABORT);
        return 0;
    }

    int ok = 1;
    for (int k = 0; k < 4 && ok; k++) {
        int ic = CONV_IN[k], oc = CONV_OUT[k];
        size_t n = (size_t)oc * ic * 3;
        float *raw = (float *)malloc(n * sizeof(float));
        w->conv_w[k] = (float *)malloc(n * sizeof(float));
        w->conv_b[k] = (float *)malloc((size_t)oc * sizeof(float));
        if (!raw || !w->conv_w[k] || !w->conv_b[k] ||
            !read_floats(src, total, &pos, raw, n) ||
            !read_floats(src, total, &pos, w->conv_b[k], (size_t)oc)) {
            ok = 0;
        } else {
            for (int o = 0; o < oc; o++) {
                for (int c = 0; c < ic; c++) {
                    w->conv_w[k][(o * 3 + 0) * ic + c] = raw[(o * ic + c) * 3 + 0];
                    w->conv_w[k][(o * 3 + 1) * ic + c] = raw[(o * ic + c) * 3 + 1];
                    w->conv_w[k][(o * 3 + 2) * ic + c] = raw[(o * ic + c) * 3 + 2];
                }
            }
        }
        free(raw);
    }

    size_t mat = (size_t)4 * HIDDEN * HIDDEN;
    float *b_ih = NULL;
    float *b_hh = NULL;
    if (ok) {
        w->w_ih = (float *)malloc(mat * sizeof(float));
        w->w_hh = (float *)malloc(mat * sizeof(float));
        w->b_sum = (float *)malloc(4 * HIDDEN * sizeof(float));
        w->out_w = (float *)malloc(HIDDEN * sizeof(float));
        b_ih = (float *)malloc(4 * HIDDEN * sizeof(float));
        b_hh = (float *)malloc(4 * HIDDEN * sizeof(float));
        if (!w->w_ih || !w->w_hh || !w->b_sum || !w->out_w || !b_ih || !b_hh ||
            !read_floats(src, total, &pos, w->w_ih, mat) ||
            !read_floats(src, total, &pos, w->w_hh, mat) ||
            !read_floats(src, total, &pos, b_ih, 4 * HIDDEN) ||
            !read_floats(src, total, &pos, b_hh, 4 * HIDDEN) ||
            !read_floats(src, total, &pos, w->out_w, HIDDEN) ||
            !read_floats(src, total, &pos, &w->out_b, 1) ||
            pos != total) {
            ok = 0;
        } else {
            for (int i = 0; i < 4 * HIDDEN; i++) w->b_sum[i] = b_ih[i] + b_hh[i];
        }
    }
    free(b_ih);
    free(b_hh);
    (*env)->ReleaseByteArrayElements(env, data, bytes, JNI_ABORT);

    if (!ok) {
        free_weights(w);
        return 0;
    }

    for (int i = 0; i < WINDOW; i++) {
        w->hann[i] = (float)(0.5 - 0.5 * cos(2.0 * M_PI * i / WINDOW));
        uint8_t r = 0;
        for (int b = 0; b < 8; b++) r = (uint8_t)((r << 1) | ((i >> b) & 1));
        w->bitrev[i] = r;
    }
    for (int i = 0; i < WINDOW / 2; i++) {
        w->cos_t[i] = (float)cos(2.0 * M_PI * i / WINDOW);
        w->sin_t[i] = (float)sin(2.0 * M_PI * i / WINDOW);
    }

    return (jlong)(intptr_t)w;
}

JNIEXPORT jfloat JNICALL
Java_io_github_junhui20_silerovad_SileroVad_nativeProcess(
        JNIEnv *env, jclass clazz,
        jlong weightsHandle,
        jfloatArray frameArr,
        jfloatArray contextArr,
        jfloatArray hArr,
        jfloatArray cArr) {
    (void)clazz;
    const SileroWeights *w = (const SileroWeights *)(intptr_t)weightsHandle;
    if (!w) return 0.0f;

    float frame[FRAME];
    float context[CONTEXT];
    float h[HIDDEN];
    float c[HIDDEN];

    (*env)->GetFloatArrayRegion(env, frameArr, 0, FRAME, frame);
    (*env)->GetFloatArrayRegion(env, contextArr, 0, CONTEXT, context);
    (*env)->GetFloatArrayRegion(env, hArr, 0, HIDDEN, h);
    (*env)->GetFloatArrayRegion(env, cArr, 0, HIDDEN, c);

    float x[CONTEXT + FRAME + PAD];
    memcpy(x, context, CONTEXT * sizeof(float));
    memcpy(x + CONTEXT, frame, FRAME * sizeof(float));
    int n = CONTEXT + FRAME;
    for (int i = 0; i < PAD; i++) x[n + i] = x[n - 2 - i];
    memcpy(context, frame + (FRAME - CONTEXT), CONTEXT * sizeof(float));

    float re[WINDOW];
    float im[WINDOW];
    float f0[(FRAMES + 2) * BINS];
    memset(f0, 0, BINS * sizeof(float));
    memset(f0 + (FRAMES + 1) * BINS, 0, BINS * sizeof(float));

    for (int t = 0; t < FRAMES; t++) {
        const float *xp = x + t * HOP;
        for (int j = 0; j < WINDOW; j++) {
            int r = w->bitrev[j];
            re[r] = xp[j] * w->hann[j];
            im[r] = 0.0f;
        }
        for (int size = 2; size <= WINDOW; size <<= 1) {
            int half = size >> 1;
            int step = WINDOW / size;
            for (int start = 0; start < WINDOW; start += size) {
                for (int k = 0; k < half; k++) {
                    float wr = w->cos_t[k * step];
                    float wi = -w->sin_t[k * step];
                    int a = start + k;
                    int b = a + half;
                    float tr = re[b] * wr - im[b] * wi;
                    float ti = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - tr; im[b] = im[a] - ti;
                    re[a] += tr; im[a] += ti;
                }
            }
        }
        float *row = f0 + (t + 1) * BINS;
        for (int b = 0; b < BINS; b++) {
            row[b] = sqrtf(re[b] * re[b] + im[b] * im[b]);
        }
    }

    float f1[(4 + 2) * 128];
    float f2[(2 + 2) * 64];
    float f3[(1 + 2) * 64];
    float f4[128];

    conv1d_relu(f0, 129, 4, w->conv_w[0], w->conv_b[0], 128, 1, f1, 1);
    conv1d_relu(f1, 128, 4, w->conv_w[1], w->conv_b[1], 64,  2, f2, 1);
    conv1d_relu(f2, 64,  2, w->conv_w[2], w->conv_b[2], 64,  2, f3, 1);
    conv1d_relu(f3, 64,  1, w->conv_w[3], w->conv_b[3], 128, 1, f4, 0);

    float gates[4 * HIDDEN];
    for (int g = 0; g < 4 * HIDDEN; g++) {
        gates[g] = w->b_sum[g]
            + dot(w->w_ih + g * HIDDEN, f4, HIDDEN)
            + dot(w->w_hh + g * HIDDEN, h, HIDDEN);
    }

    float out = w->out_b;
    for (int j = 0; j < HIDDEN; j++) {
        float i_g = fast_sigmoid(gates[j]);
        float f_g = fast_sigmoid(gates[HIDDEN + j]);
        float g_g = tanhf(gates[2 * HIDDEN + j]);
        float o_g = fast_sigmoid(gates[3 * HIDDEN + j]);
        c[j] = f_g * c[j] + i_g * g_g;
        h[j] = o_g * tanhf(c[j]);
        if (h[j] > 0.0f) out += w->out_w[j] * h[j];
    }

    (*env)->SetFloatArrayRegion(env, contextArr, 0, CONTEXT, context);
    (*env)->SetFloatArrayRegion(env, hArr, 0, HIDDEN, h);
    (*env)->SetFloatArrayRegion(env, cArr, 0, HIDDEN, c);

    return fast_sigmoid(out);
}
