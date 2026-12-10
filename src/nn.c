#include "nn.h"

#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MLP_MAGIC 0x4E4E5A57u /* "WZNN" */
#define MLP_VERSION 1
#define MLP_MAX_WIDTH 65536 /* sanity bound on layer sizes */

static void *xcalloc(size_t count, size_t size) {
    void *p = calloc(count, size);
    if (!p) {
        fprintf(stderr, "out of memory\n");
        exit(EXIT_FAILURE);
    }
    return p;
}

/* Allocates an uninitialised network and points the layer views into params. */
static Mlp *mlp_alloc(int num_layers, const int *sizes, Activation activation) {
    if (num_layers < 1 || num_layers > MLP_MAX_LAYERS) return NULL;
    Mlp *net = xcalloc(1, sizeof *net);
    net->num_layers = num_layers;
    net->activation = activation;
    long total = 0;
    for (int l = 0; l <= num_layers; l++) {
        if (sizes[l] <= 0 || sizes[l] > MLP_MAX_WIDTH) {
            free(net);
            return NULL;
        }
        net->sizes[l] = sizes[l];
    }
    for (int l = 0; l < num_layers; l++) total += (long)sizes[l] * sizes[l + 1] + sizes[l + 1];
    if (total > (1L << 28)) {
        free(net);
        return NULL;
    }
    net->num_params = (int)total;
    net->params = xcalloc((size_t)total, sizeof(float));
    float *p = net->params;
    for (int l = 0; l < num_layers; l++) {
        net->weights[l] = p;
        p += sizes[l] * sizes[l + 1];
        net->biases[l] = p;
        p += sizes[l + 1];
    }
    return net;
}

Mlp *mlp_create(int num_layers, const int *sizes, Activation activation, Rng *rng) {
    Mlp *net = mlp_alloc(num_layers, sizes, activation);
    if (!net) return NULL;
    for (int l = 0; l < num_layers; l++) {
        int fan_in = sizes[l];
        bool hidden = l < num_layers - 1;
        /* He init for ReLU layers, Xavier-style for tanh and for the linear output. */
        double gain = (hidden && activation == ACT_RELU) ? 2.0 : 1.0;
        double std = sqrt(gain / fan_in);
        int count = sizes[l] * sizes[l + 1];
        for (int i = 0; i < count; i++) net->weights[l][i] = (float)(std * rng_normal(rng));
        /* biases stay at zero */
    }
    return net;
}

Mlp *mlp_clone(const Mlp *net) {
    Mlp *copy = mlp_alloc(net->num_layers, net->sizes, net->activation);
    memcpy(copy->params, net->params, sizeof(float) * (size_t)net->num_params);
    return copy;
}

void mlp_free(Mlp *net) {
    if (!net) return;
    free(net->params);
    free(net);
}

MlpScratch *mlp_scratch_create(const Mlp *net) {
    MlpScratch *s = xcalloc(1, sizeof *s);
    for (int l = 0; l <= net->num_layers; l++) {
        s->act[l] = xcalloc((size_t)net->sizes[l], sizeof(float));
        s->grad[l] = xcalloc((size_t)net->sizes[l], sizeof(float));
    }
    return s;
}

void mlp_scratch_free(MlpScratch *s) {
    if (!s) return;
    for (int l = 0; l <= MLP_MAX_LAYERS; l++) {
        free(s->act[l]);
        free(s->grad[l]);
    }
    free(s);
}

const float *mlp_forward(const Mlp *net, MlpScratch *s, const float *input) {
    memcpy(s->act[0], input, sizeof(float) * (size_t)net->sizes[0]);
    for (int l = 0; l < net->num_layers; l++) {
        const int in = net->sizes[l], out = net->sizes[l + 1];
        const float *x = s->act[l];
        const float *w = net->weights[l];
        float *y = s->act[l + 1];
        memcpy(y, net->biases[l], sizeof(float) * (size_t)out);
        for (int i = 0; i < in; i++) {
            const float xi = x[i];
            if (xi == 0.0f) continue; /* sparse inputs: skip the zeros */
            const float *row = w + (size_t)i * out;
            for (int o = 0; o < out; o++) y[o] += xi * row[o];
        }
        if (l == net->num_layers - 1) break; /* linear output layer */
        if (net->activation == ACT_RELU) {
            for (int o = 0; o < out; o++) y[o] = y[o] > 0.0f ? y[o] : 0.0f;
        } else {
            for (int o = 0; o < out; o++) y[o] = tanhf(y[o]);
        }
    }
    return s->act[net->num_layers];
}

/* Derivative of the hidden activation, expressed from its output value. */
static inline float activation_slope(Activation act, float y) {
    return act == ACT_RELU ? (y > 0.0f ? 1.0f : 0.0f) : 1.0f - y * y;
}

float mlp_backward(const Mlp *net, MlpScratch *s, int k, float target, float *grad) {
    const int last = net->num_layers - 1;
    const float err = s->act[last + 1][k] - target;

    /* Output layer: only output k carries a gradient. */
    {
        const int in = net->sizes[last], out = net->sizes[last + 1];
        const float *x = s->act[last];
        const float *w = net->weights[last];
        float *gw = grad + (net->weights[last] - net->params);
        float *gb = grad + (net->biases[last] - net->params);
        gb[k] += err;
        for (int i = 0; i < in; i++) gw[(size_t)i * out + k] += x[i] * err;
        if (last > 0) {
            float *gx = s->grad[last];
            for (int i = 0; i < in; i++)
                gx[i] = w[(size_t)i * out + k] * err * activation_slope(net->activation, x[i]);
        }
    }

    /* Hidden layers, from the top down. */
    for (int l = last - 1; l >= 0; l--) {
        const int in = net->sizes[l], out = net->sizes[l + 1];
        const float *x = s->act[l];
        const float *gy = s->grad[l + 1];
        const float *w = net->weights[l];
        float *gw = grad + (net->weights[l] - net->params);
        float *gb = grad + (net->biases[l] - net->params);
        for (int o = 0; o < out; o++) gb[o] += gy[o];
        for (int i = 0; i < in; i++) {
            const float xi = x[i];
            if (xi == 0.0f) continue;
            float *row = gw + (size_t)i * out;
            for (int o = 0; o < out; o++) row[o] += xi * gy[o];
        }
        if (l == 0) break; /* no gradient needed for the inputs */
        float *gx = s->grad[l];
        for (int i = 0; i < in; i++) {
            const float slope = activation_slope(net->activation, x[i]);
            if (slope == 0.0f) {
                gx[i] = 0.0f;
                continue;
            }
            const float *row = w + (size_t)i * out;
            float sum = 0.0f;
#pragma omp simd reduction(+ : sum)
            for (int o = 0; o < out; o++) sum += row[o] * gy[o];
            gx[i] = sum * slope;
        }
    }
    return 0.5f * err * err;
}

MlpBatch *mlp_batch_create(const Mlp *net, int max_batch) {
    MlpBatch *bt = xcalloc(1, sizeof *bt);
    bt->max_batch = max_batch;
    for (int l = 0; l <= net->num_layers; l++) {
        bt->act[l] = xcalloc((size_t)max_batch * net->sizes[l], sizeof(float));
        bt->grad[l] = xcalloc((size_t)max_batch * net->sizes[l], sizeof(float));
    }
    bt->err = xcalloc((size_t)max_batch, sizeof(float));
    bt->sq_err = xcalloc((size_t)max_batch, sizeof(float));
    return bt;
}

void mlp_batch_free(MlpBatch *bt) {
    if (!bt) return;
    for (int l = 0; l <= MLP_MAX_LAYERS; l++) {
        free(bt->act[l]);
        free(bt->grad[l]);
    }
    free(bt->err);
    free(bt->sq_err);
    free(bt);
}

#define SAMPLE_BLOCK 8 /* samples sharing each weight row while it is in L1 cache */
#define ROW_BLOCK 8    /* weight-gradient rows computed together */

static inline int min_int(int a, int b) { return a < b ? a : b; }

/* Forward pass of layer l for every sample of the batch. */
static void batch_forward_layer(const Mlp *net, MlpBatch *bt, int l, int count) {
    const int in = net->sizes[l], out = net->sizes[l + 1];
    const bool hidden = l < net->num_layers - 1;
    const float *w = net->weights[l], *bias = net->biases[l], *x = bt->act[l];
    float *y = bt->act[l + 1];
    const int blocks = (count + SAMPLE_BLOCK - 1) / SAMPLE_BLOCK;
#pragma omp for schedule(static)
    for (int blk = 0; blk < blocks; blk++) {
        const int b0 = blk * SAMPLE_BLOCK, b1 = min_int(count, b0 + SAMPLE_BLOCK);
        for (int b = b0; b < b1; b++) memcpy(y + (size_t)b * out, bias, sizeof(float) * (size_t)out);
        for (int i = 0; i < in; i++) {
            const float *row = w + (size_t)i * out;
            for (int b = b0; b < b1; b++) {
                const float xi = x[(size_t)b * in + i];
                if (xi == 0.0f) continue;
                float *yb = y + (size_t)b * out;
                for (int o = 0; o < out; o++) yb[o] += xi * row[o];
            }
        }
        if (!hidden) continue;
        for (int b = b0; b < b1; b++) {
            float *yb = y + (size_t)b * out;
            if (net->activation == ACT_RELU) {
                for (int o = 0; o < out; o++) yb[o] = yb[o] > 0.0f ? yb[o] : 0.0f;
            } else {
                for (int o = 0; o < out; o++) yb[o] = tanhf(yb[o]);
            }
        }
    }
}

void mlp_batch_gradient(const Mlp *net, MlpBatch *bt, int count, const int *actions, const float *targets,
                        float *grad) {
    assert(count >= 1 && count <= bt->max_batch);
    const int last = net->num_layers - 1;
    for (int l = 0; l <= last; l++) batch_forward_layer(net, bt, l, count);

    /* Output layer: sample b only has a gradient on output actions[b]. */
    {
        const int in = net->sizes[last], out = net->sizes[last + 1];
        const float *x = bt->act[last], *w = net->weights[last];
        float *gw = grad + (net->weights[last] - net->params);
        float *gb = grad + (net->biases[last] - net->params);
#pragma omp for schedule(static)
        for (int b = 0; b < count; b++) {
            const float e = bt->act[last + 1][(size_t)b * out + actions[b]] - targets[b];
            bt->sq_err[b] = e * e;
            bt->err[b] = e / (float)count;
        }
#pragma omp for schedule(static)
        for (int i = 0; i < in; i++) {
            float *row = gw + (size_t)i * out;
            memset(row, 0, sizeof(float) * (size_t)out);
            for (int b = 0; b < count; b++) row[actions[b]] += x[(size_t)b * in + i] * bt->err[b];
        }
#pragma omp single
        {
            memset(gb, 0, sizeof(float) * (size_t)out);
            for (int b = 0; b < count; b++) gb[actions[b]] += bt->err[b];
        }
        if (last > 0) {
            float *gx = bt->grad[last];
#pragma omp for schedule(static)
            for (int b = 0; b < count; b++)
                for (int i = 0; i < in; i++) {
                    const float xi = x[(size_t)b * in + i];
                    gx[(size_t)b * in + i] =
                        w[(size_t)i * out + actions[b]] * bt->err[b] * activation_slope(net->activation, xi);
                }
        }
    }

    /* Hidden layers, from the top down. */
    for (int l = last - 1; l >= 0; l--) {
        const int in = net->sizes[l], out = net->sizes[l + 1];
        const float *x = bt->act[l], *gy = bt->grad[l + 1], *w = net->weights[l];
        float *gw = grad + (net->weights[l] - net->params);
        float *gb = grad + (net->biases[l] - net->params);

        /* Weight gradient: gw[i][o] = sum over samples of x[b][i] * gy[b][o]. Rows are split
         * between threads; a block of rows stays in L1 while all samples are added to it. */
        const int row_blocks = (in + ROW_BLOCK - 1) / ROW_BLOCK;
#pragma omp for schedule(static)
        for (int rb = 0; rb < row_blocks; rb++) {
            const int i0 = rb * ROW_BLOCK, i1 = min_int(in, i0 + ROW_BLOCK);
            memset(gw + (size_t)i0 * out, 0, sizeof(float) * (size_t)(i1 - i0) * out);
            for (int b = 0; b < count; b++) {
                const float *xb = x + (size_t)b * in, *gyb = gy + (size_t)b * out;
                for (int i = i0; i < i1; i++) {
                    const float xi = xb[i];
                    if (xi == 0.0f) continue;
                    float *row = gw + (size_t)i * out;
                    for (int o = 0; o < out; o++) row[o] += xi * gyb[o];
                }
            }
        }
#pragma omp for schedule(static)
        for (int o = 0; o < out; o++) {
            float sum = 0.0f;
            for (int b = 0; b < count; b++) sum += gy[(size_t)b * out + o];
            gb[o] = sum;
        }
        if (l == 0) break; /* no gradient needed for the inputs */

        /* Gradient flowing to the previous layer, by blocks of samples. */
        float *gx = bt->grad[l];
        const int blocks = (count + SAMPLE_BLOCK - 1) / SAMPLE_BLOCK;
#pragma omp for schedule(static)
        for (int blk = 0; blk < blocks; blk++) {
            const int b0 = blk * SAMPLE_BLOCK, b1 = min_int(count, b0 + SAMPLE_BLOCK);
            for (int i = 0; i < in; i++) {
                const float *row = w + (size_t)i * out;
                for (int b = b0; b < b1; b++) {
                    const float slope = activation_slope(net->activation, x[(size_t)b * in + i]);
                    if (slope == 0.0f) {
                        gx[(size_t)b * in + i] = 0.0f;
                        continue;
                    }
                    const float *gyb = gy + (size_t)b * out;
                    float sum = 0.0f;
#pragma omp simd reduction(+ : sum)
                    for (int o = 0; o < out; o++) sum += row[o] * gyb[o];
                    gx[(size_t)b * in + i] = sum * slope;
                }
            }
        }
    }
}

Adam *adam_create(int num_params, float lr) {
    Adam *opt = xcalloc(1, sizeof *opt);
    opt->lr = lr;
    opt->beta1 = 0.9f;
    opt->beta2 = 0.999f;
    opt->eps = 1e-8f;
    opt->num_params = num_params;
    opt->m = xcalloc((size_t)num_params, sizeof(float));
    opt->v = xcalloc((size_t)num_params, sizeof(float));
    return opt;
}

void adam_free(Adam *opt) {
    if (!opt) return;
    free(opt->m);
    free(opt->v);
    free(opt);
}

void adam_begin_step(Adam *opt) { opt->step++; }

void adam_update(Adam *opt, float *params, const float *grad, int begin, int end) {
    const float b1 = opt->beta1, b2 = opt->beta2;
    const float m_corr = 1.0f / (1.0f - powf(b1, (float)opt->step)); /* bias corrections */
    const float v_corr = 1.0f / (1.0f - powf(b2, (float)opt->step));
    for (int i = begin; i < end; i++) {
        const float g = grad[i];
        opt->m[i] = b1 * opt->m[i] + (1.0f - b1) * g;
        opt->v[i] = b2 * opt->v[i] + (1.0f - b2) * g * g;
        params[i] -= opt->lr * (opt->m[i] * m_corr) / (sqrtf(opt->v[i] * v_corr) + opt->eps);
    }
}

int mlp_write(const Mlp *net, FILE *f) {
    int32_t header[4 + MLP_MAX_LAYERS + 1] = {(int32_t)MLP_MAGIC, MLP_VERSION, (int32_t)net->activation,
                                              net->num_layers};
    for (int l = 0; l <= net->num_layers; l++) header[4 + l] = net->sizes[l];
    size_t header_len = 4 + (size_t)net->num_layers + 1;
    if (fwrite(header, sizeof(int32_t), header_len, f) != header_len) return -1;
    if (fwrite(net->params, sizeof(float), (size_t)net->num_params, f) != (size_t)net->num_params) return -1;
    return 0;
}

Mlp *mlp_read(FILE *f) {
    int32_t header[4];
    if (fread(header, sizeof(int32_t), 4, f) != 4) return NULL;
    if ((uint32_t)header[0] != MLP_MAGIC || header[1] != MLP_VERSION) return NULL;
    int num_layers = header[3];
    if (num_layers < 1 || num_layers > MLP_MAX_LAYERS) return NULL;
    if (header[2] != ACT_RELU && header[2] != ACT_TANH) return NULL;
    int32_t sizes32[MLP_MAX_LAYERS + 1];
    if (fread(sizes32, sizeof(int32_t), (size_t)num_layers + 1, f) != (size_t)num_layers + 1) return NULL;
    int sizes[MLP_MAX_LAYERS + 1];
    for (int l = 0; l <= num_layers; l++) sizes[l] = sizes32[l];
    Mlp *net = mlp_alloc(num_layers, sizes, (Activation)header[2]);
    if (!net) return NULL;
    if (fread(net->params, sizeof(float), (size_t)net->num_params, f) != (size_t)net->num_params) {
        mlp_free(net);
        return NULL;
    }
    return net;
}
