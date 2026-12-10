#ifndef WIZARD_NN_H
#define WIZARD_NN_H

#include <stdio.h>

#include "rng.h"

/* Multilayer perceptron used as a Q-function: inputs -> hidden layers -> one
 * linear output per action (the expected score of taking that action).
 *  - Hidden layers use ReLU (default) or tanh; the output layer is linear, so
 *    it can predict negative scores and never "dies".
 *  - Weights are He-initialised (zero mean, variance 2 / fan_in for ReLU).
 *  - Weights are stored input-major, W[i * outputs + o], so the forward pass
 *    can skip zero inputs: most of our features are 0/1 and sparse.
 *  - All parameters live in one contiguous array, which keeps optimizer steps
 *    and multi-thread gradient reductions simple loops. */

#define MLP_MAX_LAYERS 6

typedef enum { ACT_RELU = 0, ACT_TANH = 1 } Activation;

typedef struct {
    int num_layers;                /* number of weight layers */
    int sizes[MLP_MAX_LAYERS + 1]; /* sizes[0] = inputs, sizes[num_layers] = outputs */
    Activation activation;         /* of the hidden layers */
    int num_params;
    float *params;
    float *weights[MLP_MAX_LAYERS]; /* views into params */
    float *biases[MLP_MAX_LAYERS];
} Mlp;

/* Scratch memory for one forward/backward pass. Not shareable between threads. */
typedef struct {
    float *act[MLP_MAX_LAYERS + 1];  /* act[0] = input, act[l] = output of layer l */
    float *grad[MLP_MAX_LAYERS + 1]; /* d(loss) / d(pre-activation of layer l) */
} MlpScratch;

typedef struct {
    float lr, beta1, beta2, eps;
    long step;
    int num_params;
    float *m, *v;
} Adam;

/* sizes has num_layers + 1 entries. */
Mlp *mlp_create(int num_layers, const int *sizes, Activation activation, Rng *rng);
Mlp *mlp_clone(const Mlp *net);
void mlp_free(Mlp *net);
static inline int mlp_inputs(const Mlp *net) { return net->sizes[0]; }
static inline int mlp_outputs(const Mlp *net) { return net->sizes[net->num_layers]; }

MlpScratch *mlp_scratch_create(const Mlp *net);
void mlp_scratch_free(MlpScratch *s);

/* Forward pass. Returns the outputs (owned by the scratch, valid until its next use). */
const float *mlp_forward(const Mlp *net, MlpScratch *s, const float *input);

/* After mlp_forward() with the same scratch: adds the gradient of the loss
 * 0.5 * (output[k] - target)^2 with respect to every parameter to `grad`
 * (num_params floats) and returns that loss. Only output k is trained, the
 * others receive no gradient (we only observe the return of the action taken). */
float mlp_backward(const Mlp *net, MlpScratch *s, int k, float target, float *grad);

/* Mini-batch training. The per-sample functions above are the reference;
 * this version computes the same gradient much faster: weights are reused
 * across blocks of samples while they sit in cache, and threads split the
 * rows of each weight matrix, so every gradient entry is written exactly once
 * (no per-thread copies to sum). Results do not depend on the thread count. */
typedef struct {
    int max_batch;
    float *act[MLP_MAX_LAYERS + 1];  /* act[l][b * sizes[l] + i] */
    float *grad[MLP_MAX_LAYERS + 1]; /* same layout, d(loss) / d(pre-activation) */
    float *err;                      /* per sample: (output[action] - target) / count */
    float *sq_err;                   /* per sample: (output[action] - target)^2 */
} MlpBatch;

MlpBatch *mlp_batch_create(const Mlp *net, int max_batch);
void mlp_batch_free(MlpBatch *batch);
/* Where to write the inputs of sample b before calling mlp_batch_gradient(). */
static inline float *mlp_batch_input(MlpBatch *batch, const Mlp *net, int b) {
    return batch->act[0] + (size_t)b * net->sizes[0];
}
/* Writes into `grad` the gradient of the mean over the batch of
 * 0.5 * (output[actions[b]] - targets[b])^2. Must be called by every thread of
 * an OpenMP parallel region (or outside of any parallel region). */
void mlp_batch_gradient(const Mlp *net, MlpBatch *batch, int count, const int *actions, const float *targets,
                        float *grad);

Adam *adam_create(int num_params, float lr);
void adam_free(Adam *opt);
/* An optimizer step is adam_begin_step() followed by adam_update() over all
 * parameters; the update can be split in ranges handled by different threads. */
void adam_begin_step(Adam *opt);
void adam_update(Adam *opt, float *params, const float *grad, int begin, int end);

/* Binary (de)serialisation. Return 0 / a network on success, -1 / NULL on failure. */
int mlp_write(const Mlp *net, FILE *f);
Mlp *mlp_read(FILE *f);

#endif
