/* Tests of the neural network: gradients against finite differences,
 * serialisation, and the ability to fit a simple function with Adam. */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <omp.h>

#include "nn.h"

static int checks = 0, failures = 0;
#define CHECK(cond)                                                                    \
    do {                                                                               \
        checks++;                                                                      \
        if (!(cond)) {                                                                 \
            failures++;                                                                \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                              \
    } while (0)

static double loss_at(const Mlp *net, MlpScratch *s, const float *x, int k, float target) {
    const float *y = mlp_forward(net, s, x);
    return 0.5 * ((double)y[k] - target) * ((double)y[k] - target);
}

/* Compares the analytic gradient with central finite differences on every parameter. */
static void gradient_check(Activation act) {
    Rng rng;
    rng_seed(&rng, 1 + (uint64_t)act);
    const int sizes[] = {7, 6, 5, 3};
    Mlp *net = mlp_create(3, sizes, act, &rng);
    for (int i = 0; i < net->num_params; i++) net->params[i] += 0.1f * (float)rng_normal(&rng); /* non-zero biases */
    MlpScratch *s = mlp_scratch_create(net);
    float x[7];
    for (int i = 0; i < 7; i++) x[i] = i == 2 ? 0.0f : (float)rng_normal(&rng); /* include a zero input */
    float *grad = calloc((size_t)net->num_params, sizeof(float));
    const int k = 1;
    const float target = 0.7f;
    mlp_forward(net, s, x);
    mlp_backward(net, s, k, target, grad);

    double worst = 0.0;
    const float h = 1e-2f;
    for (int i = 0; i < net->num_params; i++) {
        const float saved = net->params[i];
        net->params[i] = saved + h;
        double up = loss_at(net, s, x, k, target);
        net->params[i] = saved - h;
        double down = loss_at(net, s, x, k, target);
        net->params[i] = saved;
        double numeric = (up - down) / (2.0 * h);
        double err = fabs(numeric - grad[i]) / fmax(1e-2, fabs(numeric) + fabs(grad[i]));
        if (err > worst) worst = err;
    }
    printf("  gradient check (%s): worst relative error %.2e\n", act == ACT_RELU ? "relu" : "tanh", worst);
    CHECK(worst < 2e-2);
    free(grad);
    mlp_scratch_free(s);
    mlp_free(net);
}

/* The batched gradient must equal the mean of the per-sample gradients, with any thread count. */
static void test_batch_gradient(Activation act) {
    Rng rng;
    rng_seed(&rng, 21 + (uint64_t)act);
    const int sizes[] = {30, 24, 16, 9};
    enum { COUNT = 37 }; /* not a multiple of the block sizes */
    Mlp *net = mlp_create(3, sizes, act, &rng);
    for (int i = 0; i < net->num_params; i++) net->params[i] += 0.1f * (float)rng_normal(&rng);
    MlpScratch *s = mlp_scratch_create(net);
    MlpBatch *bt = mlp_batch_create(net, COUNT);
    float *ref = calloc((size_t)net->num_params, sizeof(float));
    float *serial = calloc((size_t)net->num_params, sizeof(float));
    float *parallel = calloc((size_t)net->num_params, sizeof(float));
    int actions[COUNT];
    float targets[COUNT], inputs[COUNT][30];
    for (int b = 0; b < COUNT; b++) {
        for (int i = 0; i < 30; i++) inputs[b][i] = rng_uniform(&rng) < 0.6 ? 0.0f : (float)rng_normal(&rng);
        actions[b] = rng_int(&rng, 9);
        targets[b] = (float)rng_normal(&rng);
        mlp_forward(net, s, inputs[b]);
        mlp_backward(net, s, actions[b], targets[b], ref);
        memcpy(mlp_batch_input(bt, net, b), inputs[b], sizeof inputs[b]);
    }
    for (int i = 0; i < net->num_params; i++) ref[i] /= COUNT;
    mlp_batch_gradient(net, bt, COUNT, actions, targets, serial);
#pragma omp parallel num_threads(5)
    mlp_batch_gradient(net, bt, COUNT, actions, targets, parallel);
    double worst = 0.0;
    for (int i = 0; i < net->num_params; i++) {
        double scale = fmax(1e-3, fabs(ref[i]));
        worst = fmax(worst, fabs(serial[i] - ref[i]) / scale);
        worst = fmax(worst, fabs(parallel[i] - ref[i]) / scale);
    }
    printf("  batched vs per-sample gradient (%s): worst relative difference %.2e\n",
           act == ACT_RELU ? "relu" : "tanh", worst);
    CHECK(worst < 1e-4);
    CHECK(memcmp(serial, parallel, sizeof(float) * (size_t)net->num_params) == 0); /* thread-count independent */
    free(ref);
    free(serial);
    free(parallel);
    mlp_batch_free(bt);
    mlp_scratch_free(s);
    mlp_free(net);
}

static void test_save_load(void) {
    Rng rng;
    rng_seed(&rng, 3);
    const int sizes[] = {10, 8, 4};
    Mlp *net = mlp_create(2, sizes, ACT_TANH, &rng);
    FILE *f = tmpfile();
    CHECK(f && mlp_write(net, f) == 0);
    rewind(f);
    Mlp *copy = mlp_read(f);
    fclose(f);
    CHECK(copy && copy->num_layers == 2 && copy->activation == ACT_TANH && copy->num_params == net->num_params);
    if (copy) CHECK(memcmp(copy->params, net->params, sizeof(float) * (size_t)net->num_params) == 0);
    mlp_free(copy);
    mlp_free(net);
}

/* Regression of a smooth function, one output trained at a time as in Q-learning. */
static void test_learning(void) {
    Rng rng;
    rng_seed(&rng, 9);
    const int sizes[] = {4, 32, 32, 2};
    Mlp *net = mlp_create(3, sizes, ACT_RELU, &rng);
    MlpScratch *s = mlp_scratch_create(net);
    Adam *opt = adam_create(net->num_params, 3e-3f);
    float *grad = malloc(sizeof(float) * (size_t)net->num_params);
    double first = 0.0, last = 0.0;
    const int steps = 3000, batch = 32;
    for (int step = 0; step < steps; step++) {
        memset(grad, 0, sizeof(float) * (size_t)net->num_params);
        double loss = 0.0;
        for (int b = 0; b < batch; b++) {
            float x[4];
            for (int i = 0; i < 4; i++) x[i] = (float)(2.0 * rng_uniform(&rng) - 1.0);
            int k = rng_int(&rng, 2);
            float target = k == 0 ? sinf(2.0f * x[0]) * x[1] : x[2] * x[2] - fabsf(x[3]);
            mlp_forward(net, s, x);
            loss += mlp_backward(net, s, k, target, grad);
        }
        for (int i = 0; i < net->num_params; i++) grad[i] /= batch;
        adam_begin_step(opt);
        adam_update(opt, net->params, grad, 0, net->num_params);
        if (step < 100) first += loss / batch / 100;
        if (step >= steps - 100) last += loss / batch / 100;
    }
    printf("  regression with Adam: loss %.4f -> %.4f\n", first, last);
    CHECK(last < first / 10);
    free(grad);
    adam_free(opt);
    mlp_scratch_free(s);
    mlp_free(net);
}

int main(void) {
    gradient_check(ACT_RELU);
    gradient_check(ACT_TANH);
    test_batch_gradient(ACT_RELU);
    test_batch_gradient(ACT_TANH);
    test_save_load();
    test_learning();
    printf("test_nn: %d checks, %d failures\n", checks, failures);
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
