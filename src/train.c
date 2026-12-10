/* Self-play training of the neural Wizard agent with Deep Monte Carlo (DMC).
 *
 * No dataset of Wizard games exists, so the agent learns from its own games:
 *   1. Play a batch of rounds in which every seat uses the current networks,
 *      with epsilon-greedy exploration, and log every decision (the view of
 *      the player and the action chosen).
 *   2. When a round ends, each decision of a player gets that player's round
 *      score as target. The bidding and card-play networks learn
 *      Q(view, action) = expected round score by regressing on these
 *      Monte-Carlo returns (mean squared error, Adam).
 *   3. Every --eval-every rounds, the greedy agent is evaluated against the
 *      heuristic agent on fixed deals (duplicate format, see arena.h); a CSV
 *      line is logged and checkpoints are saved.
 * This is the method of DouZero (Zha et al., ICML 2021) for Dou Dizhu, a card
 * game sharing Wizard's difficulties: hidden cards, several players and a
 * reward only at the end of each deal. */

#include <getopt.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "agents.h"
#include "arena.h"
#include "encoding.h"
#include "nn.h"

typedef struct {
    int players;
    long rounds;         /* total self-play rounds */
    int rounds_per_iter; /* rounds played between two learning phases */
    int epochs;          /* passes over each batch of fresh decisions */
    int batch, bid_batch;
    float lr, bid_lr;
    float lr_end;                /* learning rates decay linearly to lr_end x their initial value */
    float epsilon, bid_epsilon;  /* exploration rates */
    float epsilon_end;           /* exploration decays linearly to epsilon_end x its initial value */
    float reward_scale;          /* targets are round scores x reward_scale */
    float weight_avg;            /* decay of the moving average of the weights, 0 = off */
    int play_layers, play_hidden[MLP_MAX_LAYERS];
    int bid_layers, bid_hidden[MLP_MAX_LAYERS];
    Activation activation;
    long eval_every, snapshot_every;
    int eval_deals;
    uint64_t eval_seed, seed;
    int threads;
    const char *out, *init;
} Config;

static void usage(const char *prog) {
    fprintf(stderr,
            "usage: %s [options]   (defaults: the recipe chosen in experiments/README.md)\n"
            "  --out PREFIX         output prefix: PREFIX.bin, PREFIX_best.bin, PREFIX.csv (models/agent)\n"
            "  --rounds N           self-play rounds (10000000)\n"
            "  --players N          table size, 3 to 6 (4)\n"
            "  --play-hidden LIST   hidden layer sizes of the card-play network (256,256,256)\n"
            "  --bid-hidden LIST    hidden layer sizes of the bidding network (128,128)\n"
            "  --activation NAME    relu or tanh (relu)\n"
            "  --lr X               Adam learning rate of the card-play network (3e-4)\n"
            "  --bid-lr X           Adam learning rate of the bidding network (3e-4)\n"
            "  --lr-end X           final learning rate, as a fraction of the initial one (0.1)\n"
            "  --batch N            card-play minibatch size (256)\n"
            "  --bid-batch N        bidding minibatch size (64)\n"
            "  --rounds-per-iter N  rounds played before each learning phase (256)\n"
            "  --epochs N           passes over each batch of new decisions (1)\n"
            "  --epsilon X          card-play exploration rate (0.1)\n"
            "  --bid-epsilon X      bidding exploration rate (0.1)\n"
            "  --epsilon-end X      final exploration, as a fraction of the initial one (1)\n"
            "  --reward-scale X     scale applied to round scores (0.01)\n"
            "  --weight-avg X       evaluate and save an exponential moving average of the\n"
            "                       weights with this decay per step, e.g. 0.9999 (0 = off)\n"
            "  --eval-every N       rounds between evaluations (500000)\n"
            "  --eval-deals N       deals per evaluation (250, i.e. 1250 games with 4 players)\n"
            "  --snapshot-every N   also keep a copy PREFIX_<rounds>.bin every N rounds (off)\n"
            "  --seed N             random seed (1)\n"
            "  --threads N          OpenMP threads (all cores)\n"
            "  --init FILE          start from an existing model (its network shapes replace\n"
            "                       --play-hidden/--bid-hidden/--activation; optimizer and schedules restart)\n",
            prog);
    exit(EXIT_FAILURE);
}

static int parse_layers(const char *text, int *sizes) {
    int count = 0;
    const char *p = text;
    while (*p) {
        char *end;
        long v = strtol(p, &end, 10);
        if (end == p || v <= 0 || count == MLP_MAX_LAYERS - 1) return -1;
        sizes[count++] = (int)v;
        p = *end == ',' ? end + 1 : end;
        if (*end && *end != ',') return -1;
    }
    return count;
}

static void parse_args(int argc, char **argv, Config *c) {
    *c = (Config){.players = 4,
                  .rounds = 10000000,
                  .rounds_per_iter = 256,
                  .epochs = 1,
                  .batch = 256,
                  .bid_batch = 64,
                  .lr = 3e-4f,
                  .bid_lr = 3e-4f,
                  .lr_end = 0.1f,
                  .epsilon = 0.1f,
                  .bid_epsilon = 0.1f,
                  .epsilon_end = 1.0f,
                  .reward_scale = 0.01f,
                  .weight_avg = 0.0f,
                  .play_layers = 3,
                  .play_hidden = {256, 256, 256},
                  .bid_layers = 2,
                  .bid_hidden = {128, 128},
                  .activation = ACT_RELU,
                  .eval_every = 500000,
                  .snapshot_every = 0,
                  .eval_deals = 250,
                  .eval_seed = 20241210,
                  .seed = 1,
                  .threads = 0,
                  .out = "models/agent",
                  .init = NULL};
    enum { O_OUT = 1000, O_ROUNDS, O_PLAYERS, O_PLAY_HIDDEN, O_BID_HIDDEN, O_ACT, O_LR, O_BID_LR, O_LR_END,
           O_BATCH, O_BID_BATCH, O_RPI, O_EPOCHS, O_EPS, O_BID_EPS, O_EPS_END, O_SCALE, O_EVAL_EVERY,
           O_EVAL_DEALS, O_SNAPSHOT, O_SEED, O_THREADS, O_INIT, O_AVG };
    static const struct option options[] = {
        {"out", required_argument, 0, O_OUT},           {"rounds", required_argument, 0, O_ROUNDS},
        {"players", required_argument, 0, O_PLAYERS},   {"play-hidden", required_argument, 0, O_PLAY_HIDDEN},
        {"bid-hidden", required_argument, 0, O_BID_HIDDEN}, {"activation", required_argument, 0, O_ACT},
        {"lr", required_argument, 0, O_LR},             {"bid-lr", required_argument, 0, O_BID_LR},
        {"lr-end", required_argument, 0, O_LR_END},     {"batch", required_argument, 0, O_BATCH},
        {"bid-batch", required_argument, 0, O_BID_BATCH}, {"rounds-per-iter", required_argument, 0, O_RPI},
        {"epochs", required_argument, 0, O_EPOCHS},     {"epsilon", required_argument, 0, O_EPS},
        {"bid-epsilon", required_argument, 0, O_BID_EPS}, {"epsilon-end", required_argument, 0, O_EPS_END},
        {"reward-scale", required_argument, 0, O_SCALE}, {"eval-every", required_argument, 0, O_EVAL_EVERY},
        {"eval-deals", required_argument, 0, O_EVAL_DEALS}, {"snapshot-every", required_argument, 0, O_SNAPSHOT},
        {"seed", required_argument, 0, O_SEED},
        {"threads", required_argument, 0, O_THREADS},   {"init", required_argument, 0, O_INIT},
        {"weight-avg", required_argument, 0, O_AVG},
        {"help", no_argument, 0, 'h'},                  {0, 0, 0, 0}};
    int opt;
    while ((opt = getopt_long(argc, argv, "h", options, NULL)) != -1) {
        switch (opt) {
        case O_OUT: c->out = optarg; break;
        case O_ROUNDS: c->rounds = atol(optarg); break;
        case O_PLAYERS: c->players = atoi(optarg); break;
        case O_PLAY_HIDDEN:
            if ((c->play_layers = parse_layers(optarg, c->play_hidden)) < 0) usage(argv[0]);
            break;
        case O_BID_HIDDEN:
            if ((c->bid_layers = parse_layers(optarg, c->bid_hidden)) < 0) usage(argv[0]);
            break;
        case O_ACT:
            if (strcmp(optarg, "relu") == 0) c->activation = ACT_RELU;
            else if (strcmp(optarg, "tanh") == 0) c->activation = ACT_TANH;
            else usage(argv[0]);
            break;
        case O_LR: c->lr = strtof(optarg, NULL); break;
        case O_BID_LR: c->bid_lr = strtof(optarg, NULL); break;
        case O_LR_END: c->lr_end = strtof(optarg, NULL); break;
        case O_BATCH: c->batch = atoi(optarg); break;
        case O_BID_BATCH: c->bid_batch = atoi(optarg); break;
        case O_RPI: c->rounds_per_iter = atoi(optarg); break;
        case O_EPOCHS: c->epochs = atoi(optarg); break;
        case O_EPS: c->epsilon = strtof(optarg, NULL); break;
        case O_BID_EPS: c->bid_epsilon = strtof(optarg, NULL); break;
        case O_EPS_END: c->epsilon_end = strtof(optarg, NULL); break;
        case O_SCALE: c->reward_scale = strtof(optarg, NULL); break;
        case O_EVAL_EVERY: c->eval_every = atol(optarg); break;
        case O_EVAL_DEALS: c->eval_deals = atoi(optarg); break;
        case O_SNAPSHOT: c->snapshot_every = atol(optarg); break;
        case O_SEED: c->seed = strtoull(optarg, NULL, 10); break;
        case O_THREADS: c->threads = atoi(optarg); break;
        case O_INIT: c->init = optarg; break;
        case O_AVG: c->weight_avg = strtof(optarg, NULL); break;
        default: usage(argv[0]);
        }
    }
    if (optind != argc || c->players < MIN_PLAYERS || c->players > MAX_PLAYERS || c->rounds <= 0 ||
        c->rounds_per_iter <= 0 || c->epochs <= 0 || c->batch <= 0 || c->bid_batch <= 0 ||
        c->eval_every <= 0 || c->eval_deals <= 0)
        usage(argv[0]);
}

/* Hidden layer sizes of a network, as "256x256". */
static void format_hidden(char *buf, size_t size, const Mlp *net) {
    int len = 0;
    buf[0] = '\0';
    for (int l = 1; l < net->num_layers && len < (int)size; l++)
        len += snprintf(buf + len, size - (size_t)len, l > 1 ? "x%d" : "%d", net->sizes[l]);
}

/* ------------------------------------------------------------------------ */
/* Learner: one Adam step per minibatch of logged decisions                 */
/* ------------------------------------------------------------------------ */

typedef void (*EncodeFn)(const Round *view, float *x);

static void encode_bid_view(const Round *view, float *x) { encode_bid(view, x); }

static void encode_play_view(const Round *view, float *x) {
    SuitMap map;
    play_suit_map(view, &map);
    encode_play(view, &map, x);
}

typedef struct {
    Mlp *net;
    Adam *opt;
    MlpBatch *batch;
    float *grad;
    int *actions;
    float *targets;
    EncodeFn encode;
    Mlp *avg;        /* exponential moving average of net's weights, or NULL */
    float avg_decay;
} Learner;

static void learner_init(Learner *l, Mlp *net, float lr, int max_batch, EncodeFn encode, Mlp *avg,
                         float avg_decay) {
    l->net = net;
    l->avg = avg;
    l->avg_decay = avg_decay;
    l->opt = adam_create(net->num_params, lr);
    l->batch = mlp_batch_create(net, max_batch);
    l->grad = malloc(sizeof(float) * (size_t)net->num_params);
    l->actions = malloc(sizeof(int) * (size_t)max_batch);
    l->targets = malloc(sizeof(float) * (size_t)max_batch);
    l->encode = encode;
}

static void learner_free(Learner *l) {
    adam_free(l->opt);
    mlp_batch_free(l->batch);
    free(l->grad);
    free(l->actions);
    free(l->targets);
}

/* One Adam step on the decisions dec[idx[0..count-1]]; returns the summed loss. */
static double learner_step(Learner *l, const Decision *dec, const float *targets, const int *idx, int count) {
    Mlp *net = l->net;
    const int num_params = net->num_params, chunks = 64;
    adam_begin_step(l->opt);
    /* Moving-average decay, ramped up over the first steps so the average forgets the random start. */
    const float decay = fminf(l->avg_decay, (1.0f + (float)l->opt->step) / (10.0f + (float)l->opt->step));
#pragma omp parallel
    {
#pragma omp for schedule(static)
        for (int i = 0; i < count; i++) {
            const Decision *d = &dec[idx[i]];
            l->encode(&d->view, mlp_batch_input(l->batch, net, i));
            l->actions[i] = d->action;
            l->targets[i] = targets[idx[i]];
        }
        mlp_batch_gradient(net, l->batch, count, l->actions, l->targets, l->grad);
#pragma omp for schedule(static)
        for (int c = 0; c < chunks; c++) {
            const int begin = (int)((long)num_params * c / chunks);
            const int end = (int)((long)num_params * (c + 1) / chunks);
            adam_update(l->opt, net->params, l->grad, begin, end);
            if (!l->avg) continue;
            float *avg = l->avg->params;
            for (int j = begin; j < end; j++) avg[j] += (1.0f - decay) * (net->params[j] - avg[j]);
        }
    }
    double loss = 0.0;
    for (int i = 0; i < count; i++) loss += 0.5 * l->batch->sq_err[i];
    return loss;
}

static void shuffle(int *a, int n, Rng *rng) {
    for (int i = n - 1; i > 0; i--) {
        int j = rng_int(rng, i + 1);
        int tmp = a[i];
        a[i] = a[j];
        a[j] = tmp;
    }
}

/* One pass over the decisions in random order; returns the mean loss. */
static double learner_epoch(Learner *l, const Decision *dec, const float *targets, int *idx, int count,
                            int batch, Rng *rng) {
    if (count == 0) return 0.0;
    shuffle(idx, count, rng);
    double loss = 0.0;
    for (int start = 0; start < count; start += batch) {
        int size = count - start < batch ? count - start : batch;
        loss += learner_step(l, dec, targets, idx + start, size);
    }
    return loss / count;
}

/* ------------------------------------------------------------------------ */

int main(int argc, char **argv) {
    Config cfg;
    parse_args(argc, argv, &cfg);
    if (cfg.threads > 0) omp_set_num_threads(cfg.threads);
    const int n = cfg.players, max_size = rounds_per_game(n), threads = omp_get_max_threads();

    Rng rng;
    rng_seed(&rng, cfg.seed);
    Model *model;
    if (cfg.init) {
        if (!(model = model_load(cfg.init))) return EXIT_FAILURE;
        model->num_players = n;
    } else {
        model = model_create(n, cfg.bid_layers, cfg.bid_hidden, cfg.play_layers, cfg.play_hidden,
                             cfg.activation, &rng);
        if (!model) {
            fprintf(stderr, "invalid network shape\n");
            return EXIT_FAILURE;
        }
    }

    char play_shape[128], bid_shape[128], path[4096];
    format_hidden(play_shape, sizeof play_shape, model->play_net);
    format_hidden(bid_shape, sizeof bid_shape, model->bid_net);
    char config_line[1024];
    snprintf(config_line, sizeof config_line,
             "players=%d rounds=%ld play_hidden=%s bid_hidden=%s activation=%s lr=%g bid_lr=%g lr_end=%g "
             "batch=%d bid_batch=%d rounds_per_iter=%d epochs=%d epsilon=%g bid_epsilon=%g epsilon_end=%g "
             "reward_scale=%g weight_avg=%g seed=%llu init=%s threads=%d",
             n, cfg.rounds, play_shape, bid_shape, model->play_net->activation == ACT_RELU ? "relu" : "tanh",
             cfg.lr, cfg.bid_lr, cfg.lr_end, cfg.batch, cfg.bid_batch, cfg.rounds_per_iter, cfg.epochs, cfg.epsilon,
             cfg.bid_epsilon, cfg.epsilon_end, cfg.reward_scale, cfg.weight_avg, (unsigned long long)cfg.seed,
             cfg.init ? cfg.init : "none", threads);
    printf("%s\n", config_line);
    printf("card-play network: %d parameters, bidding network: %d parameters\n", model->play_net->num_params,
           model->bid_net->num_params);

    snprintf(path, sizeof path, "%s.csv", cfg.out);
    FILE *csv = fopen(path, "w");
    if (!csv) {
        perror(path);
        return EXIT_FAILURE;
    }
    fprintf(csv, "# %s\n", config_line);
    fprintf(csv, "rounds,seconds,bid_loss,play_loss,train_exact,score,score_se,opponents,margin,margin_se,"
                 "dup,dup_se,win,win_se,bid_exact\n");
    fflush(csv);

    Learner bid_learner, play_learner;
    /* With --weight-avg, the networks act and learn as usual, but what is evaluated and saved is
     * a moving average of their weights, which smooths out the noise of the last updates. */
    Model *avg = NULL;
    if (cfg.weight_avg > 0.0f) {
        avg = calloc(1, sizeof *avg);
        avg->num_players = n;
        avg->bid_net = mlp_clone(model->bid_net);
        avg->play_net = mlp_clone(model->play_net);
    }
    const Model *published = avg ? avg : model;
    learner_init(&bid_learner, model->bid_net, cfg.bid_lr, cfg.bid_batch, encode_bid_view,
                 avg ? avg->bid_net : NULL, cfg.weight_avg);
    learner_init(&play_learner, model->play_net, cfg.lr, cfg.batch, encode_play_view,
                 avg ? avg->play_net : NULL, cfg.weight_avg);

    /* Buffers for the decisions of one batch of rounds. Round j writes its
     * decisions from offset j * (max decisions per round). */
    const int R = cfg.rounds_per_iter, max_bids = n, max_plays = n * max_size;
    Decision *bids = malloc(sizeof(Decision) * (size_t)R * max_bids);
    Decision *plays = malloc(sizeof(Decision) * (size_t)R * max_plays);
    float *bid_targets = malloc(sizeof(float) * (size_t)R * max_bids);
    float *play_targets = malloc(sizeof(float) * (size_t)R * max_plays);
    int *bid_idx = malloc(sizeof(int) * (size_t)R * max_bids);
    int *play_idx = malloc(sizeof(int) * (size_t)R * max_plays);
    int *size = malloc(sizeof(int) * R), *dealer = malloc(sizeof(int) * R);
    int *num_bids = malloc(sizeof(int) * R), *num_plays = malloc(sizeof(int) * R);
    if (!bids || !plays || !bid_targets || !play_targets || !bid_idx || !play_idx || !size || !dealer ||
        !num_bids || !num_plays) {
        fprintf(stderr, "out of memory\n");
        return EXIT_FAILURE;
    }

    Agent **actors = malloc(sizeof(Agent *) * (size_t)threads);
    for (int t = 0; t < threads; t++) actors[t] = neural_agent_create(model, cfg.bid_epsilon, cfg.epsilon);
    Agent *greedy = neural_agent_create(published, 0.0f, 0.0f);
    Agent *reference = heuristic_agent_create();

    const double start = omp_get_wtime();
    double time_play = 0.0, time_learn = 0.0, time_eval = 0.0, tick;
    double best_dup = -INFINITY, bid_loss = 0.0, play_loss = 0.0;
    long exact = 0, player_rounds = 0, done = 0, next_eval = 0, next_snapshot = cfg.snapshot_every;
    int loss_batches = 0;

    for (;;) {
        if (done >= next_eval || done >= cfg.rounds) {
            /* Evaluate the greedy agent, log and checkpoint. */
            tick = omp_get_wtime();
            EvalStats ev = evaluate(greedy, reference, n, cfg.eval_deals, cfg.eval_seed);
            time_eval += omp_get_wtime() - tick;
            const double elapsed = omp_get_wtime() - start;
            const double train_exact = player_rounds ? (double)exact / player_rounds : 0.0;
            if (loss_batches) {
                bid_loss /= loss_batches;
                play_loss /= loss_batches;
            }
            fprintf(csv, "%ld,%.1f,%.5f,%.5f,%.4f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.4f,%.4f,%.4f\n", done,
                    elapsed, bid_loss, play_loss, train_exact, ev.score, ev.score_se, ev.opponents, ev.margin,
                    ev.margin_se, ev.dup, ev.dup_se, ev.win, ev.win_se, ev.bid_exact);
            fflush(csv);
            printf("%9ld rounds %7.0fs | loss bid %.4f play %.4f | vs heuristic: score %6.1f, margin %+6.1f, "
                   "duplicate %+6.1f +/- %.1f, win %4.1f%%, exact bids %4.1f%%\n",
                   done, elapsed, bid_loss, play_loss, ev.score, ev.margin, ev.dup, 1.96 * ev.dup_se,
                   100 * ev.win, 100 * ev.bid_exact);
            fflush(stdout);
            snprintf(path, sizeof path, "%s.bin", cfg.out);
            if (model_save(published, path) != 0) fprintf(stderr, "cannot save %s\n", path);
            if (cfg.snapshot_every > 0 && done >= next_snapshot) {
                snprintf(path, sizeof path, "%s_%ld.bin", cfg.out, done);
                if (model_save(published, path) != 0) fprintf(stderr, "cannot save %s\n", path);
                next_snapshot += cfg.snapshot_every;
            }
            if (ev.dup > best_dup) {
                best_dup = ev.dup;
                snprintf(path, sizeof path, "%s_best.bin", cfg.out);
                if (model_save(published, path) != 0) fprintf(stderr, "cannot save %s\n", path);
            }
            bid_loss = play_loss = 0.0;
            loss_batches = 0;
            exact = player_rounds = 0;
            next_eval += cfg.eval_every;
            if (done >= cfg.rounds) break;
        }

        /* Linear schedules for the learning rates and the exploration. */
        const float progress = (float)done / (float)cfg.rounds;
        bid_learner.opt->lr = cfg.bid_lr * (1.0f - progress * (1.0f - cfg.lr_end));
        play_learner.opt->lr = cfg.lr * (1.0f - progress * (1.0f - cfg.lr_end));
        const float explore = 1.0f - progress * (1.0f - cfg.epsilon_end);
        for (int t = 0; t < threads; t++)
            neural_agent_set_epsilon(actors[t], cfg.bid_epsilon * explore, cfg.epsilon * explore);

        /* 1. Self-play. Each round has its own seed, so results do not depend on the thread count. */
        const int batch_rounds = (int)(cfg.rounds - done < R ? cfg.rounds - done : R);
        for (int j = 0; j < batch_rounds; j++) {
            size[j] = 1 + rng_int(&rng, max_size); /* every round size is equally frequent in a game */
            dealer[j] = rng_int(&rng, n);
        }
        long batch_exact = 0;
        tick = omp_get_wtime();
#pragma omp parallel reduction(+ : batch_exact)
        {
            Agent *actor = actors[omp_get_thread_num()];
            Agent *seats[MAX_PLAYERS];
            for (int p = 0; p < n; p++) seats[p] = actor;
#pragma omp for schedule(dynamic)
            for (int j = 0; j < batch_rounds; j++) {
                DecisionLog log = {.bids = bids + (size_t)j * max_bids,
                                   .max_bids = max_bids,
                                   .plays = plays + (size_t)j * max_plays,
                                   .max_plays = max_plays};
                neural_agent_set_log(actor, &log);
                const uint64_t round_seed = seed_mix(cfg.seed, (uint64_t)(done + j));
                Rng deal_rng, agent_rng;
                rng_seed(&deal_rng, round_seed);
                rng_seed(&agent_rng, seed_mix(round_seed, 1));
                Round r;
                play_round(&r, seats, n, size[j], dealer[j], &deal_rng, &agent_rng);
                neural_agent_set_log(actor, NULL);

                /* 2. Monte-Carlo targets: the final round score of the deciding player. */
                for (int i = 0; i < log.num_bids; i++)
                    bid_targets[(size_t)j * max_bids + i] =
                        cfg.reward_scale * round_score(&r, log.bids[i].view.to_act);
                for (int i = 0; i < log.num_plays; i++)
                    play_targets[(size_t)j * max_plays + i] =
                        cfg.reward_scale * round_score(&r, log.plays[i].view.to_act);
                num_bids[j] = log.num_bids;
                num_plays[j] = log.num_plays;
                for (int p = 0; p < n; p++) batch_exact += r.bids[p] == r.tricks_won[p];
            }
        }
        exact += batch_exact;
        player_rounds += (long)batch_rounds * n;
        time_play += omp_get_wtime() - tick;

        /* 3. Learning on the fresh decisions. */
        tick = omp_get_wtime();
        int bid_count = 0, play_count = 0;
        for (int j = 0; j < batch_rounds; j++) {
            for (int i = 0; i < num_bids[j]; i++) bid_idx[bid_count++] = j * max_bids + i;
            for (int i = 0; i < num_plays[j]; i++) play_idx[play_count++] = j * max_plays + i;
        }
        for (int e = 0; e < cfg.epochs; e++) {
            bid_loss += learner_epoch(&bid_learner, bids, bid_targets, bid_idx, bid_count, cfg.bid_batch, &rng);
            play_loss += learner_epoch(&play_learner, plays, play_targets, play_idx, play_count, cfg.batch, &rng);
            loss_batches++;
        }
        time_learn += omp_get_wtime() - tick;
        done += batch_rounds;
    }

    printf("done in %.0f s (self-play %.0f s, learning %.0f s, evaluation %.0f s); "
           "best duplicate gain vs heuristic during training: %+.1f\n",
           omp_get_wtime() - start, time_play, time_learn, time_eval, best_dup);
    fclose(csv);
    for (int t = 0; t < threads; t++) agent_free(actors[t]);
    free(actors);
    agent_free(greedy);
    agent_free(reference);
    learner_free(&bid_learner);
    learner_free(&play_learner);
    model_free(model);
    model_free(avg);
    free(bids);
    free(plays);
    free(bid_targets);
    free(play_targets);
    free(bid_idx);
    free(play_idx);
    free(size);
    free(dealer);
    free(num_bids);
    free(num_plays);
    return EXIT_SUCCESS;
}
