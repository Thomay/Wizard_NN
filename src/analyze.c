/* Per-round records of a trained agent, for the charts of the README
 * (scripts/analyze_model.py). Plays the same duplicate games as bin/evaluate
 * (same seed, same cards, same results) and prints one CSV line per round of
 * the candidate, next to what the opponent did in the same seat with the same
 * cards. It also records the score the bidding network predicted for its bid. */

#include <getopt.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "agents.h"
#include "arena.h"

/* Wraps the neural agent to remember the predicted value of each of its bids. */
typedef struct {
    Agent *inner;
    const Model *model;
    float reward_scale;
    MlpScratch *scratch;
    float x[BID_FEATURES];
    float value[MAX_PLAYERS]; /* predicted round score of the last bid, per seat */
} Probe;

static int probe_trump(Agent *self, const Round *view, Rng *rng) {
    Probe *p = self->data;
    return p->inner->choose_trump(p->inner, view, rng);
}

static int probe_bid(Agent *self, const Round *view, Rng *rng) {
    Probe *p = self->data;
    const int bid = p->inner->bid(p->inner, view, rng);
    encode_bid(view, p->x);
    p->value[view->to_act] = mlp_forward(p->model->bid_net, p->scratch, p->x)[bid] / p->reward_scale;
    return bid;
}

static int probe_play(Agent *self, const Round *view, Rng *rng) {
    Probe *p = self->data;
    return p->inner->play(p->inner, view, rng);
}

static void probe_destroy(Agent *self) {
    Probe *p = self->data;
    agent_free(p->inner);
    mlp_scratch_free(p->scratch);
    free(p);
    free(self);
}

static Agent *probe_create(const Model *model, float reward_scale);

static Agent *probe_clone(const Agent *self) {
    const Probe *p = self->data;
    return probe_create(p->model, p->reward_scale);
}

static Agent *probe_create(const Model *model, float reward_scale) {
    Probe *p = calloc(1, sizeof *p);
    p->inner = neural_agent_create(model, 0.0f, 0.0f);
    p->model = model;
    p->reward_scale = reward_scale;
    p->scratch = mlp_scratch_create(model->bid_net);
    Agent *a = calloc(1, sizeof *a);
    *a = (Agent){.name = "probe", .choose_trump = probe_trump, .bid = probe_bid, .play = probe_play,
                 .clone = probe_clone, .destroy = probe_destroy, .data = p};
    return a;
}

typedef struct {
    int bid, tricks, score;
} RoundResult;

/* Same sequence of rounds as play_game(), keeping each round's result for
 * `seat` and, when it is the probe, its predicted value. */
static void play_recorded(Agent *const *seats, int n, int first_dealer, int seat, Rng *deal_rng, Rng *agent_rng,
                          RoundResult *res, float *value) {
    for (int k = 0; k < rounds_per_game(n); k++) {
        Round r;
        play_round(&r, seats, n, k + 1, (first_dealer + k) % n, deal_rng, agent_rng);
        res[k] = (RoundResult){r.bids[seat], r.tricks_won[seat], round_score(&r, seat)};
        if (value) value[k] = ((Probe *)seats[seat]->data)->value[seat];
    }
}

static void usage(const char *prog) {
    fprintf(stderr,
            "usage: %s --agent MODEL [options] > rounds.csv\n"
            "  --opponent SPEC     agent in the other seats (heuristic)\n"
            "  --players N         table size (4)\n"
            "  --deals N           number of card sequences (2000)\n"
            "  --seed N            seed of the deals (777, as bin/evaluate)\n"
            "  --reward-scale X    reward scale used in training (0.01)\n"
            "  --threads N         OpenMP threads (all cores)\n"
            "Columns: deal, seat, round size, bidding position (0 = first), then bid, tricks,\n"
            "score and predicted score of the candidate, and bid, tricks, score of the\n"
            "opponent in the same seat with the same cards.\n",
            prog);
    exit(EXIT_FAILURE);
}

int main(int argc, char **argv) {
    const char *agent_spec = NULL, *opponent_spec = "heuristic";
    int n = 4, deals = 2000, threads = 0;
    unsigned long long seed = 777;
    float reward_scale = 0.01f;
    static const struct option options[] = {{"agent", required_argument, 0, 'a'},
                                            {"opponent", required_argument, 0, 'o'},
                                            {"players", required_argument, 0, 'p'},
                                            {"deals", required_argument, 0, 'd'},
                                            {"seed", required_argument, 0, 's'},
                                            {"reward-scale", required_argument, 0, 'r'},
                                            {"threads", required_argument, 0, 't'},
                                            {"help", no_argument, 0, 'h'},
                                            {0, 0, 0, 0}};
    int opt;
    while ((opt = getopt_long(argc, argv, "a:o:p:d:s:r:t:h", options, NULL)) != -1) {
        switch (opt) {
        case 'a': agent_spec = optarg; break;
        case 'o': opponent_spec = optarg; break;
        case 'p': n = atoi(optarg); break;
        case 'd': deals = atoi(optarg); break;
        case 's': seed = strtoull(optarg, NULL, 10); break;
        case 'r': reward_scale = strtof(optarg, NULL); break;
        case 't': threads = atoi(optarg); break;
        default: usage(argv[0]);
        }
    }
    if (!agent_spec || optind != argc || n < MIN_PLAYERS || n > MAX_PLAYERS || deals < 1 || reward_scale <= 0)
        usage(argv[0]);
    if (threads > 0) omp_set_num_threads(threads);

    Model *model = model_load(agent_spec), *opponent_model;
    Agent *opponent = agent_from_spec(opponent_spec, n, &opponent_model);
    if (!model || !opponent) return EXIT_FAILURE;
    Agent *probe = probe_create(model, reward_scale);

    const int rounds = rounds_per_game(n);
    /* Results are stored, then printed in order, so the output does not depend on threads. */
    const size_t per_deal = (size_t)n * rounds;
    RoundResult *mine = malloc(deals * per_deal * sizeof *mine);
    RoundResult *theirs = malloc(deals * per_deal * sizeof *theirs);
    float *value = malloc(deals * per_deal * sizeof *value);

#pragma omp parallel
    {
        Agent *cand = agent_clone(probe), *other = agent_clone(opponent);
        Agent *seats[MAX_PLAYERS];
#pragma omp for schedule(dynamic)
        for (int d = 0; d < deals; d++) {
            /* Seeds as in evaluate(): game 0 is the reference, game seat + 1 has the candidate in `seat`. */
            const uint64_t deal_seed = seed_mix(seed, (uint64_t)d);
            Rng deal_rng, agent_rng;
            for (int seat = 0; seat < n; seat++) {
                const size_t at = d * per_deal + (size_t)seat * rounds;
                for (int j = 0; j < n; j++) seats[j] = other;
                rng_seed(&deal_rng, deal_seed);
                rng_seed(&agent_rng, seed_mix(deal_seed, 0));
                play_recorded(seats, n, d % n, seat, &deal_rng, &agent_rng, theirs + at, NULL);

                seats[seat] = cand;
                rng_seed(&deal_rng, deal_seed);
                rng_seed(&agent_rng, seed_mix(deal_seed, (uint64_t)seat + 1));
                play_recorded(seats, n, d % n, seat, &deal_rng, &agent_rng, mine + at, value + at);
            }
        }
        agent_free(cand);
        agent_free(other);
    }

    printf("deal,seat,round,position,bid,tricks,score,predicted,opp_bid,opp_tricks,opp_score\n");
    for (int d = 0; d < deals; d++)
        for (int seat = 0; seat < n; seat++)
            for (int k = 0; k < rounds; k++) {
                const size_t i = d * per_deal + (size_t)seat * rounds + k;
                const int dealer = (d % n + k) % n;
                printf("%d,%d,%d,%d,%d,%d,%d,%.2f,%d,%d,%d\n", d, seat, k + 1, (seat - dealer - 1 + 2 * n) % n,
                       mine[i].bid, mine[i].tricks, mine[i].score, value[i], theirs[i].bid, theirs[i].tricks,
                       theirs[i].score);
            }

    free(mine);
    free(theirs);
    free(value);
    agent_free(probe);
    agent_free(opponent);
    model_free(model);
    model_free(opponent_model);
    return EXIT_SUCCESS;
}
