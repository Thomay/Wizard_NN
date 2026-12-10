#include "agents.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

Agent *agent_clone(const Agent *agent) { return agent->clone(agent); }

void agent_free(Agent *agent) {
    if (agent) agent->destroy(agent);
}

/* ------------------------------------------------------------------------ */
/* Agents without scratch memory: random and heuristic                      */
/* ------------------------------------------------------------------------ */

static Agent *plain_clone(const Agent *self) {
    Agent *copy = malloc(sizeof *copy);
    *copy = *self;
    return copy;
}

static void plain_destroy(Agent *self) { free(self); }

int choose_trump_by_strength(const Round *view) {
    const CardSet hand = view->hands[view->to_act];
    int best = 0, best_score = -1;
    for (int s = 0; s < NUM_SUITS; s++) {
        int score = 0; /* the number of cards dominates, ranks break ties */
        for (CardSet it = hand & suit_cards(s); it; it &= it - 1) score += NUM_RANKS + card_rank(set_lowest(it));
        if (score > best_score) {
            best = s;
            best_score = score;
        }
    }
    return best;
}

static int random_choose_trump(Agent *self, const Round *view, Rng *rng) {
    (void)self;
    (void)view;
    return rng_int(rng, NUM_SUITS);
}

static int random_bid(Agent *self, const Round *view, Rng *rng) {
    (void)self;
    return rng_int(rng, view->round_size + 1);
}

static int random_play(Agent *self, const Round *view, Rng *rng) {
    (void)self;
    return rng_bit(rng, round_legal_cards(view));
}

Agent *random_agent_create(void) {
    Agent *a = calloc(1, sizeof *a);
    a->name = "random";
    a->choose_trump = random_choose_trump;
    a->bid = random_bid;
    a->play = random_play;
    a->clone = plain_clone;
    a->destroy = plain_destroy;
    return a;
}

/* Card order used by the heuristic: Jester < plain cards < trumps < Wizard. */
static int card_power(int card, int trump) {
    if (is_jester(card)) return 0;
    if (is_wizard(card)) return 2 * NUM_RANKS + 1;
    return card_rank(card) + (card_suit(card) == trump ? NUM_RANKS : 0);
}

static int strongest(CardSet set, int trump) {
    int best = set_lowest(set);
    for (CardSet it = set & (set - 1); it; it &= it - 1)
        if (card_power(set_lowest(it), trump) > card_power(best, trump)) best = set_lowest(it);
    return best;
}

static int weakest(CardSet set, int trump) {
    int best = set_lowest(set);
    for (CardSet it = set & (set - 1); it; it &= it - 1)
        if (card_power(set_lowest(it), trump) < card_power(best, trump)) best = set_lowest(it);
    return best;
}

/* Rough chance that a card takes a trick, used to bid. */
static double trick_chance(int card, int trump, int round_size, int num_players) {
    if (is_wizard(card)) return 1.0;
    if (is_jester(card)) return 0.0;
    const int rank = card_rank(card);
    if (card_suit(card) == trump) return rank >= 11 ? 0.9 : rank >= 8 ? 0.65 : rank >= 5 ? 0.4 : 0.25;
    double chance;
    if (trump == NO_SUIT)
        chance = rank == 13 ? 0.85 : rank == 12 ? 0.55 : rank == 11 ? 0.3 : rank == 10 ? 0.1 : 0.0;
    else
        chance = rank == 13 ? 0.7 : rank == 12 ? 0.4 : rank == 11 ? 0.15 : 0.0;
    /* The more cards are dealt, the more trumps and Wizards can beat a high plain card. */
    const double dealt = (double)(round_size * num_players) / DECK_SIZE;
    return chance * (1.0 - 0.5 * dealt);
}

static int heuristic_choose_trump(Agent *self, const Round *view, Rng *rng) {
    (void)self;
    (void)rng;
    return choose_trump_by_strength(view);
}

static int heuristic_bid(Agent *self, const Round *view, Rng *rng) {
    (void)self;
    (void)rng;
    double expected = 0.0;
    for (CardSet it = view->hands[view->to_act]; it; it &= it - 1)
        expected += trick_chance(set_lowest(it), view->trump, view->round_size, view->num_players);
    int bid = (int)floor(expected + 0.5);
    return bid > view->round_size ? view->round_size : bid;
}

static int heuristic_play(Agent *self, const Round *view, Rng *rng) {
    (void)self;
    (void)rng;
    const int me = view->to_act, trump = view->trump;
    const CardSet legal = round_legal_cards(view), unseen = round_unseen_cards(view);
    CardSet wins = 0, sure = 0;
    for (CardSet it = legal; it; it &= it - 1) {
        int card = set_lowest(it);
        if (round_card_wins_now(view, card)) wins |= card_bit(card);
        if (round_card_sure_win(view, card, unseen)) sure |= card_bit(card);
    }
    const bool leading = view->trick_size == 0;
    if (view->tricks_won[me] < view->bids[me]) { /* still needs tricks */
        if (sure) return weakest(sure, trump);    /* cheapest certain winner */
        if (leading) return strongest(legal, trump);
        if (wins) return strongest(wins, trump); /* best chance to hold the trick */
        return weakest(legal, trump);            /* cannot win: discard the weakest card */
    }
    /* Has enough tricks: try to lose. */
    if (leading) return weakest(legal, trump);
    const CardSet losing = legal & ~wins;
    if (losing) return strongest(losing, trump); /* get rid of the highest losing card */
    return weakest(legal, trump);
}

Agent *heuristic_agent_create(void) {
    Agent *a = calloc(1, sizeof *a);
    a->name = "heuristic";
    a->choose_trump = heuristic_choose_trump;
    a->bid = heuristic_bid;
    a->play = heuristic_play;
    a->clone = plain_clone;
    a->destroy = plain_destroy;
    return a;
}

/* ------------------------------------------------------------------------ */
/* Models                                                                   */
/* ------------------------------------------------------------------------ */

#define MODEL_MAGIC 0x47415A57u /* "WZAG" */
#define MODEL_VERSION 1

static Mlp *make_net(int inputs, int hidden_layers, const int *hidden, int outputs, Activation act, Rng *rng) {
    int sizes[MLP_MAX_LAYERS + 1];
    if (hidden_layers < 0 || hidden_layers + 1 > MLP_MAX_LAYERS) return NULL;
    sizes[0] = inputs;
    for (int i = 0; i < hidden_layers; i++) sizes[i + 1] = hidden[i];
    sizes[hidden_layers + 1] = outputs;
    return mlp_create(hidden_layers + 1, sizes, act, rng);
}

Model *model_create(int num_players, int bid_layers, const int *bid_hidden, int play_layers,
                    const int *play_hidden, Activation activation, Rng *rng) {
    Model *m = calloc(1, sizeof *m);
    m->num_players = num_players;
    m->bid_net = make_net(BID_FEATURES, bid_layers, bid_hidden, BID_ACTIONS, activation, rng);
    m->play_net = make_net(PLAY_FEATURES, play_layers, play_hidden, PLAY_ACTIONS, activation, rng);
    if (!m->bid_net || !m->play_net) {
        model_free(m);
        return NULL;
    }
    return m;
}

void model_free(Model *model) {
    if (!model) return;
    mlp_free(model->bid_net);
    mlp_free(model->play_net);
    free(model);
}

int model_save(const Model *model, const char *path) {
    char tmp[4096];
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    const int32_t header[5] = {(int32_t)MODEL_MAGIC, MODEL_VERSION, model->num_players, BID_FEATURES,
                               PLAY_FEATURES};
    bool ok = fwrite(header, sizeof(int32_t), 5, f) == 5 && mlp_write(model->bid_net, f) == 0 &&
              mlp_write(model->play_net, f) == 0;
    if (fclose(f) != 0) ok = false;
    /* Write then rename, so a reader never sees a half-written checkpoint. */
    if (!ok || rename(tmp, path) != 0) {
        remove(tmp);
        return -1;
    }
    return 0;
}

Model *model_load(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open model file %s\n", path);
        return NULL;
    }
    int32_t header[5];
    Model *m = NULL;
    if (fread(header, sizeof(int32_t), 5, f) == 5 && (uint32_t)header[0] == MODEL_MAGIC &&
        header[1] == MODEL_VERSION && header[3] == BID_FEATURES && header[4] == PLAY_FEATURES) {
        m = calloc(1, sizeof *m);
        m->num_players = header[2] >= MIN_PLAYERS && header[2] <= MAX_PLAYERS ? header[2] : 0;
        m->bid_net = mlp_read(f);
        m->play_net = mlp_read(f);
        if (!m->num_players || !m->bid_net || !m->play_net || mlp_inputs(m->bid_net) != BID_FEATURES ||
            mlp_outputs(m->bid_net) != BID_ACTIONS || mlp_inputs(m->play_net) != PLAY_FEATURES ||
            mlp_outputs(m->play_net) != PLAY_ACTIONS) {
            model_free(m);
            m = NULL;
        }
    }
    fclose(f);
    if (!m) fprintf(stderr, "%s is not a compatible model file\n", path);
    return m;
}

/* ------------------------------------------------------------------------ */
/* Neural agent                                                             */
/* ------------------------------------------------------------------------ */

typedef struct {
    const Model *model;
    float bid_epsilon, play_epsilon;
    MlpScratch *bid_scratch, *play_scratch;
    DecisionLog *log;
    float bid_x[BID_FEATURES];
    float play_x[PLAY_FEATURES];
} NeuralData;

/* Legal action with the highest predicted score. */
static int best_action(const float *q, uint64_t legal) {
    int best = __builtin_ctzll(legal);
    for (uint64_t it = legal & (legal - 1); it; it &= it - 1) {
        int a = __builtin_ctzll(it);
        if (q[a] > q[best]) best = a;
    }
    return best;
}

static int neural_choose_trump(Agent *self, const Round *view, Rng *rng) {
    (void)self;
    (void)rng;
    return choose_trump_by_strength(view);
}

static int neural_bid(Agent *self, const Round *view, Rng *rng) {
    NeuralData *d = self->data;
    const uint64_t legal = ((uint64_t)2 << view->round_size) - 1; /* bids 0..round_size */
    int bid;
    if (d->bid_epsilon > 0.0f && rng_uniform(rng) < d->bid_epsilon) {
        bid = rng_bit(rng, legal);
    } else {
        encode_bid(view, d->bid_x);
        bid = best_action(mlp_forward(d->model->bid_net, d->bid_scratch, d->bid_x), legal);
    }
    if (d->log) {
        assert(d->log->num_bids < d->log->max_bids);
        Decision *dec = &d->log->bids[d->log->num_bids++];
        dec->view = *view;
        dec->action = bid;
    }
    return bid;
}

static int neural_play(Agent *self, const Round *view, Rng *rng) {
    NeuralData *d = self->data;
    const CardSet hand = view->hands[view->to_act];
    SuitMap map;
    play_suit_map(view, &map);
    const uint64_t legal = play_actions_of_cards(round_legal_cards(view), &map);
    if ((legal & (legal - 1)) == 0) /* forced move: nothing to decide or learn */
        return card_of_play_action(__builtin_ctzll(legal), &map, hand);

    int action;
    if (d->play_epsilon > 0.0f && rng_uniform(rng) < d->play_epsilon) {
        action = rng_bit(rng, legal);
    } else {
        encode_play(view, &map, d->play_x);
        action = best_action(mlp_forward(d->model->play_net, d->play_scratch, d->play_x), legal);
    }
    if (d->log) {
        assert(d->log->num_plays < d->log->max_plays);
        Decision *dec = &d->log->plays[d->log->num_plays++];
        dec->view = *view;
        dec->action = action;
    }
    return card_of_play_action(action, &map, hand);
}

static void neural_destroy(Agent *self) {
    NeuralData *d = self->data;
    mlp_scratch_free(d->bid_scratch);
    mlp_scratch_free(d->play_scratch);
    free(d);
    free(self);
}

static Agent *neural_clone(const Agent *self) {
    const NeuralData *d = self->data;
    return neural_agent_create(d->model, d->bid_epsilon, d->play_epsilon);
}

Agent *neural_agent_create(const Model *model, float bid_epsilon, float play_epsilon) {
    NeuralData *d = calloc(1, sizeof *d);
    d->model = model;
    d->bid_epsilon = bid_epsilon;
    d->play_epsilon = play_epsilon;
    d->bid_scratch = mlp_scratch_create(model->bid_net);
    d->play_scratch = mlp_scratch_create(model->play_net);
    Agent *a = calloc(1, sizeof *a);
    a->name = "neural";
    a->choose_trump = neural_choose_trump;
    a->bid = neural_bid;
    a->play = neural_play;
    a->clone = neural_clone;
    a->destroy = neural_destroy;
    a->data = d;
    return a;
}

void neural_agent_set_epsilon(Agent *agent, float bid_epsilon, float play_epsilon) {
    NeuralData *d = agent->data;
    d->bid_epsilon = bid_epsilon;
    d->play_epsilon = play_epsilon;
}

void neural_agent_set_log(Agent *agent, DecisionLog *log) {
    NeuralData *d = agent->data;
    d->log = log;
}

Agent *agent_from_spec(const char *spec, int num_players, Model **model) {
    *model = NULL;
    if (strcmp(spec, "random") == 0) return random_agent_create();
    if (strcmp(spec, "heuristic") == 0) return heuristic_agent_create();
    Model *m = model_load(spec);
    if (!m) return NULL;
    if (m->num_players != num_players)
        fprintf(stderr, "warning: %s was trained for %d players, used with %d\n", spec, m->num_players,
                num_players);
    *model = m;
    return neural_agent_create(m, 0.0f, 0.0f);
}
