#ifndef WIZARD_AGENTS_H
#define WIZARD_AGENTS_H

#include "encoding.h"
#include "game.h"
#include "nn.h"
#include "rng.h"

/* A player. Every decision receives the round as seen by the acting player
 * (view->to_act), with the other hands hidden, so an agent cannot cheat.
 * Agents keep no memory between decisions (only scratch buffers), so one
 * instance can play every seat of a table; give each thread its own instance
 * with agent_clone(). */
typedef struct Agent Agent;
struct Agent {
    const char *name;
    int (*choose_trump)(Agent *self, const Round *view, Rng *rng); /* dealer, Wizard turned up */
    int (*bid)(Agent *self, const Round *view, Rng *rng);
    int (*play)(Agent *self, const Round *view, Rng *rng); /* returns a legal card */
    Agent *(*clone)(const Agent *self);
    void (*destroy)(Agent *self);
    void *data;
};

Agent *agent_clone(const Agent *agent);
void agent_free(Agent *agent);

/* Uniformly random legal decisions. */
Agent *random_agent_create(void);
/* Hand-written rules: card-strength bidding, then try to win exactly the
 * number of tricks bid. The reference opponent for evaluation. */
Agent *heuristic_agent_create(void);
/* Trump choice shared by all non-random agents: the suit with the most
 * (and then the strongest) cards in hand. */
int choose_trump_by_strength(const Round *view);

/* A trained neural agent: two Q-networks giving the expected round score of
 * every bid and of every card. */
typedef struct {
    int num_players; /* table size the networks were trained for */
    Mlp *bid_net;    /* BID_FEATURES -> BID_ACTIONS */
    Mlp *play_net;   /* PLAY_FEATURES -> PLAY_ACTIONS */
} Model;

Model *model_create(int num_players, int bid_layers, const int *bid_hidden, int play_layers,
                    const int *play_hidden, Activation activation, Rng *rng);
Model *model_load(const char *path); /* NULL (and a message on stderr) on failure */
int model_save(const Model *model, const char *path);
void model_free(Model *model);

/* A decision recorded during self-play, to be turned into a training sample. */
typedef struct {
    Round view; /* what the player saw */
    int action; /* the bid, or the play action index */
} Decision;

typedef struct {
    Decision *bids;
    int num_bids, max_bids;
    Decision *plays;
    int num_plays, max_plays;
} DecisionLog;

/* Epsilon-greedy neural agent: with probability epsilon a uniformly random
 * legal action, otherwise the action with the highest predicted score. */
Agent *neural_agent_create(const Model *model, float bid_epsilon, float play_epsilon);
void neural_agent_set_epsilon(Agent *agent, float bid_epsilon, float play_epsilon);
/* When `log` is not NULL every decision is appended to it. */
void neural_agent_set_log(Agent *agent, DecisionLog *log);

/* "random", "heuristic" or the path of a model file. When a model is loaded it
 * is returned in *model (to be freed by the caller after the agent). */
Agent *agent_from_spec(const char *spec, int num_players, Model **model);

#endif
