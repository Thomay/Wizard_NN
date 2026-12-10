#ifndef WIZARD_ARENA_H
#define WIZARD_ARENA_H

#include "agents.h"

/* Plays a whole round (deal, trump choice, bids, tricks). `deal_rng` is only
 * used to shuffle, `agent_rng` only by the agents: replaying with the same
 * deal_rng state gives the same cards whatever the agents do. */
void play_round(Round *r, Agent *const *seats, int num_players, int round_size, int dealer, Rng *deal_rng,
                Rng *agent_rng);

typedef struct {
    int num_rounds;
    int total[MAX_PLAYERS]; /* final scores */
    int score[MAX_ROUND_SIZE][MAX_PLAYERS];
    int bid[MAX_ROUND_SIZE][MAX_PLAYERS];
    int tricks[MAX_ROUND_SIZE][MAX_PLAYERS];
} GameRecord;

/* Plays a full game: rounds of 1, 2, ... 60/num_players cards, the dealer
 * moving one seat clockwise each round. */
void play_game(Agent *const *seats, int num_players, int first_dealer, Rng *deal_rng, Rng *agent_rng,
               GameRecord *rec);

/* Duplicate evaluation of `candidate` against copies of `opponent`.
 * For each of `num_deals` card sequences, full games are played with the
 * candidate in every seat in turn (the other seats taken by the opponent), plus
 * one game with the opponent in every seat. Comparing the candidate with the
 * opponent on the same cards removes most of the luck of the deal. Statistics
 * are averaged per deal, so standard errors are over independent deals. */
typedef struct {
    int num_players, num_deals;
    double score, score_se;   /* candidate's game score */
    double opponents;         /* mean game score of an opponent at the same tables */
    double margin, margin_se; /* candidate minus mean opponent, same game */
    double dup, dup_se;       /* candidate minus the opponent in the same seat with the same cards */
    double win, win_se;       /* games the candidate finished first (ties shared) */
    double bid_exact;         /* candidate's rounds with tricks == bid */
    double bid_exact_opp;     /* same for the opponent in the all-opponent games */
    double round_score[MAX_ROUND_SIZE + 1];     /* candidate's mean score per round size */
    double round_score_opp[MAX_ROUND_SIZE + 1]; /* opponent's, all-opponent games */
} EvalStats;

EvalStats evaluate(const Agent *candidate, const Agent *opponent, int num_players, int num_deals,
                   uint64_t seed);
void print_eval(const EvalStats *s, const char *candidate_name, const char *opponent_name, bool per_round);

#endif
