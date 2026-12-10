#include "arena.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void play_round(Round *r, Agent *const *seats, int num_players, int round_size, int dealer, Rng *deal_rng,
                Rng *agent_rng) {
    round_deal(r, num_players, round_size, dealer, deal_rng);
    Round view;
    while (r->phase != PHASE_OVER) {
        Agent *agent = seats[r->to_act];
        round_observe(r, r->to_act, &view);
        switch (r->phase) {
        case PHASE_CHOOSE_TRUMP: round_choose_trump(r, agent->choose_trump(agent, &view, agent_rng)); break;
        case PHASE_BIDDING: round_bid(r, agent->bid(agent, &view, agent_rng)); break;
        case PHASE_PLAYING: round_play(r, agent->play(agent, &view, agent_rng)); break;
        case PHASE_OVER: break;
        }
    }
}

void play_game(Agent *const *seats, int num_players, int first_dealer, Rng *deal_rng, Rng *agent_rng,
               GameRecord *rec) {
    memset(rec, 0, sizeof *rec);
    rec->num_rounds = rounds_per_game(num_players);
    for (int k = 0; k < rec->num_rounds; k++) {
        Round r;
        play_round(&r, seats, num_players, k + 1, (first_dealer + k) % num_players, deal_rng, agent_rng);
        for (int p = 0; p < num_players; p++) {
            rec->bid[k][p] = r.bids[p];
            rec->tricks[k][p] = r.tricks_won[p];
            rec->score[k][p] = round_score(&r, p);
            rec->total[p] += rec->score[k][p];
        }
    }
}

static double mean_of(const double *x, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += x[i];
    return s / n;
}

static double std_error(const double *x, int n) {
    if (n < 2) return 0.0;
    double m = mean_of(x, n), s = 0.0;
    for (int i = 0; i < n; i++) s += (x[i] - m) * (x[i] - m);
    return sqrt(s / (n - 1) / n);
}

EvalStats evaluate(const Agent *candidate, const Agent *opponent, int num_players, int num_deals,
                   uint64_t seed) {
    const int n = num_players, rounds = rounds_per_game(n);
    double *score = calloc((size_t)num_deals, sizeof(double));
    double *opp = calloc((size_t)num_deals, sizeof(double));
    double *margin = calloc((size_t)num_deals, sizeof(double));
    double *dup = calloc((size_t)num_deals, sizeof(double));
    double *win = calloc((size_t)num_deals, sizeof(double));
    long exact = 0, exact_opp = 0;
    double round_sum[MAX_ROUND_SIZE + 1] = {0}, round_sum_opp[MAX_ROUND_SIZE + 1] = {0};

#pragma omp parallel
    {
        Agent *cand = agent_clone(candidate), *other = agent_clone(opponent);
        long my_exact = 0, my_exact_opp = 0;
        double my_round[MAX_ROUND_SIZE + 1] = {0}, my_round_opp[MAX_ROUND_SIZE + 1] = {0};
        Agent *seats[MAX_PLAYERS];

#pragma omp for schedule(dynamic)
        for (int d = 0; d < num_deals; d++) {
            const uint64_t deal_seed = seed_mix(seed, (uint64_t)d);
            const int first_dealer = d % n;
            Rng deal_rng, agent_rng;

            /* Reference game: the opponent in every seat. */
            GameRecord base;
            for (int j = 0; j < n; j++) seats[j] = other;
            rng_seed(&deal_rng, deal_seed);
            rng_seed(&agent_rng, seed_mix(deal_seed, 0));
            play_game(seats, n, first_dealer, &deal_rng, &agent_rng, &base);
            for (int k = 0; k < rounds; k++)
                for (int j = 0; j < n; j++) {
                    my_exact_opp += base.bid[k][j] == base.tricks[k][j];
                    my_round_opp[k + 1] += base.score[k][j];
                }

            /* The candidate in each seat, on the same cards. */
            for (int seat = 0; seat < n; seat++) {
                for (int j = 0; j < n; j++) seats[j] = j == seat ? cand : other;
                rng_seed(&deal_rng, deal_seed);
                rng_seed(&agent_rng, seed_mix(deal_seed, (uint64_t)seat + 1));
                GameRecord g;
                play_game(seats, n, first_dealer, &deal_rng, &agent_rng, &g);

                const int mine = g.total[seat];
                double others = 0.0;
                int ahead = 0, tied = 0;
                for (int j = 0; j < n; j++) {
                    if (j == seat) continue;
                    others += g.total[j];
                    ahead += g.total[j] > mine;
                    tied += g.total[j] == mine;
                }
                others /= n - 1;
                score[d] += mine;
                opp[d] += others;
                margin[d] += mine - others;
                dup[d] += mine - base.total[seat];
                win[d] += ahead == 0 ? 1.0 / (1 + tied) : 0.0;
                for (int k = 0; k < rounds; k++) {
                    my_exact += g.bid[k][seat] == g.tricks[k][seat];
                    my_round[k + 1] += g.score[k][seat];
                }
            }
            score[d] /= n;
            opp[d] /= n;
            margin[d] /= n;
            dup[d] /= n;
            win[d] /= n;
        }

#pragma omp critical
        {
            exact += my_exact;
            exact_opp += my_exact_opp;
            for (int k = 0; k <= MAX_ROUND_SIZE; k++) {
                round_sum[k] += my_round[k];
                round_sum_opp[k] += my_round_opp[k];
            }
        }
        agent_free(cand);
        agent_free(other);
    }

    EvalStats s = {0};
    s.num_players = n;
    s.num_deals = num_deals;
    s.score = mean_of(score, num_deals);
    s.score_se = std_error(score, num_deals);
    s.opponents = mean_of(opp, num_deals);
    s.margin = mean_of(margin, num_deals);
    s.margin_se = std_error(margin, num_deals);
    s.dup = mean_of(dup, num_deals);
    s.dup_se = std_error(dup, num_deals);
    s.win = mean_of(win, num_deals);
    s.win_se = std_error(win, num_deals);
    const double candidate_rounds = (double)num_deals * n * rounds; /* one candidate per game */
    s.bid_exact = exact / candidate_rounds;
    s.bid_exact_opp = exact_opp / candidate_rounds;
    for (int k = 1; k <= rounds; k++) {
        s.round_score[k] = round_sum[k] / ((double)num_deals * n);
        s.round_score_opp[k] = round_sum_opp[k] / ((double)num_deals * n);
    }
    free(score);
    free(opp);
    free(margin);
    free(dup);
    free(win);
    return s;
}

void print_eval(const EvalStats *s, const char *candidate_name, const char *opponent_name, bool per_round) {
    const int n = s->num_players;
    printf("Candidate %s vs %d x %s, %d deals (%d games), 95%% confidence intervals\n", candidate_name, n - 1,
           opponent_name, s->num_deals, s->num_deals * (n + 1));
    printf("  candidate score per game       %8.1f  +/- %.1f\n", s->score, 1.96 * s->score_se);
    printf("  opponent score per game        %8.1f\n", s->opponents);
    printf("  margin (candidate - opponents) %8.1f  +/- %.1f\n", s->margin, 1.96 * s->margin_se);
    printf("  duplicate gain vs %-12s %8.1f  +/- %.1f   (same cards, same seat)\n", opponent_name, s->dup,
           1.96 * s->dup_se);
    printf("  win rate                       %7.1f%%  +/- %.1f%%   (%.1f%% = chance)\n", 100 * s->win,
           196 * s->win_se, 100.0 / n);
    printf("  exact bids                     %7.1f%%   (%s alone: %.1f%%)\n", 100 * s->bid_exact,
           opponent_name, 100 * s->bid_exact_opp);
    if (!per_round) return;
    printf("  mean score per round size (candidate / %s in its place):\n", opponent_name);
    for (int k = 1; k <= rounds_per_game(n); k++)
        printf("    %2d cards: %7.2f / %7.2f\n", k, s->round_score[k], s->round_score_opp[k]);
}
