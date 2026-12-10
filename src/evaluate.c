/* Measures the strength of an agent against copies of another one, with
 * duplicate games (same cards, rotating seats; see arena.h). */

#include <getopt.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "agents.h"
#include "arena.h"

static void usage(const char *prog) {
    fprintf(stderr,
            "usage: %s --agent SPEC [options]\n"
            "  SPEC is random, heuristic or a model file\n"
            "  --agent SPEC      agent to evaluate\n"
            "  --opponent SPEC   agent in the other seats (heuristic)\n"
            "  --players N       table size (4)\n"
            "  --deals N         number of card sequences; each gives players + 1 games (2000)\n"
            "  --seed N          seed of the deals (777)\n"
            "  --threads N       OpenMP threads (all cores)\n"
            "  --per-round       also print the mean score for each round size\n"
            "  --csv             print one CSV line (with a header) instead of the report\n",
            prog);
    exit(EXIT_FAILURE);
}

int main(int argc, char **argv) {
    const char *agent_spec = NULL, *opponent_spec = "heuristic";
    int players = 4, deals = 2000, threads = 0;
    unsigned long long seed = 777;
    bool per_round = false, csv = false;
    static const struct option options[] = {{"agent", required_argument, 0, 'a'},
                                            {"opponent", required_argument, 0, 'o'},
                                            {"players", required_argument, 0, 'p'},
                                            {"deals", required_argument, 0, 'd'},
                                            {"seed", required_argument, 0, 's'},
                                            {"threads", required_argument, 0, 't'},
                                            {"per-round", no_argument, 0, 'r'},
                                            {"csv", no_argument, 0, 'c'},
                                            {"help", no_argument, 0, 'h'},
                                            {0, 0, 0, 0}};
    int opt;
    while ((opt = getopt_long(argc, argv, "a:o:p:d:s:t:rch", options, NULL)) != -1) {
        switch (opt) {
        case 'a': agent_spec = optarg; break;
        case 'o': opponent_spec = optarg; break;
        case 'p': players = atoi(optarg); break;
        case 'd': deals = atoi(optarg); break;
        case 's': seed = strtoull(optarg, NULL, 10); break;
        case 't': threads = atoi(optarg); break;
        case 'r': per_round = true; break;
        case 'c': csv = true; break;
        default: usage(argv[0]);
        }
    }
    if (!agent_spec || optind != argc || players < MIN_PLAYERS || players > MAX_PLAYERS || deals < 2)
        usage(argv[0]);
    if (threads > 0) omp_set_num_threads(threads);

    Model *agent_model, *opponent_model;
    Agent *agent = agent_from_spec(agent_spec, players, &agent_model);
    Agent *opponent = agent_from_spec(opponent_spec, players, &opponent_model);
    if (!agent || !opponent) return EXIT_FAILURE;

    double start = omp_get_wtime();
    EvalStats s = evaluate(agent, opponent, players, deals, seed);
    if (csv) {
        printf("agent,opponent,deals,score,score_se,opponents,margin,margin_se,dup,dup_se,win,win_se,"
               "bid_exact,bid_exact_opp\n");
        printf("%s,%s,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.5f,%.5f,%.5f,%.5f\n", agent_spec, opponent_spec,
               deals, s.score, s.score_se, s.opponents, s.margin, s.margin_se, s.dup, s.dup_se, s.win, s.win_se,
               s.bid_exact, s.bid_exact_opp);
    } else {
        print_eval(&s, agent_spec, opponent_spec, per_round);
        printf("(%.1f s)\n", omp_get_wtime() - start);
    }

    agent_free(agent);
    agent_free(opponent);
    model_free(agent_model);
    model_free(opponent_model);
    return EXIT_SUCCESS;
}
