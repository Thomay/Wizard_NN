/* Play Wizard in the terminal against trained agents (you sit in seat 0). */

#include <getopt.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "agents.h"
#include "arena.h"

static const char *player_name(int p) {
    static const char *const names[MAX_PLAYERS] = {"You", "West", "North", "East", "Bot 5", "Bot 6"};
    return names[p];
}

/* "You bid" but "West bids". */
static const char *verb(int p, const char *base) {
    static char buf[32];
    snprintf(buf, sizeof buf, "%s%s", base, p == 0 ? "" : "s");
    return buf;
}

/* Reads an integer in [lo, hi]; exits on end of input. */
static int read_choice(const char *prompt, int lo, int hi) {
    char line[128];
    for (;;) {
        printf("%s [%d-%d]: ", prompt, lo, hi);
        fflush(stdout);
        if (!fgets(line, sizeof line, stdin)) {
            printf("\nbye\n");
            exit(EXIT_SUCCESS);
        }
        char *end;
        long v = strtol(line, &end, 10);
        if (end != line && v >= lo && v <= hi) return (int)v;
        printf("  please enter a number between %d and %d\n", lo, hi);
    }
}

/* Display order: Wizards, trumps, other suits, Jesters; high cards first. */
static int display_key(int card, int trump) {
    if (is_wizard(card)) return 0;
    if (is_jester(card)) return 1000;
    int suit_order = card_suit(card) == trump ? 0 : 1 + card_suit(card);
    return 100 * (suit_order + 1) + (NUM_RANKS - card_rank(card));
}

static int sorted_cards(CardSet set, int trump, int *out) {
    int count = 0;
    for (CardSet it = set; it; it &= it - 1) out[count++] = set_lowest(it);
    for (int i = 1; i < count; i++) /* insertion sort */
        for (int j = i; j > 0 && display_key(out[j], trump) < display_key(out[j - 1], trump); j--) {
            int t = out[j];
            out[j] = out[j - 1];
            out[j - 1] = t;
        }
    return count;
}

static void print_hand(const Round *r, int player) {
    int cards[MAX_ROUND_SIZE];
    int count = sorted_cards(r->hands[player], r->trump, cards);
    char name[32];
    printf("Your hand:");
    for (int i = 0; i < count; i++) {
        card_name(cards[i], name, sizeof name);
        printf(" [%s]", name);
    }
    printf("\n");
}

static void print_trick(const Round *r) {
    char name[32];
    printf("Trick so far:");
    if (r->trick_size == 0) printf(" (you lead)");
    for (int i = 0; i < r->trick_size; i++) {
        card_name(r->trick[i], name, sizeof name);
        printf(" %s: %s%s", player_name((r->leader + i) % r->num_players), name, i + 1 < r->trick_size ? "," : "");
    }
    printf("\n");
}

static void print_status(const Round *r) {
    printf("Bids / tricks:");
    for (int p = 0; p < r->num_players; p++)
        printf("  %s %d/%d", player_name(p), r->tricks_won[p], r->bids[p]);
    printf("\n");
}

static int human_choose_trump(const Round *r) {
    print_hand(r, 0);
    printf("A Wizard was turned up: as the dealer, you choose trump.\n");
    for (int s = 0; s < NUM_SUITS; s++) printf("  %d: %s\n", s + 1, suit_name(s));
    return read_choice("Trump suit", 1, NUM_SUITS) - 1;
}

static int human_bid(const Round *r) {
    print_hand(r, 0);
    return read_choice("How many tricks will you win", 0, r->round_size);
}

static int human_play(const Round *r) {
    print_trick(r);
    int cards[MAX_ROUND_SIZE];
    int count = sorted_cards(r->hands[0], r->trump, cards);
    const CardSet legal = round_legal_cards(r);
    char name[32];
    int choices[MAX_ROUND_SIZE], num_choices = 0;
    printf("Your hand:");
    for (int i = 0; i < count; i++) {
        card_name(cards[i], name, sizeof name);
        if (set_has(legal, cards[i])) {
            choices[num_choices++] = cards[i];
            printf("  %d:%s", num_choices, name);
        } else {
            printf("  (%s)", name);
        }
    }
    printf("\n");
    return choices[read_choice("Card to play", 1, num_choices) - 1];
}

int main(int argc, char **argv) {
    const char *spec = "models/wizard.bin";
    int players = 4;
    unsigned long long seed = (unsigned long long)time(NULL);
    static const struct option options[] = {{"model", required_argument, 0, 'm'},
                                            {"players", required_argument, 0, 'p'},
                                            {"seed", required_argument, 0, 's'},
                                            {"help", no_argument, 0, 'h'},
                                            {0, 0, 0, 0}};
    int opt;
    while ((opt = getopt_long(argc, argv, "m:p:s:h", options, NULL)) != -1) {
        switch (opt) {
        case 'm': spec = optarg; break;
        case 'p': players = atoi(optarg); break;
        case 's': seed = strtoull(optarg, NULL, 10); break;
        default:
            fprintf(stderr,
                    "usage: %s [--model FILE|heuristic|random] [--players N] [--seed N]\n"
                    "Play a full game against the agents (models/wizard.bin by default).\n",
                    argv[0]);
            return EXIT_FAILURE;
        }
    }
    if (players < MIN_PLAYERS || players > MAX_PLAYERS) {
        fprintf(stderr, "players must be between %d and %d\n", MIN_PLAYERS, MAX_PLAYERS);
        return EXIT_FAILURE;
    }
    Model *model;
    Agent *bot = agent_from_spec(spec, players, &model);
    if (!bot) return EXIT_FAILURE;

    Rng deal_rng, bot_rng;
    rng_seed(&deal_rng, seed);
    rng_seed(&bot_rng, seed_mix(seed, 1));
    int total[MAX_PLAYERS] = {0};
    char name[32];
    printf("Wizard: you against %d %s agents (seed %llu). Rules: see README.md.\n", players - 1, bot->name, seed);

    const int first_dealer = rng_int(&deal_rng, players);
    for (int k = 1; k <= rounds_per_game(players); k++) {
        Round r, view;
        round_deal(&r, players, k, (first_dealer + k - 1) % players, &deal_rng);
        card_name(r.turned_card, name, sizeof name);
        printf("\n=================== Round %d: %d card%s each, %s deals ===================\n", k, k,
               k > 1 ? "s" : "", player_name(r.dealer));
        printf("Turned-up card: %s\n", r.turned_card == NO_CARD ? "none (last round)" : name);

        while (r.phase != PHASE_OVER) {
            const int p = r.to_act;
            round_observe(&r, p, &view);
            if (r.phase == PHASE_CHOOSE_TRUMP) {
                int suit = p == 0 ? human_choose_trump(&view) : bot->choose_trump(bot, &view, &bot_rng);
                round_choose_trump(&r, suit);
                printf("%s %s %s as trump.\n", player_name(p), verb(p, "choose"), suit_name(suit));
            } else if (r.phase == PHASE_BIDDING) {
                if (r.to_act == (r.dealer + 1) % players) printf("Trump: %s\n", suit_name(r.trump));
                int bid = p == 0 ? human_bid(&view) : bot->bid(bot, &view, &bot_rng);
                round_bid(&r, bid);
                printf("%s %s %d.\n", player_name(p), verb(p, "bid"), bid);
            } else {
                if (r.trick_size == 0 && r.tricks_played == 0) print_status(&r);
                int card = p == 0 ? human_play(&view) : bot->play(bot, &view, &bot_rng);
                card_name(card, name, sizeof name);
                if (p != 0) printf("%s plays %s.\n", player_name(p), name);
                round_play(&r, card);
                if (r.trick_size == 0) { /* trick complete */
                    printf("-> %s %s the trick.\n", player_name(r.last_winner), verb(r.last_winner, "win"));
                    print_status(&r);
                    printf("\n");
                }
            }
        }
        printf("Round %d scores:", k);
        for (int p = 0; p < players; p++) {
            int s = round_score(&r, p);
            total[p] += s;
            printf("  %s %+d (total %d)", player_name(p), s, total[p]);
        }
        printf("\n");
    }

    int best = total[0], winners = 0;
    for (int p = 1; p < players; p++)
        if (total[p] > best) best = total[p];
    printf("\nFinal scores:");
    for (int p = 0; p < players; p++) {
        printf("  %s %d", player_name(p), total[p]);
        winners += total[p] == best;
    }
    printf("\n%s\n", total[0] < best ? "You lose." : winners > 1 ? "Shared win!" : "You win!");
    agent_free(bot);
    model_free(model);
    return EXIT_SUCCESS;
}
