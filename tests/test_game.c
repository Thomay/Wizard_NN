/* Tests of the rules engine, the feature encoding and the baseline agents. */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "agents.h"
#include "arena.h"
#include "encoding.h"
#include "game.h"

static int checks = 0, failures = 0;
#define CHECK(cond)                                                                    \
    do {                                                                               \
        checks++;                                                                      \
        if (!(cond)) {                                                                 \
            failures++;                                                                \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                              \
    } while (0)

enum { RED, BLUE, GREEN, YELLOW };
#define C(suit, rank) make_card(suit, rank)
#define WIZ(i) (FIRST_WIZARD + (i))
#define JES(i) (FIRST_JESTER + (i))

static CardSet set_of(const int *cards, int count) {
    CardSet s = 0;
    for (int i = 0; i < count; i++) s |= card_bit(cards[i]);
    return s;
}
#define SET(...) set_of((const int[]){__VA_ARGS__}, sizeof((const int[]){__VA_ARGS__}) / sizeof(int))

static void test_deck(void) {
    int per_suit[NUM_SUITS] = {0}, wizards = 0, jesters = 0;
    for (int c = 0; c < DECK_SIZE; c++) {
        if (is_wizard(c)) {
            wizards++;
        } else if (is_jester(c)) {
            jesters++;
        } else {
            per_suit[card_suit(c)]++;
            CHECK(card_rank(c) >= 1 && card_rank(c) <= 13);
            CHECK(make_card(card_suit(c), card_rank(c)) == c);
        }
    }
    CHECK(wizards == 4 && jesters == 4);
    for (int s = 0; s < NUM_SUITS; s++) CHECK(per_suit[s] == 13);
    CHECK(set_size(FULL_DECK) == DECK_SIZE);
    CHECK(rounds_per_game(3) == 20 && rounds_per_game(4) == 15);
    CHECK(rounds_per_game(5) == 12 && rounds_per_game(6) == 10);
    CHECK(higher_in_suit(C(RED, 11)) == SET(C(RED, 12), C(RED, 13)));
    CHECK(higher_in_suit(C(YELLOW, 13)) == 0);
}

static void test_trick_winner(void) {
    int t1[] = {C(RED, 5), C(RED, 10), C(BLUE, 13), C(RED, 2)};
    CHECK(trick_winner(t1, 4, NO_SUIT) == 1); /* highest card of the led suit */
    int t2[] = {C(RED, 5), C(GREEN, 2), C(RED, 13), C(BLUE, 1)};
    CHECK(trick_winner(t2, 4, GREEN) == 1); /* any trump beats the led suit */
    int t3[] = {C(RED, 5), C(GREEN, 2), C(GREEN, 9), C(BLUE, 1)};
    CHECK(trick_winner(t3, 4, GREEN) == 2); /* highest trump */
    int t4[] = {C(RED, 5), WIZ(0), WIZ(1), C(GREEN, 13)};
    CHECK(trick_winner(t4, 4, GREEN) == 1); /* first Wizard */
    int t5[] = {JES(0), JES(1), JES(2), JES(3)};
    CHECK(trick_winner(t5, 4, GREEN) == 0); /* only Jesters: the first one */
    int t6[] = {JES(0), C(RED, 5), C(RED, 10), C(BLUE, 13)};
    CHECK(trick_winner(t6, 4, NO_SUIT) == 2); /* Jester led: the first suit card sets the suit */
    int t7[] = {JES(0), WIZ(2), C(RED, 10), WIZ(3)};
    CHECK(trick_winner(t7, 4, RED) == 1);
    int t8[] = {C(BLUE, 3), JES(0), C(BLUE, 2), C(YELLOW, 13)};
    CHECK(trick_winner(t8, 4, RED) == 0); /* an off-suit card never wins */
    int t9[] = {JES(1), JES(2), C(YELLOW, 1), JES(3)};
    CHECK(trick_winner(t9, 4, RED) == 2); /* any suit card beats Jesters */
    int t10[] = {WIZ(0), C(RED, 13), WIZ(1)};
    CHECK(trick_winner(t10, 3, RED) == 0); /* a led Wizard wins */
    int t11[] = {C(BLUE, 1), C(RED, 1), C(RED, 13), C(BLUE, 13), C(GREEN, 13)};
    CHECK(trick_winner(t11, 5, RED) == 2);
    int t12[] = {C(BLUE, 7), JES(0), C(BLUE, 6)};
    CHECK(trick_winner(t12, 3, NO_SUIT) == 0);
    int t13[] = {C(GREEN, 4), C(RED, 2), C(GREEN, 13), C(RED, 1)};
    CHECK(trick_winner(t13, 4, RED) == 1); /* a low trump beats the highest led card */
}

/* A table with `hand` for player 0, who plays after the cards in `trick`. */
static Round table(CardSet hand, int trump, const int *trick, int trick_size) {
    Round r;
    memset(&r, 0, sizeof r);
    r.num_players = 4;
    r.round_size = 5;
    r.phase = PHASE_PLAYING;
    r.trump = trump;
    r.leader = (4 - trick_size) % 4;
    r.to_act = 0;
    r.hands[0] = hand;
    r.trick_size = trick_size;
    for (int i = 0; i < trick_size; i++) r.trick[i] = trick[i];
    r.turned_card = NO_CARD;
    return r;
}

static void test_legal_moves(void) {
    const CardSet hand = SET(C(RED, 3), C(RED, 9), C(BLUE, 5), WIZ(0), JES(0));
    Round r = table(hand, GREEN, NULL, 0);
    CHECK(round_legal_cards(&r) == hand); /* leading: anything */

    int red_led[] = {C(RED, 7)};
    r = table(hand, GREEN, red_led, 1);
    CHECK(round_lead_suit(&r) == RED);
    CHECK(round_legal_cards(&r) == SET(C(RED, 3), C(RED, 9), WIZ(0), JES(0))); /* follow, or Wizard/Jester */

    int yellow_led[] = {C(YELLOW, 7)};
    r = table(hand, GREEN, yellow_led, 1);
    CHECK(round_legal_cards(&r) == hand); /* void in the led suit */

    int wizard_led[] = {WIZ(1), C(BLUE, 2)};
    r = table(hand, GREEN, wizard_led, 2);
    CHECK(round_lead_suit(&r) == NO_SUIT);
    CHECK(round_legal_cards(&r) == hand); /* a led Wizard frees the trick */

    int jester_led[] = {JES(1)};
    r = table(hand, GREEN, jester_led, 1);
    CHECK(round_lead_suit(&r) == NO_SUIT);
    CHECK(round_legal_cards(&r) == hand); /* no suit yet */

    int jester_then_blue[] = {JES(1), C(BLUE, 2)};
    r = table(hand, GREEN, jester_then_blue, 2);
    CHECK(round_lead_suit(&r) == BLUE); /* the first suit card after a Jester sets the suit */
    CHECK(round_legal_cards(&r) == SET(C(BLUE, 5), WIZ(0), JES(0)));

    int jester_then_wizard[] = {JES(1), WIZ(1), C(BLUE, 2)};
    r = table(hand, GREEN, jester_then_wizard, 3);
    CHECK(round_lead_suit(&r) == NO_SUIT);
    CHECK(round_legal_cards(&r) == hand);

    /* Wins now / sure win, from player 0's point of view. */
    int blue_trick[] = {C(BLUE, 4), C(BLUE, 12)};
    r = table(SET(C(BLUE, 13), C(BLUE, 5), C(GREEN, 2)), GREEN, blue_trick, 2);
    CHECK(round_card_wins_now(&r, C(BLUE, 13)));
    CHECK(!round_card_wins_now(&r, C(BLUE, 5)));
    CardSet unseen = round_unseen_cards(&r);
    CHECK(!set_has(unseen, C(BLUE, 12)) && !set_has(unseen, C(BLUE, 13)) && set_has(unseen, WIZ(0)));
    CHECK(!round_card_sure_win(&r, C(BLUE, 13), unseen)); /* the last player may trump or play a Wizard */
    r.trick[2] = C(RED, 1);
    r.trick_size = 3;
    r.leader = 1;
    CHECK(round_card_sure_win(&r, C(BLUE, 13), round_unseen_cards(&r))); /* last to play */
}

static void test_round_flow(void) {
    /* 3 players, 2 cards each, dealer 0: player 1 bids first and leads. Trump: yellow. */
    CardSet hands[3] = {SET(C(RED, 1), C(BLUE, 9)), SET(C(RED, 7), C(GREEN, 3)), SET(C(YELLOW, 2), JES(0))};
    Round r;
    round_start(&r, 3, 2, 0, hands, C(YELLOW, 13));
    CHECK(r.phase == PHASE_BIDDING && r.trump == YELLOW && r.to_act == 1);
    round_bid(&r, 1);
    CHECK(r.to_act == 2);
    round_bid(&r, 0);
    CHECK(r.to_act == 0);
    round_bid(&r, 1);
    CHECK(r.phase == PHASE_PLAYING && r.to_act == 1 && r.leader == 1);

    round_play(&r, C(RED, 7)); /* player 1 leads red */
    CHECK(r.to_act == 2);
    CHECK(round_legal_cards(&r) == hands[2]); /* player 2 has no red */
    round_play(&r, C(YELLOW, 2));             /* ...and trumps */
    CHECK(r.known_void[2] == 1u << RED);
    CHECK(round_legal_cards(&r) == SET(C(RED, 1))); /* player 0 must follow red */
    round_play(&r, C(RED, 1));
    CHECK(r.tricks_won[2] == 1 && r.tricks_played == 1);
    CHECK(r.leader == 2 && r.to_act == 2); /* the winner leads the next trick */
    CHECK(r.last_winner == 2 && r.last_trick[1] == C(YELLOW, 2));

    round_play(&r, JES(0)); /* Jester led: no suit yet */
    CHECK(round_legal_cards(&r) == SET(C(BLUE, 9)));
    round_play(&r, C(BLUE, 9)); /* player 0 sets blue */
    CHECK(round_lead_suit(&r) == BLUE);
    round_play(&r, C(GREEN, 3)); /* player 1 has no blue */
    CHECK(r.known_void[1] == 1u << BLUE);
    CHECK(r.phase == PHASE_OVER && r.to_act == NO_PLAYER);
    CHECK(r.tricks_won[0] == 1 && r.tricks_won[1] == 0 && r.tricks_won[2] == 1);
    CHECK(round_score(&r, 0) == 30);  /* bid 1, won 1 */
    CHECK(round_score(&r, 1) == -10); /* bid 1, won 0 */
    CHECK(round_score(&r, 2) == -10); /* bid 0, won 1 */

    CHECK(bid_score(0, 0) == 20 && bid_score(3, 3) == 50 && bid_score(3, 1) == -20 && bid_score(0, 2) == -20);

    /* A turned-up Wizard: the dealer chooses trump before the bidding. */
    round_start(&r, 3, 2, 1, hands, WIZ(3));
    CHECK(r.phase == PHASE_CHOOSE_TRUMP && r.to_act == 1 && r.trump == NO_SUIT);
    round_choose_trump(&r, BLUE);
    CHECK(r.phase == PHASE_BIDDING && r.trump == BLUE && r.to_act == 2);

    /* A turned-up Jester: no trump. */
    round_start(&r, 3, 2, 2, hands, JES(3));
    CHECK(r.phase == PHASE_BIDDING && r.trump == NO_SUIT && r.to_act == 0);

    /* Last round: every card is dealt, nothing is turned up, no trump. */
    Rng rng;
    rng_seed(&rng, 5);
    for (int players = MIN_PLAYERS; players <= MAX_PLAYERS; players++) {
        round_deal(&r, players, rounds_per_game(players), 0, &rng);
        CHECK(r.turned_card == NO_CARD && r.trump == NO_SUIT && r.phase == PHASE_BIDDING);
    }
}

/* Random legal games must keep every invariant of the rules. */
static void test_random_rounds(void) {
    Rng rng;
    rng_seed(&rng, 42);
    int violations = 0;
    for (int game = 0; game < 20000; game++) {
        const int n = MIN_PLAYERS + rng_int(&rng, MAX_PLAYERS - MIN_PLAYERS + 1);
        const int size = 1 + rng_int(&rng, rounds_per_game(n));
        Round r;
        round_deal(&r, n, size, rng_int(&rng, n), &rng);
        CardSet dealt = 0;
        int total = 0;
        for (int p = 0; p < n; p++) {
            dealt |= r.hands[p];
            total += set_size(r.hands[p]);
        }
        violations += set_size(dealt) != n * size || total != n * size;
        violations += r.turned_card != NO_CARD && set_has(dealt, r.turned_card);
        if (r.phase == PHASE_CHOOSE_TRUMP) round_choose_trump(&r, rng_int(&rng, NUM_SUITS));
        while (r.phase == PHASE_BIDDING) round_bid(&r, rng_int(&rng, size + 1));
        while (r.phase == PHASE_PLAYING) {
            CardSet legal = round_legal_cards(&r);
            violations += legal == 0 || (legal & ~r.hands[r.to_act]) != 0;
            round_play(&r, rng_bit(&rng, legal));
            for (int p = 0; p < n; p++) /* known voids must be true */
                for (int s = 0; s < NUM_SUITS; s++)
                    violations += (r.known_void[p] >> s & 1) && (r.hands[p] & suit_cards(s));
        }
        int tricks = 0;
        for (int p = 0; p < n; p++) {
            tricks += r.tricks_won[p];
            violations += r.hands[p] != 0;
        }
        violations += tricks != size || r.played != dealt;
    }
    CHECK(violations == 0);
}

/* Fisher-Yates must give every card the same chance to land anywhere. */
static void test_shuffle_uniform(void) {
    Rng rng;
    rng_seed(&rng, 7);
    int first[DECK_SIZE] = {0}, turned[DECK_SIZE] = {0};
    const int deals = 60000;
    for (int i = 0; i < deals; i++) {
        Round r;
        round_deal(&r, 4, 1, 0, &rng);
        first[set_lowest(r.hands[0])]++;
        turned[r.turned_card]++;
    }
    int worst = 0; /* expected 1000 per card, standard deviation about 31 */
    for (int c = 0; c < DECK_SIZE; c++) {
        int d1 = abs(first[c] - deals / DECK_SIZE), d2 = abs(turned[c] - deals / DECK_SIZE);
        if (d1 > worst) worst = d1;
        if (d2 > worst) worst = d2;
    }
    CHECK(worst < 160);
}

/* Applies a suit permutation to a whole round. */
static CardSet permute_set(CardSet s, const int *perm) {
    CardSet out = s & (WIZARDS | JESTERS);
    for (int suit = 0; suit < NUM_SUITS; suit++)
        out |= ((s >> (NUM_RANKS * suit)) & 0x1FFF) << (NUM_RANKS * perm[suit]);
    return out;
}
static int permute_card(int c, const int *perm) {
    return (c == NO_CARD || !is_suit_card(c)) ? c : make_card(perm[card_suit(c)], card_rank(c));
}
static void permute_round(const Round *r, const int *perm, Round *out) {
    *out = *r;
    for (int p = 0; p < r->num_players; p++) {
        out->hands[p] = permute_set(r->hands[p], perm);
        out->known_void[p] = 0;
        for (int s = 0; s < NUM_SUITS; s++)
            if (r->known_void[p] >> s & 1) out->known_void[p] |= (uint8_t)(1u << perm[s]);
    }
    out->played = permute_set(r->played, perm);
    out->turned_card = permute_card(r->turned_card, perm);
    out->trump = r->trump == NO_SUIT ? NO_SUIT : perm[r->trump];
    for (int i = 0; i < r->trick_size; i++) out->trick[i] = permute_card(r->trick[i], perm);
}

static void test_features(void) {
    Rng rng;
    rng_seed(&rng, 11);
    static float x[PLAY_FEATURES], y[PLAY_FEATURES], b1[BID_FEATURES], b2[BID_FEATURES];
    int mismatches = 0, invariance_tested = 0, invariance_failed = 0;
    for (int game = 0; game < 3000; game++) {
        const int n = 4, size = 1 + rng_int(&rng, 15);
        Round r, view, pv;
        round_deal(&r, n, size, rng_int(&rng, n), &rng);
        if (r.phase == PHASE_CHOOSE_TRUMP) round_choose_trump(&r, rng_int(&rng, NUM_SUITS));
        int perm[NUM_SUITS] = {0, 1, 2, 3};
        for (int i = NUM_SUITS - 1; i > 0; i--) {
            int j = rng_int(&rng, i + 1), t = perm[i];
            perm[i] = perm[j];
            perm[j] = t;
        }
        while (r.phase == PHASE_BIDDING) {
            round_observe(&r, r.to_act, &view);
            encode_bid(&view, b1);
            permute_round(&view, perm, &pv);
            SuitMap m1;
            bid_suit_map(&view, &m1);
            CHECK(view.trump == NO_SUIT || m1.slot_of_suit[view.trump] == 0);
            /* Relabelling suits must not change the features (when no tie is broken by suit index). */
            int counts[NUM_SUITS], distinct = 1;
            for (int s = 0; s < NUM_SUITS; s++) counts[s] = set_size(view.hands[view.to_act] & suit_cards(s));
            for (int s = 0; s < NUM_SUITS; s++)
                for (int t = s + 1; t < NUM_SUITS; t++)
                    if (s != view.trump && t != view.trump && counts[s] == counts[t]) distinct = 0;
            if (distinct) {
                encode_bid(&pv, b2);
                invariance_tested++;
                invariance_failed += memcmp(b1, b2, sizeof b1) != 0;
            }
            round_bid(&r, rng_int(&rng, size + 1));
        }
        while (r.phase == PHASE_PLAYING) {
            round_observe(&r, r.to_act, &view);
            CHECK(view.hands[(r.to_act + 1) % n] == 0); /* the view hides other hands */
            SuitMap map;
            play_suit_map(&view, &map);
            const int lead = round_lead_suit(&view);
            if (view.trump != NO_SUIT) CHECK(map.slot_of_suit[view.trump] == 0);
            if (lead != NO_SUIT && lead != view.trump)
                CHECK(map.slot_of_suit[lead] == (view.trump == NO_SUIT ? 0 : 1));
            encode_play(&view, &map, x);
            /* The legal-action inputs must match the legal cards, and actions must map back to cards. */
            const CardSet legal = round_legal_cards(&view);
            const uint64_t actions = play_actions_of_cards(legal, &map);
            for (int a = 0; a < PLAY_ACTIONS; a++) mismatches += (x[180 + a] != 0.0f) != ((actions >> a) & 1);
            for (CardSet it = legal; it; it &= it - 1) {
                int card = set_lowest(it);
                int back = card_of_play_action(play_action_of_card(card, &map), &map, view.hands[view.to_act]);
                mismatches += is_suit_card(card) ? back != card : !(set_has(legal, back) && back / 4 == card / 4);
            }
            permute_round(&view, perm, &pv);
            int counts[NUM_SUITS], distinct = 1;
            for (int s = 0; s < NUM_SUITS; s++) counts[s] = set_size(view.hands[view.to_act] & suit_cards(s));
            for (int s = 0; s < NUM_SUITS; s++)
                for (int t = s + 1; t < NUM_SUITS; t++)
                    if (s != view.trump && t != view.trump && s != lead && t != lead && counts[s] == counts[t])
                        distinct = 0;
            if (distinct) {
                SuitMap pmap;
                play_suit_map(&pv, &pmap);
                encode_play(&pv, &pmap, y);
                invariance_tested++;
                invariance_failed += memcmp(x, y, sizeof x) != 0;
            }
            round_play(&r, rng_bit(&rng, legal));
        }
    }
    CHECK(mismatches == 0);
    CHECK(invariance_tested > 1000 && invariance_failed == 0);
}

static void test_agents(void) {
    Agent *random = random_agent_create(), *heuristic = heuristic_agent_create();
    EvalStats s = evaluate(heuristic, random, 4, 200, 3);
    printf("  heuristic vs 3 random: score %.1f vs %.1f, win rate %.1f%%, exact bids %.1f%% (random alone %.1f%%)\n",
           s.score, s.opponents, 100 * s.win, 100 * s.bid_exact, 100 * s.bid_exact_opp);
    CHECK(s.dup > 100.0 && s.win > 0.5);
    EvalStats self = evaluate(heuristic, heuristic, 4, 50, 3);
    CHECK(self.dup == 0.0); /* deterministic agent against itself on the same cards */
    agent_free(random);
    agent_free(heuristic);
}

int main(void) {
    test_deck();
    test_trick_winner();
    test_legal_moves();
    test_round_flow();
    test_random_rounds();
    test_shuffle_uniform();
    test_features();
    test_agents();
    printf("test_game: %d checks, %d failures\n", checks, failures);
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
