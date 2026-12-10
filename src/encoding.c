#include "encoding.h"

#include <assert.h>
#include <string.h>

/* Slot order: `first` (if any), then `second` (if any and different), then the
 * remaining suits by decreasing number of cards in `hand`, ties by suit index. */
static void make_suit_map(int first, int second, CardSet hand, SuitMap *map) {
    bool used[NUM_SUITS] = {false};
    int slot = 0;
    if (first != NO_SUIT) {
        map->suit_of_slot[slot++] = first;
        used[first] = true;
    }
    if (second != NO_SUIT && !used[second]) {
        map->suit_of_slot[slot++] = second;
        used[second] = true;
    }
    while (slot < NUM_SUITS) {
        int best = NO_SUIT, best_count = -1;
        for (int s = 0; s < NUM_SUITS; s++) {
            int count = set_size(hand & suit_cards(s));
            if (!used[s] && count > best_count) {
                best = s;
                best_count = count;
            }
        }
        map->suit_of_slot[slot++] = best;
        used[best] = true;
    }
    for (int k = 0; k < NUM_SUITS; k++) map->slot_of_suit[map->suit_of_slot[k]] = k;
}

void bid_suit_map(const Round *view, SuitMap *map) {
    make_suit_map(view->trump, NO_SUIT, view->hands[view->to_act], map);
}

void play_suit_map(const Round *view, SuitMap *map) {
    make_suit_map(view->trump, round_lead_suit(view), view->hands[view->to_act], map);
}

int play_action_of_card(int card, const SuitMap *map) {
    if (is_wizard(card)) return ACTION_WIZARD;
    if (is_jester(card)) return ACTION_JESTER;
    return NUM_RANKS * map->slot_of_suit[card_suit(card)] + card_rank(card) - 1;
}

int card_of_play_action(int action, const SuitMap *map, CardSet hand) {
    if (action == ACTION_WIZARD) return set_lowest(hand & WIZARDS);
    if (action == ACTION_JESTER) return set_lowest(hand & JESTERS);
    return make_card(map->suit_of_slot[action / NUM_RANKS], action % NUM_RANKS + 1);
}

uint64_t play_actions_of_cards(CardSet cards, const SuitMap *map) {
    uint64_t actions = 0;
    for (int s = 0; s < NUM_SUITS; s++) {
        uint64_t ranks = (cards >> (NUM_RANKS * s)) & 0x1FFF;
        actions |= ranks << (NUM_RANKS * map->slot_of_suit[s]);
    }
    if (cards & WIZARDS) actions |= (uint64_t)1 << ACTION_WIZARD;
    if (cards & JESTERS) actions |= (uint64_t)1 << ACTION_JESTER;
    return actions;
}

/* Writes the 60-input encoding of a card set (x must be zeroed). */
static void encode_cards(CardSet set, const SuitMap *map, float *x) {
    for (int s = 0; s < NUM_SUITS; s++) {
        unsigned ranks = (unsigned)((set >> (NUM_RANKS * s)) & 0x1FFF);
        float *row = x + NUM_RANKS * map->slot_of_suit[s];
        for (; ranks; ranks &= ranks - 1) row[__builtin_ctz(ranks)] = 1.0f;
    }
    int wizards = set_size(set & WIZARDS), jesters = set_size(set & JESTERS);
    for (int i = 0; i < wizards; i++) x[52 + i] = 1.0f;
    for (int i = 0; i < jesters; i++) x[56 + i] = 1.0f;
}

static void encode_actions(uint64_t actions, float *x) {
    for (; actions; actions &= actions - 1) x[__builtin_ctzll(actions)] = 1.0f;
}

void encode_bid(const Round *view, float *x) {
    memset(x, 0, sizeof(float) * BID_FEATURES);
    const int n = view->num_players, me = view->to_act;
    const float size = (float)view->round_size;
    SuitMap map;
    bid_suit_map(view, &map);
    float *f = x;

    encode_cards(view->hands[me], &map, f);
    f += CARDSET_FEATURES;

    /* How trump was decided, and the turned-up card (it is out of play). */
    const int turned = view->turned_card;
    f[0] = view->trump != NO_SUIT;
    f[1] = turned != NO_CARD && is_wizard(turned); /* the dealer chose trump */
    f[2] = turned != NO_CARD && is_jester(turned);
    f[3] = turned == NO_CARD; /* last round */
    f += 4;
    if (turned != NO_CARD && is_suit_card(turned)) f[card_rank(turned) - 1] = 1.0f;
    f += NUM_RANKS;

    f[view->round_size - 1] = 1.0f;
    f += MAX_ROUND_SIZE;

    const int position = (me - view->dealer - 1 + 2 * n) % n; /* 0 = first bidder, n-1 = dealer */
    f[position] = 1.0f;
    f += MAX_PLAYERS;

    /* Bids already announced, by seat relative to me (1 = next player clockwise). */
    int bid_sum = 0;
    for (int k = 1; k < MAX_PLAYERS; k++, f += 2) {
        if (k >= n) continue;
        int bid = view->bids[(me + k) % n];
        if (bid == NO_BID) continue;
        f[0] = 1.0f;
        f[1] = bid / size;
        bid_sum += bid;
    }
    f[0] = bid_sum / size;
    f[1] = (float)(n - 1 - position) / MAX_PLAYERS; /* players bidding after me */
    f[2] = (float)n / MAX_PLAYERS;
    f[3] = size / MAX_ROUND_SIZE;
    f += 4;
    assert(f - x == BID_FEATURES);
}

void encode_play(const Round *view, const SuitMap *map, float *x) {
    memset(x, 0, sizeof(float) * PLAY_FEATURES);
    const int n = view->num_players, me = view->to_act;
    const float size = (float)view->round_size;
    const CardSet hand = view->hands[me];
    CardSet out_of_play = view->played, on_table = 0;
    if (view->turned_card != NO_CARD) out_of_play |= card_bit(view->turned_card);
    for (int i = 0; i < view->trick_size; i++) on_table |= card_bit(view->trick[i]);
    float *f = x;

    /* Card sets: my hand, cards gone (played or turned up), cards in the current trick. */
    encode_cards(hand, map, f);
    f += CARDSET_FEATURES;
    encode_cards(out_of_play, map, f);
    f += CARDSET_FEATURES;
    encode_cards(on_table, map, f);
    f += CARDSET_FEATURES;

    /* Per action: legal, would currently win the trick, would surely win it. */
    const CardSet legal = round_legal_cards(view), unseen = round_unseen_cards(view);
    CardSet wins = 0, sure = 0;
    for (CardSet it = legal; it; it &= it - 1) {
        int card = set_lowest(it);
        if (round_card_wins_now(view, card)) wins |= card_bit(card);
        if (round_card_sure_win(view, card, unseen)) sure |= card_bit(card);
    }
    encode_actions(play_actions_of_cards(legal, map), f);
    f += PLAY_ACTIONS;
    encode_actions(play_actions_of_cards(wins, map), f);
    f += PLAY_ACTIONS;
    encode_actions(play_actions_of_cards(sure, map), f);
    f += PLAY_ACTIONS;

    /* Trick context: my position, who is winning it (relative seat, 0 = empty trick). */
    f[view->trick_size] = 1.0f;
    f += MAX_PLAYERS;
    if (view->trick_size > 0) {
        int winner = (view->leader + round_winning_pos(view)) % n;
        f[(winner - me + n) % n] = 1.0f;
    } else {
        f[0] = 1.0f;
    }
    f += MAX_PLAYERS;
    const int lead = round_lead_suit(view);
    f[0] = view->trump != NO_SUIT;
    f[1] = lead != NO_SUIT;
    f[2] = lead != NO_SUIT && lead == view->trump;
    f[3] = (on_table & WIZARDS) != 0;
    f[4] = view->trick_size > 0 && (on_table & ~JESTERS) == 0; /* only Jesters so far */
    f += 5;

    /* Bids and tricks by relative seat (0 = me, 1 = next player clockwise...). */
    const int after_me = n - 1 - view->trick_size; /* players still to play this trick */
    for (int k = 0; k < MAX_PLAYERS; k++, f += 7) {
        if (k >= n) continue;
        int p = (me + k) % n;
        int bid = view->bids[p], won = view->tricks_won[p];
        f[0] = 1.0f; /* seat in use */
        f[1] = bid / size;
        f[2] = won / size;
        f[3] = (bid - won) / size;
        f[4] = won == bid;
        f[5] = won > bid;
        f[6] = k >= 1 && k <= after_me;
    }

    /* Suits each opponent has shown to be out of. */
    for (int k = 1; k < MAX_PLAYERS; k++, f += NUM_SUITS) {
        if (k >= n) continue;
        unsigned voids = view->known_void[(me + k) % n];
        for (int s = 0; s < NUM_SUITS; s++)
            if (voids >> s & 1) f[map->slot_of_suit[s]] = 1.0f;
    }

    /* Round progress. */
    const int in_hand = set_size(hand);
    f[0] = size / MAX_ROUND_SIZE;
    f[1] = (float)in_hand / MAX_ROUND_SIZE;
    f[2] = view->tricks_played / size;
    const float need = (float)(view->bids[me] - view->tricks_won[me]) / in_hand; /* needed per trick left */
    f[3] = need > 1.0f ? 1.0f : need < -1.0f ? -1.0f : need;
    f[4] = (float)n / MAX_PLAYERS;
    f += 5;
    assert(f - x == PLAY_FEATURES);
}
