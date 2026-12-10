#include "game.h"

#include <assert.h>
#include <stdlib.h>
#include <string.h>

int rounds_per_game(int num_players) { return DECK_SIZE / num_players; }

int bid_score(int bid, int tricks) { return bid == tricks ? 20 + 10 * tricks : -10 * abs(tricks - bid); }

int round_score(const Round *r, int player) { return bid_score(r->bids[player], r->tricks_won[player]); }

void round_start(Round *r, int num_players, int round_size, int dealer, const CardSet *hands,
                 int turned_card) {
    assert(num_players >= MIN_PLAYERS && num_players <= MAX_PLAYERS);
    assert(round_size >= 1 && round_size * num_players <= DECK_SIZE);
    assert(dealer >= 0 && dealer < num_players);
    memset(r, 0, sizeof *r);
    r->num_players = num_players;
    r->round_size = round_size;
    r->dealer = dealer;
    for (int p = 0; p < num_players; p++) {
        assert(set_size(hands[p]) == round_size);
        r->hands[p] = hands[p];
        r->bids[p] = NO_BID;
    }
    for (int i = 0; i < MAX_PLAYERS; i++) r->trick[i] = r->last_trick[i] = NO_CARD;
    r->last_leader = r->last_winner = NO_PLAYER;
    r->leader = (dealer + 1) % num_players;

    r->turned_card = turned_card;
    r->trump = NO_SUIT;
    if (turned_card != NO_CARD && is_wizard(turned_card)) {
        r->phase = PHASE_CHOOSE_TRUMP; /* the dealer picks the trump suit */
        r->to_act = dealer;
        return;
    }
    if (turned_card != NO_CARD && is_suit_card(turned_card)) r->trump = card_suit(turned_card);
    r->phase = PHASE_BIDDING;
    r->to_act = (dealer + 1) % num_players;
}

void round_deal(Round *r, int num_players, int round_size, int dealer, Rng *rng) {
    int deck[DECK_SIZE];
    for (int i = 0; i < DECK_SIZE; i++) deck[i] = i;
    for (int i = DECK_SIZE - 1; i > 0; i--) { /* Fisher-Yates shuffle */
        int j = rng_int(rng, i + 1);
        int tmp = deck[i];
        deck[i] = deck[j];
        deck[j] = tmp;
    }
    CardSet hands[MAX_PLAYERS] = {0};
    int next = 0;
    for (int p = 0; p < num_players; p++)
        for (int k = 0; k < round_size; k++) hands[p] |= card_bit(deck[next++]);
    int turned = next < DECK_SIZE ? deck[next] : NO_CARD;
    round_start(r, num_players, round_size, dealer, hands, turned);
}

void round_choose_trump(Round *r, int suit) {
    assert(r->phase == PHASE_CHOOSE_TRUMP && suit >= 0 && suit < NUM_SUITS);
    r->trump = suit;
    r->phase = PHASE_BIDDING;
    r->to_act = (r->dealer + 1) % r->num_players;
}

void round_bid(Round *r, int bid) {
    assert(r->phase == PHASE_BIDDING && bid >= 0 && bid <= r->round_size);
    r->bids[r->to_act] = bid;
    r->to_act = (r->to_act + 1) % r->num_players;
    if (r->to_act == (r->dealer + 1) % r->num_players) { /* the dealer has bid last */
        r->phase = PHASE_PLAYING;
        r->to_act = r->leader;
    }
}

int round_lead_suit(const Round *r) {
    for (int i = 0; i < r->trick_size; i++) {
        int card = r->trick[i];
        if (is_jester(card)) continue; /* a Jester never sets the suit */
        return is_wizard(card) ? NO_SUIT : card_suit(card);
    }
    return NO_SUIT;
}

CardSet round_legal_cards(const Round *r) {
    CardSet hand = r->hands[r->to_act];
    int lead = round_lead_suit(r);
    if (lead == NO_SUIT) return hand;
    CardSet follow = hand & suit_cards(lead);
    if (!follow) return hand;                      /* void in the led suit: anything goes */
    return follow | (hand & (WIZARDS | JESTERS)); /* Wizards and Jesters are always allowed */
}

bool card_beats(int card, int best, int trump) {
    if (is_wizard(best)) return false; /* the first Wizard wins */
    if (is_wizard(card)) return true;
    if (is_jester(card)) return false;
    if (is_jester(best)) return true; /* only Jesters so far */
    if (card_suit(card) == card_suit(best)) return card_rank(card) > card_rank(best);
    return card_suit(card) == trump; /* `best` is not trump here, so a trump takes over */
}

int trick_winner(const int *cards, int count, int trump) {
    int best = 0;
    for (int i = 1; i < count; i++)
        if (card_beats(cards[i], cards[best], trump)) best = i;
    return best;
}

int round_winning_pos(const Round *r) {
    assert(r->trick_size > 0);
    return trick_winner(r->trick, r->trick_size, r->trump);
}

void round_play(Round *r, int card) {
    assert(r->phase == PHASE_PLAYING);
    assert(set_has(round_legal_cards(r), card));
    int player = r->to_act;
    int lead = round_lead_suit(r);
    if (lead != NO_SUIT && is_suit_card(card) && card_suit(card) != lead)
        r->known_void[player] |= (uint8_t)(1u << lead); /* public information from now on */
    r->hands[player] &= ~card_bit(card);
    r->trick[r->trick_size++] = card;
    if (r->trick_size < r->num_players) {
        r->to_act = (player + 1) % r->num_players;
        return;
    }

    /* Trick complete: the winner takes it and leads the next one. */
    int winner = (r->leader + trick_winner(r->trick, r->trick_size, r->trump)) % r->num_players;
    r->tricks_won[winner]++;
    r->tricks_played++;
    for (int i = 0; i < r->trick_size; i++) {
        r->played |= card_bit(r->trick[i]);
        r->last_trick[i] = r->trick[i];
        r->trick[i] = NO_CARD;
    }
    r->last_leader = r->leader;
    r->last_winner = winner;
    r->trick_size = 0;
    r->leader = winner;
    if (r->tricks_played == r->round_size) {
        r->phase = PHASE_OVER;
        r->to_act = NO_PLAYER;
    } else {
        r->to_act = winner;
    }
}

void round_observe(const Round *r, int player, Round *view) {
    *view = *r;
    for (int p = 0; p < r->num_players; p++)
        if (p != player) view->hands[p] = 0;
}

CardSet round_unseen_cards(const Round *r) {
    CardSet known = r->hands[r->to_act] | r->played;
    for (int i = 0; i < r->trick_size; i++) known |= card_bit(r->trick[i]);
    if (r->turned_card != NO_CARD) known |= card_bit(r->turned_card);
    return FULL_DECK & ~known;
}

bool round_card_wins_now(const Round *r, int card) {
    if (r->trick_size == 0) return true;
    return card_beats(card, r->trick[round_winning_pos(r)], r->trump);
}

bool round_card_sure_win(const Round *r, int card, CardSet unseen) {
    if (!round_card_wins_now(r, card)) return false;
    if (r->trick_size == r->num_players - 1) return true; /* nobody plays after */
    if (is_wizard(card)) return true;                       /* first Wizard of the trick */
    if (is_jester(card)) return false;
    if (unseen & WIZARDS) return false;
    if (unseen & higher_in_suit(card)) return false;
    int suit = card_suit(card);
    if (r->trump != NO_SUIT && suit != r->trump && (unseen & suit_cards(r->trump))) return false;
    return true;
}
