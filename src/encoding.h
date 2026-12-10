#ifndef WIZARD_ENCODING_H
#define WIZARD_ENCODING_H

#include "game.h"

/* Network inputs (features) and outputs (actions), computed from what the
 * acting player can see (a view built by round_observe()).
 *
 * Suits only differ by their role in the current round, so suits are mapped
 * to canonical "slots": slot 0 is the trump suit, the next slot is the led
 * suit (when there is one and it is not trump), and the remaining suits follow,
 * the one with the most cards in the player's hand first. The network then
 * learns "a high trump wins" once instead of once per suit.
 *
 * A set of cards is encoded on 60 inputs: 52 bits for the suit cards (slot-major,
 * then rank) and two 4-input thermometers counting Wizards and Jesters, which
 * are interchangeable within their kind. */

#define CARDSET_FEATURES 60

#define BID_FEATURES 117
#define BID_ACTIONS (MAX_ROUND_SIZE + 1) /* bids 0..20 */

#define PLAY_FEATURES 426
#define PLAY_ACTIONS 54 /* 4 suit slots x 13 ranks, then Wizard and Jester */
#define ACTION_WIZARD 52
#define ACTION_JESTER 53

typedef struct {
    int slot_of_suit[NUM_SUITS];
    int suit_of_slot[NUM_SUITS];
} SuitMap;

void bid_suit_map(const Round *view, SuitMap *map);
void play_suit_map(const Round *view, SuitMap *map);

/* Inputs for the bidding / card-play networks, for player view->to_act. */
void encode_bid(const Round *view, float *x);
void encode_play(const Round *view, const SuitMap *map, float *x);

/* Card <-> action conversions for the card-play network. */
int play_action_of_card(int card, const SuitMap *map);
int card_of_play_action(int action, const SuitMap *map, CardSet hand);
/* Mask with bit `a` set for every action `a` matching a card of `cards`. */
uint64_t play_actions_of_cards(CardSet cards, const SuitMap *map);

#endif
