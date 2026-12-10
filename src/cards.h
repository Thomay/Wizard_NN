#ifndef WIZARD_CARDS_H
#define WIZARD_CARDS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* The 60-card Wizard deck. A card is an integer id:
 *   0..51   suit cards: suit = id / 13, rank = id % 13 + 1 (1..13, 13 is highest)
 *   52..55  Wizards: beat every other card
 *   56..59  Jesters: lose to every other card
 * A set of cards (a hand, the cards already played...) is a 64-bit mask in
 * which bit `id` is set when the card belongs to the set. */

#define NUM_SUITS 4
#define NUM_RANKS 13
#define DECK_SIZE 60
#define FIRST_WIZARD 52
#define FIRST_JESTER 56
#define NO_CARD (-1)
#define NO_SUIT (-1)

typedef uint64_t CardSet;

#define WIZARDS ((CardSet)0xF << FIRST_WIZARD)
#define JESTERS ((CardSet)0xF << FIRST_JESTER)
#define FULL_DECK (((CardSet)1 << DECK_SIZE) - 1)

static inline bool is_wizard(int card) { return card >= FIRST_WIZARD && card < FIRST_JESTER; }
static inline bool is_jester(int card) { return card >= FIRST_JESTER; }
static inline bool is_suit_card(int card) { return card < FIRST_WIZARD; }
static inline int card_suit(int card) { return is_suit_card(card) ? card / NUM_RANKS : NO_SUIT; }
static inline int card_rank(int card) { return card % NUM_RANKS + 1; } /* suit cards only */
static inline int make_card(int suit, int rank) { return suit * NUM_RANKS + rank - 1; }

static inline CardSet card_bit(int card) { return (CardSet)1 << card; }
static inline CardSet suit_cards(int suit) { return (CardSet)0x1FFF << (NUM_RANKS * suit); }
static inline bool set_has(CardSet set, int card) { return (set >> card) & 1; }
static inline int set_size(CardSet set) { return __builtin_popcountll(set); }
static inline int set_lowest(CardSet set) { return __builtin_ctzll(set); } /* set must be non-empty */

/* Cards of the same suit as `card` with a higher rank (suit cards only). */
static inline CardSet higher_in_suit(int card) {
    return suit_cards(card_suit(card)) & ~((card_bit(card) << 1) - 1);
}

const char *suit_name(int suit);
/* Human-readable card name: "Red 7", "Wizard", "Jester". */
void card_name(int card, char *buf, size_t size);

#endif
