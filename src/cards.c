#include "cards.h"

#include <stdio.h>

static const char *const SUIT_NAMES[NUM_SUITS] = {"Red", "Blue", "Green", "Yellow"};

const char *suit_name(int suit) { return suit == NO_SUIT ? "none" : SUIT_NAMES[suit]; }

void card_name(int card, char *buf, size_t size) {
    if (card == NO_CARD)
        snprintf(buf, size, "-");
    else if (is_wizard(card))
        snprintf(buf, size, "Wizard");
    else if (is_jester(card))
        snprintf(buf, size, "Jester");
    else
        snprintf(buf, size, "%s %d", SUIT_NAMES[card_suit(card)], card_rank(card));
}
