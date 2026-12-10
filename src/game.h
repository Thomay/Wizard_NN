#ifndef WIZARD_GAME_H
#define WIZARD_GAME_H

#include "cards.h"
#include "rng.h"

/* Official Wizard rules (Amigo / U.S. Games Systems), 3 to 6 players:
 *  - Round k deals k cards to each player; a game lasts 60 / num_players rounds.
 *    The deal passes to the left (clockwise) after each round.
 *  - The next card of the deck is turned up to set trump: a suit card makes its
 *    suit trump, a Jester means no trump, a Wizard lets the dealer choose the
 *    trump suit. In the last round every card is dealt, so there is no trump.
 *  - Starting left of the dealer, each player announces how many tricks they
 *    will win (0..k). Bids are public and may sum to any total.
 *  - The player left of the dealer leads the first trick, the winner of a trick
 *    leads the next one. Players must follow the led suit when they can, but a
 *    Wizard or a Jester may always be played. If a Wizard is led, nobody has to
 *    follow. If a Jester is led, the first non-Jester card sets the suit (or
 *    frees the trick if it is a Wizard).
 *  - A trick is won by the first Wizard, else by the highest trump, else by the
 *    highest card of the led suit; if only Jesters were played, the first wins.
 *  - An exact bid scores 20 points plus 10 per trick won; a wrong bid loses
 *    10 points per trick of difference. */

#define MIN_PLAYERS 3
#define MAX_PLAYERS 6
#define MAX_ROUND_SIZE (DECK_SIZE / MIN_PLAYERS) /* 20 cards each with 3 players */
#define NO_BID (-1)
#define NO_PLAYER (-1)

typedef enum { PHASE_CHOOSE_TRUMP, PHASE_BIDDING, PHASE_PLAYING, PHASE_OVER } Phase;

/* State of one round (one deal). Everything but the hands of the other players
 * is public: round_observe() builds the view of a given player. */
typedef struct {
    int num_players;
    int round_size; /* cards dealt to each player */
    int dealer;
    Phase phase;
    int to_act; /* player whose decision is expected, NO_PLAYER when over */

    CardSet hands[MAX_PLAYERS];
    int turned_card; /* card turned up to set trump, NO_CARD in the last round */
    int trump;       /* trump suit, or NO_SUIT */

    int bids[MAX_PLAYERS]; /* NO_BID until the player has bid */
    int tricks_won[MAX_PLAYERS];
    int tricks_played;               /* completed tricks */
    CardSet played;                  /* cards of the completed tricks */
    uint8_t known_void[MAX_PLAYERS]; /* bit s: the player showed they hold no card of suit s */

    int leader;             /* player who led the current trick */
    int trick_size;         /* cards played so far in the current trick */
    int trick[MAX_PLAYERS]; /* trick[i] was played by (leader + i) % num_players */

    int last_trick[MAX_PLAYERS]; /* previous completed trick, for display */
    int last_leader;
    int last_winner;
} Round;

int rounds_per_game(int num_players);

/* Shuffles a full deck, deals `round_size` cards to each player and turns up
 * the trump card. */
void round_deal(Round *r, int num_players, int round_size, int dealer, Rng *rng);
/* Starts a round from given hands and turned-up card (NO_CARD if none). */
void round_start(Round *r, int num_players, int round_size, int dealer, const CardSet *hands,
                 int turned_card);

/* Decisions, each made by r->to_act in the matching phase. */
void round_choose_trump(Round *r, int suit);
void round_bid(Round *r, int bid);
void round_play(Round *r, int card);

/* Cards that r->to_act may legally play. */
CardSet round_legal_cards(const Round *r);
/* Suit that must be followed in the current trick, or NO_SUIT. */
int round_lead_suit(const Round *r);
/* Position in r->trick of the card currently winning the trick (trick_size > 0). */
int round_winning_pos(const Round *r);

/* True if `card`, played after `best` (the card currently winning a trick), takes the lead. */
bool card_beats(int card, int best, int trump);
/* Position of the winning card among `count` cards listed in play order. */
int trick_winner(const int *cards, int count, int trump);

int bid_score(int bid, int tricks);
int round_score(const Round *r, int player);

/* Copy of the round as seen by `player`: the other hands are emptied. */
void round_observe(const Round *r, int player, Round *view);

/* Cards whose owner is unknown to r->to_act: not in their hand, not played,
 * not on the table and not turned up. */
CardSet round_unseen_cards(const Round *r);
/* Would `card` be winning the current trick if r->to_act played it now? */
bool round_card_wins_now(const Round *r, int card);
/* Is `card` sure to win the current trick whatever the remaining players do,
 * given the cards still unseen by r->to_act? */
bool round_card_sure_win(const Round *r, int card, CardSet unseen);

#endif
