# Wizard card game AI.  `make` builds everything into bin/, `make test` runs the tests.
CC     ?= gcc
CFLAGS ?= -O3 -march=native
override CFLAGS += -std=gnu11 -Wall -Wextra -Wshadow -fopenmp -Isrc
LDLIBS  = -lm

CORE    = cards game nn encoding agents arena
CORE_O  = $(CORE:%=build/%.o)
HEADERS = $(wildcard src/*.h)
PROGS   = bin/train bin/evaluate bin/play bin/analyze
TESTS   = bin/test_game bin/test_nn

all: $(PROGS) $(TESTS)

bin/train: build/train.o $(CORE_O) | bin
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
bin/evaluate: build/evaluate.o $(CORE_O) | bin
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
bin/play: build/play.o $(CORE_O) | bin
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
bin/analyze: build/analyze.o $(CORE_O) | bin
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
bin/test_game: build/test_game.o $(CORE_O) | bin
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)
bin/test_nn: build/test_nn.o $(CORE_O) | bin
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

build/%.o: src/%.c $(HEADERS) | build
	$(CC) $(CFLAGS) -c -o $@ $<
build/%.o: tests/%.c $(HEADERS) | build
	$(CC) $(CFLAGS) -c -o $@ $<

bin build:
	mkdir -p $@

test: $(TESTS)
	./bin/test_game
	./bin/test_nn

clean:
	rm -rf bin build

.PHONY: all test clean
