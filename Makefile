CC      ?= gcc
CFLAGS  ?= -O3 -march=native -ffp-contract=off -fopenmp -Wall
LDLIBS  ?= -lm

xp_fgt: src/xp_fgt_63d.c
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

.PHONY: smoke run clean

smoke: xp_fgt
	./xp_fgt smoke

run: xp_fgt
	./xp_fgt

clean:
	rm -f xp_fgt xp_fgt.exe
