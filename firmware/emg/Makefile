# PC build of the EMG pipeline, to test it against Python.
#   .venv/bin/python -m ml.export_lda     (from the project root: writes emg_model.h + test vectors)
#   make -C firmware/emg test
CC ?= gcc
CFLAGS ?= -std=c99 -O2 -Wall -Wextra -Wno-unused-const-variable

test: tests/test_emg
	./tests/test_emg

tests/test_emg: tests/test_emg.c emg_classifier.c emg_classifier.h emg_model.h
	$(CC) $(CFLAGS) -o $@ tests/test_emg.c emg_classifier.c -lm

clean:
	rm -f tests/test_emg

.PHONY: test clean
