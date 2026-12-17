// Byte-level BPE tokenizer for GGUF "gpt2" models with the qwen2 pre-tokenizer.
#pragma once
#include "gguf.h"

typedef struct Tokenizer Tokenizer;

Tokenizer *tok_load(const GGUF *g);
// Encodes text; special tokens (control/user-defined) in the text are recognised when parse_special.
// Returns number of ids written (at most cap).
int tok_encode(const Tokenizer *t, const char *text, int parse_special, int *ids, int cap);
// Raw bytes of a token (not NUL-terminated); *len receives the length.
const char *tok_piece(const Tokenizer *t, int id, int *len);
int tok_n_vocab(const Tokenizer *t);
int tok_eos(const Tokenizer *t);
int tok_is_special(const Tokenizer *t, int id);
