// Tokenizer test. stdin: repeated records "<nbytes>\n<text bytes><nids> <id> <id> ...\n" (from tests/tok_cases.py).
// Checks exact ids against llama.cpp's tokenizer, and decode(encode(text)) == text for every record.
#include "../src/gguf.h"
#include "../src/tokenizer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    GGUF g; if (gguf_open(&g, argv[1])) return 2;
    Tokenizer *t = tok_load(&g); if (!t) return 2;
    int fails = 0, cases = 0, nb;
    static int ref[1 << 16], got[1 << 16];
    while (scanf("%d", &nb) == 1) {
        getchar();
        char *text = malloc(nb + 1); if (fread(text, 1, nb, stdin) != (size_t)nb) return 2; text[nb] = 0;
        int nref; if (scanf("%d", &nref) != 1) return 2;
        for (int i = 0; i < nref; i++) scanf("%d", &ref[i]);
        int n = tok_encode(t, text, 1, got, 1 << 16);
        int ok = n == nref || nref < 0;
        for (int i = 0; ok && nref >= 0 && i < n; i++) ok = got[i] == ref[i];
        // round trip
        char *dec = malloc(nb * 4 + 16); int o = 0;
        for (int i = 0; i < n; i++) { int l; const char *p = tok_piece(t, got[i], &l); memcpy(dec + o, p, l); o += l; }
        int rt = o == nb && !memcmp(dec, text, nb);
        cases++;
        if (!ok || !rt) {
            fails++;
            printf("FAIL case %d (ids %s, roundtrip %s): %.60s\n  got:", cases, ok ? "ok" : "MISMATCH", rt ? "ok" : "BROKEN", text);
            for (int i = 0; i < n && i < 40; i++) printf(" %d", got[i]);
            printf("\n  ref:"); for (int i = 0; i < nref && i < 40; i++) printf(" %d", ref[i]); printf("\n");
        }
        free(text); free(dec);
    }
    printf("%d/%d tokenizer cases pass\n", cases - fails, cases);
    return fails != 0;
}
