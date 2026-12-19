// qe --listen [HOST:]PORT: an Ollama-compatible HTTP API (POST /api/chat, POST /api/generate, GET /api/tags,
// GET /api/version) on one single-stream engine, one request at a time. Each request renders its conversation in
// Qwen3's chat template (non-thinking), keeps the longest token prefix the KV cache already holds (as --chat does) and
// prefills only the rest; replies stream as NDJSON (chunked) unless "stream": false. Options follow Ollama's defaults
// (temperature 0.8, top_k 40, top_p 0.9, min_p 0, repeat_penalty 1.1 over repeat_last_n 64, seed random, num_predict
// -1 = until EOS or the context is full); temperature 0 is greedy. Not supported: tools, images, "think": true,
// "format", stop strings, "context" and num_ctx (the context is --ctx, default 8,192).
#include "engine.h"
#include <arpa/inet.h>
#include <errno.h>
#include <math.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

// ---- JSON: a parsed value tree (strings decoded to UTF-8, NUL-terminated) ----
typedef struct J { int t; double n; char *s; struct J *kid, *next; char *key; } J;   // t: 0 null 1 bool 2 num 3 str 4 arr 5 obj
static const char *jp;
static void jws(void) { while (*jp == ' ' || *jp == '\t' || *jp == '\n' || *jp == '\r') jp++; }
static void jfree(J *v) { while (v) { J *n = v->next; jfree(v->kid); free(v->s); free(v->key); free(v); v = n; } }
static int hex4(const char *p) {
    int v = 0;
    for (int i = 0; i < 4; i++) {
        int c = p[i], d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
        if (d < 0) return -1;
        v = v * 16 + d;
    }
    return v;
}
static char *jstring(void) {   // at the opening quote
    size_t cap = 64, n = 0; char *o = malloc(cap);
    for (jp++;; jp++) {
        if (n + 8 > cap) o = realloc(o, cap *= 2);
        unsigned char c = (unsigned char)*jp;
        if (!c || c < 0x20) { free(o); return NULL; }
        if (c == '"') { jp++; o[n] = 0; return o; }
        if (c != '\\') { o[n++] = c; continue; }
        c = *++jp;
        if (c == 'u') {
            int u = hex4(jp + 1); if (u < 0) { free(o); return NULL; }
            jp += 4;
            if (u >= 0xD800 && u < 0xDC00 && jp[1] == '\\' && jp[2] == 'u') {   // surrogate pair
                int l = hex4(jp + 3);
                if (l >= 0xDC00 && l < 0xE000) { u = 0x10000 + ((u - 0xD800) << 10) + (l - 0xDC00); jp += 6; }
            }
            if (u < 0x80) o[n++] = u;
            else if (u < 0x800) o[n++] = 0xC0 | u >> 6, o[n++] = 0x80 | (u & 63);
            else if (u < 0x10000) o[n++] = 0xE0 | u >> 12, o[n++] = 0x80 | (u >> 6 & 63), o[n++] = 0x80 | (u & 63);
            else o[n++] = 0xF0 | u >> 18, o[n++] = 0x80 | (u >> 12 & 63), o[n++] = 0x80 | (u >> 6 & 63), o[n++] = 0x80 | (u & 63);
            continue;
        }
        const char *esc = "\"\\/bfnrt", *val = "\"\\/\b\f\n\r\t", *q = c ? strchr(esc, c) : NULL;
        if (!q) { free(o); return NULL; }
        o[n++] = val[q - esc];
    }
}
static J *jvalue(int depth) {
    jws();
    if (depth > 64) return NULL;
    J *v = calloc(1, sizeof *v);
    if (*jp == '{' || *jp == '[') {
        int obj = *jp++ == '{'; v->t = obj ? 5 : 4; J **tail = &v->kid;
        jws();
        if (*jp == (obj ? '}' : ']')) { jp++; return v; }
        for (;;) {
            char *key = NULL;
            if (obj) {
                jws(); if (*jp != '"' || !(key = jstring())) goto bad;
                jws(); if (*jp++ != ':') { free(key); goto bad; }
            }
            J *k = jvalue(depth + 1); if (!k) { free(key); goto bad; }
            k->key = key; *tail = k; tail = &k->next;
            jws();
            if (*jp == ',') { jp++; continue; }
            if (*jp++ == (obj ? '}' : ']')) return v;
            goto bad;
        }
    }
    if (*jp == '"') { v->t = 3; if (!(v->s = jstring())) goto bad; return v; }
    if (!strncmp(jp, "true", 4) || !strncmp(jp, "false", 5)) { v->t = 1; v->n = *jp == 't'; jp += *jp == 't' ? 4 : 5; return v; }
    if (!strncmp(jp, "null", 4)) { jp += 4; return v; }
    char *e; v->n = strtod(jp, &e);
    if (e == jp) goto bad;
    v->t = 2; jp = e; return v;
bad:
    jfree(v); return NULL;
}
static J *jparse(const char *s) {
    jp = s; J *v = jvalue(0);
    if (v) { jws(); if (*jp) { jfree(v); v = NULL; } }
    return v;
}
static J *jget(const J *o, const char *k) {
    if (!o || o->t != 5) return NULL;
    for (J *c = o->kid; c; c = c->next) if (!strcmp(c->key, k)) return c;
    return NULL;
}
static const char *jstr(const J *o, const char *k) { J *v = jget(o, k); return v && v->t == 3 ? v->s : NULL; }
static double jnum(const J *o, const char *k, double def) { J *v = jget(o, k); return v && v->t == 2 ? v->n : def; }
static int jbool(const J *o, const char *k, int def) { J *v = jget(o, k); return v && v->t == 1 ? (int)v->n : def; }

// ---- growable byte buffer ----
typedef struct { char *p; size_t n, cap; } Buf;
static void bput(Buf *b, const char *s, size_t l) {
    if (b->n + l + 1 > b->cap) { b->cap = 2 * (b->n + l + 1) + 256; b->p = realloc(b->p, b->cap); }
    memcpy(b->p + b->n, s, l); b->n += l; b->p[b->n] = 0;
}
static void bstr(Buf *b, const char *s) { bput(b, s, strlen(s)); }
static void bfmt(Buf *b, const char *f, ...) __attribute__((format(printf, 2, 3)));
static void bfmt(Buf *b, const char *f, ...) {
    char t[512]; va_list a; va_start(a, f); int l = vsnprintf(t, sizeof t, f, a); va_end(a);
    bput(b, t, l < (int)sizeof t ? (size_t)l : sizeof t - 1);
}
static void bjson(Buf *b, const char *s, size_t l) {   // a JSON string literal (s is UTF-8)
    bput(b, "\"", 1);
    for (size_t i = 0; i < l; i++) {
        unsigned char c = s[i];
        if (c == '"' || c == '\\') { char e[2] = {'\\', c}; bput(b, e, 2); }
        else if (c == '\n') bput(b, "\\n", 2);
        else if (c == '\r') bput(b, "\\r", 2);
        else if (c == '\t') bput(b, "\\t", 2);
        else if (c < 0x20) bfmt(b, "\\u%04x", c);
        else bput(b, (const char *)&c, 1);
    }
    bput(b, "\"", 1);
}
// length of the longest prefix of s[0..l) that does not end inside a UTF-8 sequence
static size_t utf8_whole(const char *s, size_t l) {
    size_t i = l, k = 0;
    while (i > 0 && k < 4 && ((unsigned char)s[i - 1] & 0xC0) == 0x80) i--, k++;
    if (i == 0) return l;
    unsigned char c = s[i - 1]; size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
    return need == k + 1 || need == 1 ? l : i - 1;
}

// ---- HTTP ----
static int wall(int fd, const char *p, size_t l) {
    while (l) { ssize_t w = send(fd, p, l, MSG_NOSIGNAL); if (w <= 0) { if (w < 0 && errno == EINTR) continue; return -1; } p += w; l -= w; }
    return 0;
}
static void reply(int fd, int code, const char *type, const char *body) {
    Buf b = {0};
    bfmt(&b, "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n", code,
         code == 200 ? "OK" : code == 400 ? "Bad Request" : code == 404 ? "Not Found" : "Error", type, strlen(body));
    bstr(&b, body); wall(fd, b.p, b.n); free(b.p);
}
static void reply_error(int fd, int code, const char *msg) {
    Buf b = {0}; bstr(&b, "{\"error\":"); bjson(&b, msg, strlen(msg)); bstr(&b, "}");
    reply(fd, code, "application/json", b.p); free(b.p);
}
static int chunk(int fd, const char *p, size_t l) {   // one chunk of a chunked response
    char h[32]; int hl = snprintf(h, sizeof h, "%zx\r\n", l);
    return wall(fd, h, hl) || wall(fd, p, l) || wall(fd, "\r\n", 2);
}

// ---- generation state (one engine, one request at a time) ----
static struct {
    Engine *e; int ctx, *p, *kv, nkv, *out; const char *model;
    int fd, stream, failed; Buf text, pend; size_t sent;   // streaming: text so far, bytes sent
} S;
static void now_iso(char *t, size_t n) {
    struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts); struct tm tm; gmtime_r(&ts.tv_sec, &tm);
    size_t l = strftime(t, n, "%Y-%m-%dT%H:%M:%S", &tm); snprintf(t + l, n - l, ".%09ldZ", ts.tv_nsec);
}
static void emit(int chat, const char *s, size_t l, int done) {   // one streamed NDJSON object (not the final one)
    char t[48]; now_iso(t, sizeof t);
    Buf b = {0};
    bstr(&b, "{\"model\":"); bjson(&b, S.model, strlen(S.model)); bfmt(&b, ",\"created_at\":\"%s\",", t);
    if (chat) { bstr(&b, "\"message\":{\"role\":\"assistant\",\"content\":"); bjson(&b, s, l); bstr(&b, "},"); }
    else { bstr(&b, "\"response\":"); bjson(&b, s, l); bstr(&b, ","); }
    bfmt(&b, "\"done\":%s}\n", done ? "true" : "false");
    if (chunk(S.fd, b.p, b.n)) S.failed = 1, S.e->halt = 1;   // the client went away: end the generation
    free(b.p);
}
static int S_chat;
static void on_tok(Engine *e, int t) {
    if (tok_is_special(e->tok, t)) return;   // EOS / <|im_end|> and other control tokens are not text
    int l; const char *p = tok_piece(e->tok, t, &l);
    bput(&S.text, p, l);
    if (!S.stream) return;
    size_t w = utf8_whole(S.text.p, S.text.n);   // stream whole UTF-8 characters only
    if (w > S.sent) { emit(S_chat, S.text.p + S.sent, w - S.sent, 0); S.sent = w; }
}

// the Qwen3 template's reply text for an assistant message in the history: with a </think>, the part after the last
// one, leading newlines dropped (content.split('</think>')[-1].lstrip('\n')); else the content as is
static const char *strip_think(const char *c) {
    const char *t = strstr(c, "</think>"), *r = c;
    if (!t) return c;
    while (t) { r = t + 8; t = strstr(r, "</think>"); }
    while (*r == '\n') r++;
    return r;
}

// a field that asks for something: not null, an empty array or an empty string (Ollama's clients send "tools": [],
// "format": "" and "images": [] on every call)
static int given(const J *v) { return v && v->t && !(v->t == 4 && !v->kid) && !(v->t == 3 && !*v->s); }

static void handle(int fd, const char *method, const char *path, const char *body) {
    int chat = !strcmp(path, "/api/chat"), gen = !strcmp(path, "/api/generate");
    if (!strcmp(method, "GET") && (!strcmp(path, "/") || !strcmp(path, "/api/version") || !strcmp(path, "/api/tags") || !strcmp(path, "/api/ps"))) {
        Buf b = {0};
        if (!strcmp(path, "/")) { reply(fd, 200, "text/plain", "qe is running"); return; }
        if (!strcmp(path, "/api/version")) bstr(&b, "{\"version\":\"0.0.0-qe\"}");
        else {
            bfmt(&b, "{\"models\":[{\"name\":\"qe\",\"model\":\"qe\",\"size\":%zu,\"details\":{\"family\":\"qwen3\",\"quantization_level\":\"Q4_K_M\",\"context_length\":%d}}]}",
                 S.e->weight_bytes, S.ctx);
        }
        reply(fd, 200, "application/json", b.p); free(b.p); return;
    }
    if (strcmp(method, "POST") || (!chat && !gen)) { reply_error(fd, 404, "not found"); return; }
    J *req = jparse(body);
    if (!req || req->t != 5) { jfree(req); reply_error(fd, 400, "invalid JSON body"); return; }
    if (given(jget(req, "tools")) || given(jget(req, "images")) || given(jget(req, "format")) || jbool(req, "think", 0)) {
        jfree(req); reply_error(fd, 400, "qe --listen: tools, images, format and think are not supported"); return;
    }
    // the prompt text
    Buf conv = {0};
    if (chat) {
        J *m = jget(req, "messages");
        if (!m || m->t != 4) { jfree(req); reply_error(fd, 400, "messages: an array is required"); return; }
        for (J *x = m->kid; x; x = x->next) {
            const char *role = jstr(x, "role"), *c = jstr(x, "content");
            if (!role || !c || (strcmp(role, "system") && strcmp(role, "user") && strcmp(role, "assistant"))) {
                free(conv.p); jfree(req); reply_error(fd, 400, "messages: each needs role system/user/assistant and a string content"); return;
            }
            if (!strcmp(role, "assistant")) c = strip_think(c);
            bstr(&conv, "<|im_start|>"); bstr(&conv, role); bstr(&conv, "\n"); bstr(&conv, c); bstr(&conv, "<|im_end|>\n");
        }
        bstr(&conv, "<|im_start|>assistant\n<think>\n\n</think>\n\n");
    } else {
        const char *pr = jstr(req, "prompt"), *sys = jstr(req, "system");
        if (!pr) { jfree(req); reply_error(fd, 400, "prompt: a string is required"); return; }
        if (jbool(req, "raw", 0)) bstr(&conv, pr);
        else {
            if (sys) { bstr(&conv, "<|im_start|>system\n"); bstr(&conv, sys); bstr(&conv, "<|im_end|>\n"); }
            bstr(&conv, "<|im_start|>user\n"); bstr(&conv, pr); bstr(&conv, "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        }
    }
    // options (Ollama's defaults)
    J *o = jget(req, "options");
    double temp = jnum(o, "temperature", 0.8), topp = jnum(o, "top_p", 0.9), minp = jnum(o, "min_p", 0), rp = jnum(o, "repeat_penalty", 1.1);
    double fp = jnum(o, "frequency_penalty", 0), pp = jnum(o, "presence_penalty", 0);
    int topk = (int)jnum(o, "top_k", 40), rl = (int)jnum(o, "repeat_last_n", 64), np_ = (int)jnum(o, "num_predict", -1);
    double sd = jnum(o, "seed", -1);
    if (rl < 0) rl = 256;   // -1: Ollama's "the whole context"; the kernel's window holds 256
    if (rl > 256) rl = 256;
    if (topk < 0) topk = 0;
    if (!(topp > 0) || topp > 1) topp = 1;
    if (minp < 0) minp = 0;
    if (minp > 1) minp = 1;
    if (!(rp > 0)) rp = 1;
    unsigned seed = sd >= 0 ? (unsigned)(long long)sd : (unsigned)time(NULL) ^ (unsigned)rand();
    int pen = rl > 0 && (rp != 1 || fp != 0 || pp != 0);
    engine_sampling(S.e, temp > 1e-4 ? (float)(1 / temp) : 0, minp > 0 ? logf((float)minp) : -INFINITY, seed, (unsigned)topk,
                    (float)topp, pen ? rl : 0, (float)rp, (float)fp, (float)pp);
    int stream = jbool(req, "stream", 1);
    const char *model = jstr(req, "model");
    char *mcopy = strdup(model ? model : "qe");
    jfree(req);
    int np = tok_encode(S.e->tok, conv.p, 1, S.p, S.ctx); free(conv.p);
    int room = S.ctx - np, gen_n = np_ > 0 && np_ < room ? np_ : room;
    if (gen_n < 1) { free(mcopy); reply_error(fd, 400, "the prompt fills the context (raise --ctx)"); return; }
    int np0 = 0; while (np0 < S.nkv && np0 < np - 1 && S.kv[np0] == S.p[np0]) np0++;   // the last prompt token always runs
    S.fd = fd; S.stream = stream; S.failed = 0; S.text.n = 0; S.sent = 0; S.model = mcopy; S_chat = chat;
    if (S.text.p) S.text.p[0] = 0;
    static const char hdr[] = "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
    if (stream && wall(fd, hdr, sizeof hdr - 1)) S.failed = 1;
    S.e->halt = S.failed;
    struct timespec t0; clock_gettime(CLOCK_MONOTONIC, &t0);
    double tp = 0, td = 0;
    int got = S.e->halt ? 0 : engine_generate(S.e, S.p, np0, np, gen_n, 1, S.out, &tp, &td, on_tok);
    S.e->halt = 0;
    struct timespec t1; clock_gettime(CLOCK_MONOTONIC, &t1);
    if (got > 0) {   // K/V holds the prompt and every generated token but the last
        memcpy(S.kv, S.p, sizeof(int) * np); memcpy(S.kv + np, S.out, sizeof(int) * (got - 1)); S.nkv = np + got - 1;
    }
    int eos = got > 0 && S.out[got - 1] == tok_eos(S.e->tok);
    fprintf(stderr, "[qe] %s: prompt %d tok (%d reused), prefill %.3f s | gen %d tok, %.2f tok/s%s\n", path, np, np0, tp, got,
            got > 1 ? (got - 1) / td : 0, S.failed ? " | client gone" : "");
    if (S.failed) { free(mcopy); return; }
    size_t whole = S.text.n ? utf8_whole(S.text.p, S.text.n) : 0;   // a cut inside a character: U+FFFD for its bytes
    if (whole < S.text.n) { S.text.n = whole; bput(&S.text, "\xEF\xBF\xBD", 3); }
    char t[48]; now_iso(t, sizeof t);
    Buf b = {0};
    if (stream && S.sent < S.text.n) emit(chat, S.text.p + S.sent, S.text.n - S.sent, 0);
    bstr(&b, "{\"model\":"); bjson(&b, mcopy, strlen(mcopy)); bfmt(&b, ",\"created_at\":\"%s\",", t);
    const char *final = stream ? "" : S.text.p ? S.text.p : ""; size_t fl = stream ? 0 : S.text.n;
    if (chat) { bstr(&b, "\"message\":{\"role\":\"assistant\",\"content\":"); bjson(&b, final, fl); bstr(&b, "},"); }
    else { bstr(&b, "\"response\":"); bjson(&b, final, fl); bstr(&b, ","); }
    long long tot = (long long)((t1.tv_sec - t0.tv_sec) * 1000000000LL + (t1.tv_nsec - t0.tv_nsec));
    bfmt(&b, "\"done\":true,\"done_reason\":\"%s\",\"total_duration\":%lld,\"load_duration\":0,\"prompt_eval_count\":%d,"
         "\"prompt_eval_duration\":%lld,\"eval_count\":%d,\"eval_duration\":%lld}\n", eos ? "stop" : "length", tot, np - np0,
         (long long)(tp * 1e9), got, (long long)(td * 1e9));
    if (stream) { if (!chunk(fd, b.p, b.n)) wall(fd, "0\r\n\r\n", 5); }
    else reply(fd, 200, "application/json", b.p);
    free(b.p); free(mcopy);
}

// e: loaded, engine_ctx done (and the draft attached, if any)
int serve_http(Engine *e, const char *addr) {
    char host[256] = "127.0.0.1"; int port = 11435;
    const char *c = strrchr(addr, ':');
    if (c) { size_t l = c - addr; if (l >= sizeof host) l = sizeof host - 1; memcpy(host, addr, l); host[l] = 0; port = atoi(c + 1); }
    else port = atoi(addr);
    if (port <= 0 || port > 65535) { fprintf(stderr, "--listen: bad port in %s\n", addr); return 2; }
    engine_upload_join(e);
    S.e = e; S.ctx = e->ctx; S.p = malloc(sizeof(int) * S.ctx); S.kv = malloc(sizeof(int) * S.ctx); S.out = malloc(sizeof(int) * (S.ctx + 1));
    int s = socket(AF_INET, SOCK_STREAM, 0), one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons(port)};
    if (inet_pton(AF_INET, host, &a.sin_addr) != 1) { fprintf(stderr, "--listen: bad IPv4 address %s\n", host); return 2; }
    if (bind(s, (struct sockaddr *)&a, sizeof a) || listen(s, 16)) { perror("--listen"); return 1; }
    signal(SIGPIPE, SIG_IGN);
    fprintf(stderr, "[qe] listening on http://%s:%d (Ollama API: /api/chat, /api/generate), ctx %d\n", host, port, S.ctx);
    for (;;) {
        int fd = accept(s, NULL, NULL);
        if (fd < 0) {   // accept(2): pending network errors of the new connection are retried
            if (errno == EINTR || errno == ECONNABORTED || errno == EPROTO || errno == ENETDOWN || errno == ENOPROTOOPT ||
                errno == EHOSTDOWN || errno == ENONET || errno == EHOSTUNREACH || errno == EOPNOTSUPP || errno == ENETUNREACH ||
                errno == EMFILE || errno == ENFILE || errno == ENOBUFS || errno == ENOMEM) { if (errno != EINTR) usleep(10000); continue; }
            perror("accept"); return 1;
        }
        struct timeval tv = {30, 0}; setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        Buf r = {0}; char tmp[65536]; char *he = NULL; long clen = 0; int bad = 0;
        while (!he) {   // headers
            ssize_t k = recv(fd, tmp, sizeof tmp, 0);
            if (k <= 0 || r.n > (1 << 20)) { bad = 1; break; }
            bput(&r, tmp, k); he = strstr(r.p, "\r\n\r\n");
        }
        if (!bad) {
            for (char *h = strstr(r.p, "\r\n"); h && h < he; h = strstr(h + 2, "\r\n"))
                if (!strncasecmp(h + 2, "Content-Length:", 15)) clen = atol(h + 17);
            size_t hl = he + 4 - r.p;
            if (clen < 0 || clen > (64L << 20)) bad = 1;
            while (!bad && r.n < hl + clen) { ssize_t k = recv(fd, tmp, sizeof tmp, 0); if (k <= 0) { bad = 1; break; } bput(&r, tmp, k); }
            if (!bad) {
                char method[16] = "", path[512] = "";
                sscanf(r.p, "%15s %511s", method, path);
                char *q = strchr(path, '?'); if (q) *q = 0;
                char *body = r.p + hl; body[clen] = 0;
                handle(fd, method, path, body);
            }
        }
        if (bad) reply_error(fd, 400, "bad request");
        free(r.p); close(fd);
    }
}
