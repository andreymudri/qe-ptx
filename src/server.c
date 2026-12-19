// qe --listen [HOST:]PORT: an Ollama-compatible HTTP API (POST /api/chat, POST /api/generate, POST /api/show, GET
// /api/tags, /api/ps and /api/version, GET and HEAD /) and OpenAI's POST /v1/chat/completions and GET /v1/models, on one single-stream engine, one
// request at a time. Tools (function calling) follow Qwen3's template: <tool_call> JSON in the reply becomes tool_calls. Each request renders its conversation in
// Qwen3's chat template (non-thinking unless "think"), keeps the longest token prefix the KV cache already holds (as --chat does) and
// prefills only the rest; replies stream as NDJSON (chunked) unless "stream": false. Options follow Ollama's defaults
// (temperature 0.8, top_k 40, top_p 0.9, min_p 0, repeat_penalty 1.1 over repeat_last_n 64, seed random, num_predict
// -1 = until EOS or the context is full); temperature 0 is greedy. "think": true (Ollama's endpoints) returns the
// reasoning as "thinking"; "format": "json" or a JSON schema (a subset: see js_comp) masks every step to valid JSON.
// Request bodies: Content-Length or Transfer-Encoding: chunked, with Expect: 100-continue answered (read_req).
// Not supported: images, "context" and num_ctx (the context is --ctx, default 8,192).
#include "engine.h"
#include <arpa/inet.h>
#include <ctype.h>
#include <stddef.h>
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
    if (*jp != '-' && (*jp < '0' || *jp > '9')) goto bad;
    char *e; v->n = strtod(jp, &e);
    if (e == jp || !(v->s = strndup(jp, e - jp)) || strpbrk(v->s, "xXnNiI")) goto bad;   // the token, so jdump can tell 1 from 1.0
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
        else if (c == '\b') bput(b, "\\b", 2);
        else if (c == '\f') bput(b, "\\f", 2);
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

// json.dumps style (Qwen3's template renders tools and tool-call arguments with tojson): ", " and ": " separators,
// non-ASCII kept, integers without a fraction, other numbers in the shortest form that reads back
static void jdump(Buf *b, const J *v) {
    char t[40];
    switch (v ? v->t : 0) {
    case 1: bstr(b, v->n ? "true" : "false"); return;
    case 2:
        if (v->s && !strpbrk(v->s, ".eE")) { bstr(b, strcmp(v->s, "-0") ? v->s : "0"); return; }   // a Python int
        if (!isfinite(v->n)) { bstr(b, isnan(v->n) ? "NaN" : v->n > 0 ? "Infinity" : "-Infinity"); return; }
        {   // a Python float: repr's shortest digits, fixed notation for exponents -4..15
            int pr = 0; for (; pr < 17; pr++) { snprintf(t, sizeof t, "%.*e", pr, v->n); if (strtod(t, NULL) == v->n) break; }
            char dg[24]; int nd = 0, neg = t[0] == '-'; const char *q = t + neg;
            for (; *q != 'e'; q++) if (*q != '.') dg[nd++] = *q;
            int x = atoi(q + 1);
            while (nd > 1 && dg[nd - 1] == '0') nd--;
            if (neg) bstr(b, "-");
            if (x < -4 || x >= 16) {
                bput(b, dg, 1); if (nd > 1) { bstr(b, "."); bput(b, dg + 1, nd - 1); }
                bfmt(b, "e%c%02d", x < 0 ? '-' : '+', abs(x));
            } else if (x < 0) {
                bstr(b, "0."); for (int i = -1; i > x; i--) bstr(b, "0"); bput(b, dg, nd);
            } else {
                for (int i = 0; i <= x; i++) bput(b, i < nd ? dg + i : "0", 1);
                bstr(b, "."); if (nd > x + 1) bput(b, dg + x + 1, nd - x - 1); else bstr(b, "0");
            }
        }
        return;
    case 3: bjson(b, v->s, strlen(v->s)); return;
    case 4: case 5:
        bput(b, v->t == 4 ? "[" : "{", 1);
        for (const J *c = v->kid; c; c = c->next) {
            if (c != v->kid) bstr(b, ", ");
            if (v->t == 5) { bjson(b, c->key, strlen(c->key)); bstr(b, ": "); }
            jdump(b, c);
        }
        bput(b, v->t == 4 ? "]" : "}", 1); return;
    default: bstr(b, "null");
    }
}

// ---- generation state (one engine, one request at a time) ----
enum { OLLAMA_CHAT, OLLAMA_GEN, OPENAI_CHAT };
static struct {
    Engine *e; int ctx, *p, *kv, nkv, *out; const char *model;
    int fd, stream, failed, api, tools, tpos;   // tpos: offset of the first <tool_call> in text (-1: none)
    Buf text; size_t sent; char id[40]; long created;
    char *stop[16]; int nstop, hit;   // stop strings; hit: one was found (the text ends before it, generation halted)
    int think, phase, lstrip; Buf thk; size_t tsent;   // "think": phase 0 before <think>, 1 inside, 2 after (content)
    int *stk, nst; void *st; size_t stash_max;   // the prompt stash: K/V of positions 0..nst-1 (tokens stk) in host memory
    int fmt; struct JFs *jf;   // "format": "json": the automaton of the reply so far (the next step's mask follows it)
} S;
static void now_iso(char *t, size_t n) {
    struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts); struct tm tm; gmtime_r(&ts.tv_sec, &tm);
    size_t l = strftime(t, n, "%Y-%m-%dT%H:%M:%S", &tm); snprintf(t + l, n - l, ".%09ldZ", ts.tv_nsec);
}
static void send_obj(Buf *b) {   // one streamed object: an NDJSON line (Ollama) or an SSE event (OpenAI)
    Buf o = {0};
    if (S.api == OPENAI_CHAT) { bstr(&o, "data: "); bput(&o, b->p, b->n); bstr(&o, "\n\n"); }
    else { bput(&o, b->p, b->n); bstr(&o, "\n"); }
    if (chunk(S.fd, o.p, o.n)) S.failed = 1, S.e->halt = 1;   // the client went away: end the generation
    free(o.p);
}
static void head(Buf *b) {   // the common start of a response object
    if (S.api == OPENAI_CHAT) {
        bfmt(b, "{\"id\":\"%s\",\"object\":\"chat.completion%s\",\"created\":%ld,\"model\":", S.id, S.stream ? ".chunk" : "", S.created);
        bjson(b, S.model, strlen(S.model)); bstr(b, ",\"system_fingerprint\":\"qe\",");
    } else {
        char t[48]; now_iso(t, sizeof t);
        bstr(b, "{\"model\":"); bjson(b, S.model, strlen(S.model)); bfmt(b, ",\"created_at\":\"%s\",", t);
    }
}
static void emit(const char *s, size_t l) {   // streamed reply text
    Buf b = {0}; head(&b);
    if (S.api == OPENAI_CHAT) { bstr(&b, "\"choices\":[{\"index\":0,\"delta\":{\"content\":"); bjson(&b, s, l); bstr(&b, "},\"finish_reason\":null}]}"); }
    else if (S.api == OLLAMA_CHAT) { bstr(&b, "\"message\":{\"role\":\"assistant\",\"content\":"); bjson(&b, s, l); bstr(&b, "},\"done\":false}"); }
    else { bstr(&b, "\"response\":"); bjson(&b, s, l); bstr(&b, ",\"done\":false}"); }
    send_obj(&b); free(b.p);
}
// ---- "format": "json" or a JSON schema: a byte-level JSON automaton for the token mask ----
// A schema compiles to nodes (js_n); node -1 is any JSON value. "json" is the node of any object (llama.cpp's json
// grammar: the root is an object). Supported: type (a name or a list), properties (in their order, no others: as
// llama.cpp's converter, additionalProperties absent or false), required, items, minItems, maxItems, enum and const
// (of scalars, written as JSON-encodes them), anyOf / oneOf whose branches start with different bytes (Optional[X]),
// $ref to #/$defs or #/definitions; title, description and the like are ignored. Anything else is refused.
enum { T_NULL = 1, T_BOOL = 2, T_INT = 4, T_NUM = 8, T_STR = 16, T_ARR = 32, T_OBJ = 64, T_ANY = 127 };
typedef struct JSn {
    unsigned char types; signed char obj;   // obj: 1 the properties key0.. in order and no others, 0 any object
    short items, alt;                       // items: node of the array's items; alt: js_route row (anyOf) or -1
    int minI, maxI;                         // maxI -1: no bound
    short lit0, nlit, key0, nprop;          // lit0, nlit: enum / const literals (nlit 0: none)
} JSn;
#define JS_MAXN 256
#define JS_MAXL 2048
static JSn js_n[JS_MAXN]; static int js_nn, js_nl, js_nr;
static char *js_lit[JS_MAXL]; static short js_ll[JS_MAXL], js_pnode[JS_MAXL]; static unsigned char js_preq[JS_MAXL];
static short js_route[64][6];   // anyOf: the branch for each first-byte class (null, bool, number, string, array,
// object); -2 none
static const char *js_err; static const J *js_root, *js_memo_j[JS_MAXN]; static short js_memo_n[JS_MAXN]; static int js_nm;
static void js_reset(void) { for (int i = 0; i < js_nl; i++) free(js_lit[i]); js_nn = js_nl = js_nr = js_nm = 0; js_err = NULL; }
static int js_fail(const char *m) { if (!js_err) js_err = m; return -1; }
static int js_addlit(const char *s, size_t l) {
    if (js_nl == JS_MAXL || l > 32000) return js_fail("format: the schema is too large");
    js_lit[js_nl] = strndup(s, l); js_ll[js_nl] = (short)l; return js_nl++;
}
static int js_lit_of(const J *v) {   // a scalar as one literal: strings JSON-encoded, numbers as written
    Buf b = {0}; int r;
    if (v->t == 0) bstr(&b, "null"); else if (v->t == 1) bstr(&b, v->n ? "true" : "false");
    else if (v->t == 2) bstr(&b, v->s); else if (v->t == 3) bjson(&b, v->s, strlen(v->s));
    else return js_fail("format: enum and const take scalars only");
    r = js_addlit(b.p, b.n); free(b.p); return r;
}
static int js_class(unsigned char c) {
    return c == 'n' ? 0 : c == 't' || c == 'f' ? 1 : c == '-' || (c >= '0' && c <= '9') ? 2 : c == '"' ? 3 : c == '[' ? 4 : c == '{' ? 5 : -1;
}
static int js_accepts(int n, int cls) {   // a value of node n may start with a byte of class cls
    static const unsigned char tb[6] = {T_NULL, T_BOOL, T_INT | T_NUM, T_STR, T_ARR, T_OBJ};
    if (n < 0) return 1;
    if (js_n[n].alt >= 0) return js_route[js_n[n].alt][cls] != -2;
    if (js_n[n].nlit) { for (int k = 0; k < js_n[n].nlit; k++) if (js_class((unsigned char)js_lit[js_n[n].lit0 + k][0]) == cls) return 1; return 0; }
    return (js_n[n].types & tb[cls]) != 0;
}
static int js_comp(const J *s, int depth) {
    if (depth > 32) return js_fail("format: the schema is nested too deep");
    if (s->t == 1) return s->n ? -1 : js_fail("format: a false schema matches nothing");
    if (s->t != 5) return js_fail("format: a schema must be an object");
    J *ref = jget(s, "$ref");
    if (ref) {
        const char *r = ref->t == 3 ? ref->s : "", *name = !strncmp(r, "#/$defs/", 8) ? r + 8 : !strncmp(r, "#/definitions/", 14) ? r + 14 : NULL;
        J *t = name ? jget(jget(js_root, r[2] == '$' ? "$defs" : "definitions"), name) : NULL;
        if (!t) return js_fail("format: $ref must name an entry of #/$defs or #/definitions");
        if (s->kid->next || strcmp(s->kid->key, "$ref")) {   // other keywords beside $ref: only annotations
            for (J *k = s->kid; k; k = k->next)
                if (strcmp(k->key, "$ref") && strcmp(k->key, "title") && strcmp(k->key, "description") && strcmp(k->key, "default")
                    && strcmp(k->key, "$defs") && strcmp(k->key, "definitions") && strcmp(k->key, "$schema") && strcmp(k->key, "$id")
                    && strcmp(k->key, "$comment") && strcmp(k->key, "examples"))
                    return js_fail("format: $ref with other keywords is not supported");
        }
        return js_comp(t, depth + 1);
    }
    for (int i = 0; i < js_nm; i++) if (js_memo_j[i] == s) return js_memo_n[i];   // a $ref'd schema already compiled
    static const char *ok[] = {"type", "properties", "required", "additionalProperties", "items", "minItems", "maxItems",
        "enum", "const", "anyOf", "oneOf", "$defs", "definitions", "title", "description", "$schema", "$id", "$comment",
        "default", "examples", NULL};
    int any = 1;
    for (J *k = s->kid; k; k = k->next) {
        int i = 0; while (ok[i] && strcmp(ok[i], k->key)) i++;
        if (!ok[i]) { static char m[120]; snprintf(m, sizeof m, "format: the schema keyword \"%.60s\" is not supported", k->key); return js_fail(m); }
        if (i < 11) any = 0;
    }
    if (any) return -1;   // {}: any value
    if (js_nn == JS_MAXN || js_nm == JS_MAXN) return js_fail("format: the schema is too large");
    int n = js_nn++; JSn *d = &js_n[n]; memset(d, 0, sizeof *d); d->items = -1; d->alt = -1; d->maxI = -1;
    js_memo_j[js_nm] = s; js_memo_n[js_nm++] = (short)n;
    J *ty = jget(s, "type"), *pr = jget(s, "properties"), *rq = jget(s, "required"), *ap = jget(s, "additionalProperties"),
      *it = jget(s, "items"), *mn = jget(s, "minItems"), *mx = jget(s, "maxItems"), *en = jget(s, "enum"), *co = jget(s, "const"),
      *ao = jget(s, "anyOf"), *oo = jget(s, "oneOf");
    if (ao && oo) return js_fail("format: anyOf and oneOf together are not supported");
    if (!ao) ao = oo;
    if (ao) {
        if (ty || pr || it || en || co || ao->t != 4 || !ao->kid || js_nr == 64)
            return js_fail("format: anyOf / oneOf must be a non-empty array, without type, properties, items, enum or const");
        int row = js_nr++; for (int c = 0; c < 6; c++) js_route[row][c] = -2;
        for (J *b = ao->kid; b; b = b->next) {
            int m = js_comp(b, depth + 1); if (js_err) return -1;
            for (int c = 0; c < 6; c++) if (js_accepts(m, c)) {
                if (js_route[row][c] != -2) return js_fail("format: anyOf / oneOf branches must start with different JSON types");
                js_route[row][c] = (short)m;
            }
        }
        js_n[n].alt = (short)row; js_n[n].types = T_ANY; return n;
    }
    if (en || co) {
        if (en && (en->t != 4 || !en->kid)) return js_fail("format: enum must be a non-empty array");
        d->lit0 = (short)js_nl;
        for (J *v = en ? en->kid : co; v; v = en ? v->next : NULL) { if (js_lit_of(v) < 0) return -1; js_n[n].nlit++; }
        if (js_n[n].nlit > 64) return js_fail("format: at most 64 enum values");
        js_n[n].types = T_ANY; return n;
    }
    if (ty) {
        static const char *names[] = {"null", "boolean", "integer", "number", "string", "array", "object"};
        for (J *v = ty->t == 4 ? ty->kid : ty; v; v = ty->t == 4 ? v->next : NULL) {
            int i = 0; while (i < 7 && (v->t != 3 || strcmp(v->s, names[i]))) i++;
            if (i == 7) return js_fail("format: type must be null, boolean, integer, number, string, array or object");
            js_n[n].types |= (unsigned char)(1 << i);
        }
    } else js_n[n].types = pr || ap ? T_OBJ : it || mn || mx ? T_ARR : T_ANY;
    if (pr || (ap && ap->t == 1 && !ap->n)) {   // the listed properties, in order, and no others
        if (pr && pr->t != 5) return js_fail("format: properties must be an object");
        if (ap && !(ap->t == 1 && !ap->n)) return js_fail("format: additionalProperties beside properties is not supported");
        js_n[n].obj = 1; js_n[n].key0 = (short)js_nl;
        for (J *p = pr ? pr->kid : NULL; p; p = p->next) {
            Buf b = {0}; bjson(&b, p->key, strlen(p->key)); int k = js_addlit(b.p, b.n); free(b.p);
            if (k < 0) return -1;
            js_n[n].nprop++;
        }
        if (js_n[n].nprop > 64) return js_fail("format: at most 64 properties per object");
        int i = 0;
        for (J *p = pr ? pr->kid : NULL; p; p = p->next, i++) {
            int m = js_comp(p, depth + 1); if (js_err) return -1;
            int k = js_n[n].key0 + i; js_pnode[k] = (short)m; js_preq[k] = 0;
        }
        for (J *r = rq && rq->t == 4 ? rq->kid : NULL; r; r = r->next) {
            int i2 = 0; J *p = pr ? pr->kid : NULL;
            while (p && (r->t != 3 || strcmp(p->key, r->s))) { p = p->next; i2++; }
            if (!p) return js_fail("format: required names a property that is not in properties");
            js_preq[js_n[n].key0 + i2] = 1;
        }
    } else if (ap && !(ap->t == 1 && ap->n) && !(ap->t == 5 && !ap->kid)) return js_fail("format: additionalProperties as a schema is not supported");
    if (rq && !(rq->t == 4 && (pr || !rq->kid))) return js_fail("format: required needs properties");
    if (it) { if (it->t == 4) return js_fail("format: items as an array (tuples) is not supported"); int m = js_comp(it, depth + 1); if (js_err) return -1; js_n[n].items = (short)m; }
    if ((mn && (mn->t != 2 || mn->n < 0 || mn->n > 65535 || mn->n != (int)mn->n)) || (mx && (mx->t != 2 || mx->n < 0 || mx->n > 65535 || mx->n != (int)mx->n)))
        return js_fail("format: minItems and maxItems must be integers 0..65535");
    js_n[n].minI = mn ? (int)mn->n : 0; js_n[n].maxI = mx ? (int)mx->n : -1;
    if (mn && mx && mn->n > mx->n) return js_fail("format: minItems is above maxItems");
    return n;
}
static int js_compile(const J *schema) {   // the root node, or -1 for any value; js_err on failure
    js_reset(); js_root = schema; return js_comp(schema, 0);
}
static int js_object(void) { js_reset(); JSn *d = &js_n[js_nn]; memset(d, 0, sizeof *d); d->types = T_OBJ; d->items = d->alt = d->maxI = -1; return js_nn++; }

// Modes: what the next significant byte may be. Lexer states for strings, numbers, literals and enum literals / keys.
enum { JV, JOBJ_FIRST, JOBJ_KEY, JCOLON, JAFTER, JARR_FIRST, JDONE };
enum { LX_NONE, LX_STR, LX_ESC, LX_U, LX_NUM, LX_LIT, LX_ENUM };
enum { N_MINUS, N_ZERO, N_INT, N_DOT, N_FRAC, N_E, N_ESIGN, N_EXP };
typedef struct JFr { unsigned char kind, pidx; short node; unsigned short cnt; } JFr;   // kind 'o' / 'a'; node: the
// object's or array's schema node (-1 any); pidx: the next property; cnt: the array's values so far
typedef struct JFs {
    unsigned char mode, lx, key, sub, cnt, ws, depth, u8, nint; char lit;   // key: the string is an object key; lit: 't',
    // 'f', 'n'; u8: continuation bytes a string's UTF-8 character still needs; nint: the number is an integer
    short vnode, lbase; unsigned short lpos; uint64_t lmask;   // vnode: the schema node of the value JV expects;
    // LX_ENUM: the literals lbase + k for the bits k of lmask match the lpos bytes so far
    JFr stack[64];
} JF;
static void jf_cp(JF *d, const JF *s) { memcpy(d, s, offsetof(JF, stack) + s->depth * sizeof(JFr)); }
static int jf_end_value(JF *f) {   // a value is complete: back to its container (or done)
    if (!f->depth) { f->mode = JDONE; return 1; }
    f->mode = JAFTER; return 1;
}
static int jf_byte(JF *f, unsigned char c);
static int jf_num_end(JF *f, unsigned char c) {   // c does not continue the number: end it (if it may end) and redo c
    if (f->sub != N_ZERO && f->sub != N_INT && f->sub != N_FRAC && f->sub != N_EXP) return 0;
    f->lx = LX_NONE; jf_end_value(f); return jf_byte(f, c);
}
static int jf_key(JF *f) {   // an object key's opening quote
    JFr *r = &f->stack[f->depth - 1];
    if (r->node < 0) { f->lx = LX_STR; f->key = 1; f->vnode = -1; return 1; }
    const JSn *s = &js_n[r->node]; uint64_t m = 0;
    for (int k = r->pidx; k < s->nprop; k++) { m |= 1ull << k; if (js_preq[s->key0 + k]) break; }   // up to the next required
    if (!m) return 0;
    f->lx = LX_ENUM; f->key = 1; f->lbase = s->key0; f->lmask = m; f->lpos = 1; return 1;
}
static int jf_reqleft(const JF *f) {   // the object still needs a required property
    const JFr *r = &f->stack[f->depth - 1];
    if (r->node < 0) return 0;
    const JSn *s = &js_n[r->node];
    for (int k = r->pidx; k < s->nprop; k++) if (js_preq[s->key0 + k]) return 1;
    return 0;
}
static int jf_value(JF *f, unsigned char c) {   // the first byte of a value of node f->vnode
    int n = f->vnode, cls = js_class(c);
    if (cls < 0) return 0;
    while (n >= 0 && js_n[n].alt >= 0) { n = js_route[js_n[n].alt][cls]; if (n == -2) return 0; }   // nested anyOf too
    f->nint = 0;
    if (n >= 0) {
        const JSn *s = &js_n[n];
        if (s->nlit) {
            uint64_t m = 0;
            for (int k = 0; k < s->nlit; k++) if ((unsigned char)js_lit[s->lit0 + k][0] == c) m |= 1ull << k;
            if (!m) return 0;
            f->lx = LX_ENUM; f->key = 0; f->lbase = s->lit0; f->lmask = m; f->lpos = 1; return 1;
        }
        if (!js_accepts(n, cls)) return 0;
        f->nint = !(s->types & T_NUM);
    }
    if (c == '{' || c == '[') {
        if (f->depth == 64) return 0;
        JFr *r = &f->stack[f->depth++]; r->kind = c == '{' ? 'o' : 'a'; r->pidx = 0; r->cnt = 0;
        r->node = (short)(n >= 0 && (c == '[' || js_n[n].obj) ? n : -1);
        f->mode = c == '{' ? JOBJ_FIRST : JARR_FIRST; return 1;
    }
    if (c == '"') { f->lx = LX_STR; f->key = 0; return 1; }
    if (c == '-') { f->lx = LX_NUM; f->sub = N_MINUS; return 1; }
    if (c == '0') { f->lx = LX_NUM; f->sub = N_ZERO; return 1; }
    if (c >= '1' && c <= '9') { f->lx = LX_NUM; f->sub = N_INT; f->cnt = 1; return 1; }
    f->lx = LX_LIT; f->lit = (char)c; f->cnt = 1; return 1;   // t, f, n
}
static int jf_item(JF *f, unsigned char c) {   // the first byte of an array's next value
    JFr *r = &f->stack[f->depth - 1]; int n = r->node;
    if (n >= 0 && js_n[n].maxI >= 0 && r->cnt >= js_n[n].maxI) return 0;
    if (r->cnt < 65535) r->cnt++;
    f->vnode = n >= 0 ? js_n[n].items : -1;
    return jf_value(f, c);
}
static int jf_byte(JF *f, unsigned char c) {
    switch (f->lx) {
    case LX_STR:   // whole UTF-8 characters, no control bytes or DEL (llama.cpp's grammar works on code points)
        if (f->u8) { if ((c & 0xC0) != 0x80) return 0; f->u8--; return 1; }
        if (c == '"') { f->lx = LX_NONE; if (f->key) { f->mode = JCOLON; return 1; } return jf_end_value(f); }
        if (c == '\\') { f->lx = LX_ESC; return 1; }
        if (c < 0x20 || c == 0x7F) return 0;
        if (c < 0x80) return 1;
        f->u8 = c >= 0xC2 && c <= 0xDF ? 1 : c >= 0xE0 && c <= 0xEF ? 2 : c >= 0xF0 && c <= 0xF4 ? 3 : 0;
        return f->u8 != 0;
    case LX_ESC:
        if (c == 'u') { f->lx = LX_U; f->cnt = 0; return 1; }
        if (!strchr("\"\\/bfnrt", c) || !c) return 0;
        f->lx = LX_STR; return 1;
    case LX_U:
        if (!isxdigit(c)) return 0;
        if (++f->cnt == 4) f->lx = LX_STR;
        return 1;
    case LX_LIT: {
        const char *w = f->lit == 't' ? "true" : f->lit == 'f' ? "false" : "null";
        if (c != (unsigned char)w[f->cnt]) return 0;
        if (!w[++f->cnt]) { f->lx = LX_NONE; return jf_end_value(f); }
        return 1;
    }
    case LX_ENUM: {   // keys and enum values: continue the literals c continues; else one ends here and c is redone
        uint64_t nm = 0, done = 0;
        for (uint64_t m = f->lmask; m; m &= m - 1) {
            int k = __builtin_ctzll(m), i = f->lbase + k;
            if (js_ll[i] == f->lpos) done |= 1ull << k;
            else if ((unsigned char)js_lit[i][f->lpos] == c) nm |= 1ull << k;
        }
        if (nm) { f->lmask = nm; f->lpos++; return 1; }
        if (!done) return 0;
        f->lx = LX_NONE;
        if (f->key) {
            int i = f->lbase + __builtin_ctzll(done);
            f->stack[f->depth - 1].pidx = (unsigned char)(i - f->lbase + 1); f->vnode = js_pnode[i]; f->mode = JCOLON;
        } else jf_end_value(f);
        return jf_byte(f, c);
    }
    case LX_NUM: {
        int d = c >= '0' && c <= '9', fr = !f->nint && c == '.', ex = !f->nint && (c == 'e' || c == 'E');
        switch (f->sub) {
        case N_MINUS: if (c == '0') { f->sub = N_ZERO; return 1; } if (d) { f->sub = N_INT; f->cnt = 1; return 1; } return 0;
        case N_ZERO: if (fr) { f->sub = N_DOT; return 1; } if (ex) { f->sub = N_E; return 1; } if (d) return 0; return jf_num_end(f, c);
        case N_INT: if (d) return ++f->cnt <= 16; if (fr) { f->sub = N_DOT; return 1; } if (ex) { f->sub = N_E; return 1; } return jf_num_end(f, c);
        case N_DOT: if (d) { f->sub = N_FRAC; f->cnt = 1; return 1; } return 0;
        case N_FRAC: if (d) return ++f->cnt <= 16; if (c == 'e' || c == 'E') { f->sub = N_E; return 1; } return jf_num_end(f, c);
        case N_E: if (c == '+' || c == '-') { f->sub = N_ESIGN; return 1; } if (d) { f->sub = N_EXP; f->cnt = 1; return 1; } return 0;
        case N_ESIGN: if (d) { f->sub = N_EXP; f->cnt = 1; return 1; } return 0;
        case N_EXP: if (d) return ++f->cnt <= 3; return jf_num_end(f, c);
        }
        return 0;
    }
    }
    // whitespace as llama.cpp's json grammar: ws ::= | " " | "\n" [ \t]{0,20}, none before the root (ws: 0 none yet,
    // 1 a space, 2 + k a newline and k spaces or tabs)
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        if (!f->depth && f->mode == JV) return 0;
        if (c == '\n') { if (f->ws) return 0; f->ws = 2; return 1; }
        if (c == ' ' && !f->ws) { f->ws = 1; return 1; }
        if (c == '\r' || f->ws < 2) return 0;
        return ++f->ws <= 22;
    }
    f->ws = 0;
    switch (f->mode) {
    case JDONE: return 0;
    case JCOLON: if (c == ':') { f->mode = JV; return 1; } return 0;
    case JOBJ_FIRST: if (c == '}') { if (jf_reqleft(f)) return 0; f->depth--; return jf_end_value(f); } /* fall through */
    case JOBJ_KEY: if (c == '"') return jf_key(f); return 0;
    case JAFTER: {
        JFr *r = &f->stack[f->depth - 1];
        if (r->kind == 'o') {
            if (c == ',') { if (r->node >= 0 && r->pidx >= js_n[r->node].nprop) return 0; f->mode = JOBJ_KEY; return 1; }
            if (c == '}') { if (jf_reqleft(f)) return 0; f->depth--; return jf_end_value(f); }
            return 0;
        }
        if (c == ',') { if (r->node >= 0 && js_n[r->node].maxI >= 0 && r->cnt >= js_n[r->node].maxI) return 0; f->mode = JV; f->vnode = -3; return 1; }
        if (c == ']') { if (r->node >= 0 && r->cnt < js_n[r->node].minI) return 0; f->depth--; return jf_end_value(f); }
        return 0;
    }
    case JARR_FIRST:
        if (c == ']') { int n = f->stack[f->depth - 1].node; if (n >= 0 && js_n[n].minI > 0) return 0; f->depth--; return jf_end_value(f); }
        return jf_item(f, c);
    case JV:
        if (f->vnode == -3) return jf_item(f, c);   // an array's next value (after a ',')
        return jf_value(f, c);
    }
    return 0;
}
static void jf_init(JF *f, int root) { memset(f, 0, sizeof *f); f->mode = JV; f->vnode = (short)root; }
static int jf_done(const JF *f) {   // the reply may end here (a root number or enum literal ends at the end)
    if (f->lx == LX_NUM || f->lx == LX_ENUM) { JF h; jf_cp(&h, f); return !f->depth && jf_byte(&h, '\n') && h.mode == JDONE && h.lx == LX_NONE; }
    return f->mode == JDONE && f->lx == LX_NONE;
}
// the mask of tokens that keep the text a valid prefix (EOS once the object is complete); tokens grouped by first byte,
// so a rejected first byte skips its group
static int *jf_tok, jf_off[257], *jf_odd, jf_nodd;   // jf_odd: tokens with a '"', '\\' or control byte
static uint32_t *jf_plain;   // tokens of whole string characters (no quote, backslash, control byte): valid inside any
// string between characters, whatever else holds
static void jf_index(Engine *e) {
    if (jf_tok) return;
    int n = tok_n_vocab(e->tok), cnt[257] = {0};
    jf_tok = malloc(sizeof(int) * n); jf_odd = malloc(sizeof(int) * n); jf_plain = calloc((n + 31) / 32, 4);
    for (int i = 0; i < n; i++) {
        int l, plain = 1; const unsigned char *p = (const unsigned char *)tok_piece(e->tok, i, &l);
        if (tok_is_special(e->tok, i) || l <= 0) continue;
        JF g; jf_init(&g, -1); g.lx = LX_STR;
        for (int k = 0; k < l && plain; k++) plain = p[k] != '"' && p[k] != '\\' && jf_byte(&g, p[k]);
        plain = plain && g.lx == LX_STR && !g.u8;
        if (plain) jf_plain[i >> 5] |= 1u << (i & 31); else jf_odd[jf_nodd++] = i;
    }
    for (int i = 0; i < n; i++) { int l; const char *p = tok_piece(e->tok, i, &l); if (!tok_is_special(e->tok, i) && l > 0) cnt[(unsigned char)p[0] + 1]++; }
    for (int b = 0; b < 256; b++) cnt[b + 1] += cnt[b];
    memcpy(jf_off, cnt, sizeof jf_off);
    for (int i = 0; i < n; i++) { int l; const char *p = tok_piece(e->tok, i, &l); if (!tok_is_special(e->tok, i) && l > 0) jf_tok[cnt[(unsigned char)p[0]]++] = i; }
}
static int jf_ok(Engine *e, const JF *f, int id) {
    int l; const char *p = tok_piece(e->tok, id, &l); JF h; jf_cp(&h, f);
    for (int i = 0; i < l; i++) if (!jf_byte(&h, (unsigned char)p[i])) return 0;
    return 1;
}
static void jf_mask(Engine *e, const JF *f) {
    uint32_t *m = e->mask; int n = tok_n_vocab(e->tok);
    if (f->lx == LX_STR && !f->u8) {   // in a string, between characters: every plain token, and those of the rest that fit
        memcpy(m, jf_plain, 4 * (size_t)((n + 31) / 32));
        for (int k = 0; k < jf_nodd; k++) if (jf_ok(e, f, jf_odd[k])) m[jf_odd[k] >> 5] |= 1u << (jf_odd[k] & 31);
        return;
    }
    memset(m, 0, 4 * (size_t)((n + 31) / 32));
    for (int b = 0; b < 256; b++) {
        if (jf_off[b] == jf_off[b + 1]) continue;
        JF g; jf_cp(&g, f); if (!jf_byte(&g, (unsigned char)b)) continue;
        for (int k = jf_off[b]; k < jf_off[b + 1]; k++) {
            int id = jf_tok[k], l; const char *p = tok_piece(e->tok, id, &l);
            JF h; jf_cp(&h, &g); int ok = 1;
            for (int i = 1; i < l && ok; i++) ok = jf_byte(&h, (unsigned char)p[i]);
            if (ok) m[id >> 5] |= 1u << (id & 31);
        }
    }
    int t = tok_eos(e->tok);
    if (jf_done(f) && t >= 0) m[t >> 5] |= 1u << (t & 31);
}

static void emit_thinking(const char *s, size_t l) {   // streamed reasoning ("think": true)
    Buf b = {0}; head(&b);
    if (S.api == OLLAMA_CHAT) { bstr(&b, "\"message\":{\"role\":\"assistant\",\"content\":\"\",\"thinking\":"); bjson(&b, s, l); bstr(&b, "},\"done\":false}"); }
    else { bstr(&b, "\"response\":\"\",\"thinking\":"); bjson(&b, s, l); bstr(&b, ",\"done\":false}"); }
    send_obj(&b); free(b.p);
}
static size_t thk_end(void) {   // the reasoning without its trailing newlines (the template's strip('\n'))
    size_t w = S.thk.n; while (w && S.thk.p[w - 1] == '\n') w--; return w;
}
static void on_tok(Engine *e, int t) {
    if (S.hit) return;   // tokens a speculative step accepted after a stop string
    int l; const char *p = tok_piece(e->tok, t, &l);
    if (S.fmt && !tok_is_special(e->tok, t)) {   // advance the automaton (the mask allowed only valid tokens) and mask the next step
        for (int i = 0; i < l; i++) jf_byte(S.jf, (unsigned char)p[i]);
        jf_mask(e, S.jf);
    }
    if (S.think && S.phase < 2) {   // Qwen3's <think> and </think> are single user-defined tokens
        int sp = tok_is_special(e->tok, t);
        if (S.phase == 0 && sp && l == 7 && !memcmp(p, "<think>", 7)) { S.phase = 1; return; }
        if (S.phase == 1) {
            if (sp && l == 8 && !memcmp(p, "</think>", 8)) {   // the reasoning is complete: a cut character becomes U+FFFD
                size_t w = utf8_whole(S.thk.p ? S.thk.p : "", S.thk.n);
                if (w < S.thk.n) { S.thk.n = w; bput(&S.thk, "\xEF\xBF\xBD", 3); }
                if (S.stream && thk_end() > S.tsent) { emit_thinking(S.thk.p + S.tsent, thk_end() - S.tsent); S.tsent = thk_end(); }
                S.phase = 2; S.lstrip = 1; return;
            }
            if (sp) return;
            while (!S.thk.n && l && *p == '\n') p++, l--;   // lstrip('\n')
            bput(&S.thk, p, l);
            if (S.stream) {
                size_t w = utf8_whole(S.thk.p, S.thk.n), we = thk_end(); if (w > we) w = we;
                if (w > S.tsent) { emit_thinking(S.thk.p + S.tsent, w - S.tsent); S.tsent = w; }
            }
            return;
        }
        if (!sp) S.phase = 2;   // no think block: all content
    }
    if (S.lstrip) { while (l && *p == '\n') p++, l--; if (!l) return; S.lstrip = 0; }
    int call = S.tools && tok_is_special(e->tok, t) && ((l == 11 && !memcmp(p, "<tool_call>", 11)) || (l == 12 && !memcmp(p, "</tool_call>", 12)));
    if (tok_is_special(e->tok, t) && !call) return;   // EOS / <|im_end|> and other control tokens are not text
    if (call && S.tpos < 0) S.tpos = (int)S.text.n;
    size_t n0 = S.text.n;
    bput(&S.text, p, l);
    size_t hold = 0;   // a tail that may still become a stop string
    for (int i = 0; i < S.nstop && S.tpos < 0; i++) {   // stop strings apply to the text before any tool call
        size_t sl = strlen(S.stop[i]), from = n0 + 1 > sl ? n0 + 1 - sl : 0;
        if (from >= S.text.n) continue;
        char *m = memmem(S.text.p + from, S.text.n - from, S.stop[i], sl);
        if (m && (!S.hit || (size_t)(m - S.text.p) < S.text.n)) { S.text.n = m - S.text.p; S.text.p[S.text.n] = 0; S.hit = 1; e->halt = 1; }
    }
    for (int i = 0; i < S.nstop && !S.hit && S.tpos < 0; i++)
        for (size_t k = strlen(S.stop[i]) - 1; k > hold; k--)
            if (k <= S.text.n && !memcmp(S.text.p + S.text.n - k, S.stop[i], k)) { hold = k; break; }
    if (!S.stream) return;
    size_t w = S.tpos >= 0 ? (size_t)S.tpos : utf8_whole(S.text.p, S.text.n);   // whole UTF-8 characters, no tool calls
    if (w > S.text.n - hold) w = S.text.n - hold;
    if (S.tools) while (w > S.sent && (S.text.p[w - 1] == '\n' || S.text.p[w - 1] == ' ')) w--;   // trimmed if a call follows
    if (w > S.sent) { emit(S.text.p + S.sent, w - S.sent); S.sent = w; }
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
// message content: a string, null, or (OpenAI) an array of parts whose "text" fields are joined
static int content(Buf *b, const J *m) {
    J *c = jget(m, "content");
    if (!c || !c->t) return 0;
    if (c->t == 3) { bstr(b, c->s); return 0; }
    if (c->t != 4) return -1;
    for (J *x = c->kid; x; x = x->next) { const char *t = jstr(x, "text"); if (!t) return -1; bstr(b, t); }
    return 0;
}
static const char *TOOLS_HEAD = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>";
static const char *TOOLS_TAIL = "\n</tools>\n\nFor each function call, return a json object with function name and arguments "
    "within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n";
// Qwen3's chat template (non-thinking generation prompt). NULL, or the error.
// the messages a conversation keeps when it is cut to fit the context (Ollama's rule): the system messages before
// index i, then messages i..; shallow copies relinked in a fresh array (free the returned pointer; the list is at [n])
static J *keep_from(const J *msgs, int i, int n) {
    J *a = calloc(n + 1, sizeof(J)); int k = 0, idx = 0;
    for (const J *x = msgs->kid; x; x = x->next, idx++) {
        const char *r = jstr(x, "role");
        if (idx >= i || (r && !strcmp(r, "system"))) a[k++] = *x;
    }
    for (int j = 0; j < k; j++) a[j].next = j + 1 < k ? &a[j + 1] : NULL;
    a[n].t = 4; a[n].kid = k ? &a[0] : NULL;
    return a;
}
static const char *render(Buf *conv, const J *msgs, const J *tools, int think) {
    const J *m = msgs->kid, *lq = NULL; Buf c = {0};
    for (const J *x = m; x; x = x->next) {   // the last user query (not a tool_response wrapper): ns.last_query_index
        const char *r = jstr(x, "role"), *ct = jstr(x, "content");
        if (r && !strcmp(r, "user") && ct && !(!strncmp(ct, "<tool_response>", 15) && strlen(ct) >= 16 && !strcmp(ct + strlen(ct) - 16, "</tool_response>"))) lq = x;
    }
    int after = 0;   // past the last user query (with none, nothing is)
    if (given(tools)) {
        if (tools->t != 4) return "tools: an array is required";
        bstr(conv, "<|im_start|>system\n");
        const char *r = m ? jstr(m, "role") : NULL;
        if (r && !strcmp(r, "system")) {
            if (content(conv, m)) return "messages: bad content";
            bstr(conv, "\n\n"); m = m->next;
        }
        bstr(conv, TOOLS_HEAD);
        for (const J *t = tools->kid; t; t = t->next) { bstr(conv, "\n"); jdump(conv, t); }
        bstr(conv, TOOLS_TAIL);
    }
    const char *prev = NULL;
    for (; m; m = m->next) {
        const char *role = jstr(m, "role"), *nrole = m->next ? jstr(m->next, "role") : NULL;
        if (!role || (strcmp(role, "system") && strcmp(role, "user") && strcmp(role, "assistant") && strcmp(role, "tool")))
            { free(c.p); return "messages: each needs a role system, user, assistant or tool"; }
        c.n = 0; if (c.p) c.p[0] = 0;
        if (content(&c, m)) { free(c.p); return "messages: content must be a string, null or an array of text parts"; }
        const char *txt = c.p ? c.p : "";
        if (!strcmp(role, "tool")) {
            if (!prev || strcmp(prev, "tool")) bstr(conv, "<|im_start|>user");
            bstr(conv, "\n<tool_response>\n"); bstr(conv, txt); bstr(conv, "\n</tool_response>");
            if (!nrole || strcmp(nrole, "tool")) bstr(conv, "<|im_end|>\n");
        } else if (!strcmp(role, "assistant")) {
            // the template's reasoning_content: the field (Ollama's "thinking" too), else the part of the content
            // before </think>; with the field, the content is kept whole
            const char *rf = jstr(m, "reasoning_content"); if (!rf) rf = jstr(m, "thinking");
            Buf rs = {0};
            if (rf) bstr(&rs, rf);
            else if (strstr(txt, "</think>")) {
                const char *e = strstr(txt, "</think>"), *s0 = txt;
                for (const char *q = txt; (q = strstr(q, "<think>")) && q < e; q += 7) s0 = q + 7;
                while (e > s0 && e[-1] == '\n') e--;
                while (s0 < e && *s0 == '\n') s0++;
                bput(&rs, s0, e - s0);
                txt = strip_think(txt);
            }
            bstr(conv, "<|im_start|>assistant\n");
            if (after && (!m->next || (rs.n && rs.p[0]))) {
                const char *r0 = rs.p ? rs.p : "", *r1 = r0 + rs.n;
                while (*r0 == '\n') r0++;
                while (r1 > r0 && r1[-1] == '\n') r1--;
                bstr(conv, "<think>\n"); bput(conv, r0, r1 - r0); bstr(conv, "\n</think>\n\n");
                const char *t2 = txt; while (*t2 == '\n') t2++; bstr(conv, t2);
            } else bstr(conv, txt);
            free(rs.p);
            J *tc = jget(m, "tool_calls"); int k = 0;
            for (J *x = tc && tc->t == 4 ? tc->kid : NULL; x; x = x->next, k++) {
                J *f = jget(x, "function"); if (!f) f = x;
                const char *name = jstr(f, "name"); J *a = jget(f, "arguments");
                if (!name) { free(c.p); return "tool_calls: each needs a function name"; }
                if ((k == 0 && *txt) || k > 0) bstr(conv, "\n");
                bstr(conv, "<tool_call>\n{\"name\": \""); bstr(conv, name); bstr(conv, "\", \"arguments\": ");
                if (a && a->t == 3) bstr(conv, a->s); else jdump(conv, a);
                bstr(conv, "}\n</tool_call>");
            }
            bstr(conv, "<|im_end|>\n");
        } else { bstr(conv, "<|im_start|>"); bstr(conv, role); bstr(conv, "\n"); bstr(conv, txt); bstr(conv, "<|im_end|>\n"); }
        prev = role;
        if (m == lq) after = 1;
    }
    free(c.p);
    bstr(conv, think ? "<|im_start|>assistant\n" : "<|im_start|>assistant\n<think>\n\n</think>\n\n");
    return NULL;
}
// the reply's tool calls (each <tool_call>{"name": ..., "arguments": {...}}</tool_call> that parses), as Ollama's or
// OpenAI's tool_calls array; 0 if none
static int tool_calls(Buf *b, const char *t, int openai) {
    int k = 0;
    for (const char *p = strstr(t, "<tool_call>"); p; p = strstr(p, "<tool_call>")) {
        p += 11;
        const char *e = strstr(p, "</tool_call>"); size_t l = e ? (size_t)(e - p) : strlen(p);
        char *body = strndup(p, l); J *v = jparse(body); free(body);
        const char *name = jstr(v, "name"); J *a = jget(v, "arguments");
        if (name) {
            bstr(b, k ? "," : "[");
            if (openai) {
                bfmt(b, "{\"index\":%d,\"id\":\"call_%s_%d\",\"type\":\"function\",\"function\":{\"name\":", k, S.id + 9, k);
                bjson(b, name, strlen(name)); bstr(b, ",\"arguments\":");
                Buf as = {0}; if (a && a->t == 3) bstr(&as, a->s); else if (a) jdump(&as, a); else bstr(&as, "{}");
                bjson(b, as.p, as.n); free(as.p); bstr(b, "}}");
            } else {
                bstr(b, "{\"function\":{\"index\":"); bfmt(b, "%d", k); bstr(b, ",\"name\":"); bjson(b, name, strlen(name));
                bstr(b, ",\"arguments\":"); if (a && a->t == 5) jdump(b, a); else bstr(b, "{}"); bstr(b, "}}");
            }
            k++;
        }
        jfree(v);
        if (!e) break;
        p = e + 12;
    }
    if (k) bstr(b, "]");
    return k;
}

static void handle(int fd, const char *method, const char *path, const char *body) {
    int api = !strcmp(path, "/api/chat") ? OLLAMA_CHAT : !strcmp(path, "/api/generate") ? OLLAMA_GEN :
              !strcmp(path, "/v1/chat/completions") ? OPENAI_CHAT : -1;
    if (!strcmp(method, "HEAD") && !strcmp(path, "/")) { reply(fd, 200, "text/plain", ""); return; }   // the ollama CLI's heartbeat
    if (!strcmp(method, "GET")) {
        Buf b = {0};
        if (!strcmp(path, "/")) { reply(fd, 200, "text/plain", "Ollama is running"); return; }   // what clients probe for
        if (!strcmp(path, "/api/version")) bstr(&b, "{\"version\":\"0.0.0-qe\"}");
        else if (!strcmp(path, "/api/tags") || !strcmp(path, "/api/ps"))
            bfmt(&b, "{\"models\":[{\"name\":\"qe\",\"model\":\"qe\",\"modified_at\":\"1970-01-01T00:00:00Z\",\"digest\":\"\",\"size\":%zu,\"details\":{\"family\":\"qwen3\",\"quantization_level\":\"Q4_K_M\",\"context_length\":%d}}]}",
                 S.e->weight_bytes, S.ctx);
        else if (!strcmp(path, "/v1/models")) bstr(&b, "{\"object\":\"list\",\"data\":[{\"id\":\"qe\",\"object\":\"model\",\"created\":0,\"owned_by\":\"qe\"}]}");
        if (b.p) { reply(fd, 200, "application/json", b.p); free(b.p); return; }
    }
    if (!strcmp(method, "POST") && !strcmp(path, "/api/show")) {   // what clients read for the context size and features
        Buf b = {0};
        bfmt(&b, "{\"modelfile\":\"\",\"parameters\":\"\",\"template\":\"\",\"details\":{\"format\":\"gguf\",\"family\":\"qwen3\","
                 "\"families\":[\"qwen3\"],\"parameter_size\":\"8.2B\",\"quantization_level\":\"Q4_K_M\"},\"model_info\":{"
                 "\"general.architecture\":\"qwen3\",\"qwen3.context_length\":%d},\"capabilities\":[\"completion\",\"tools\",\"thinking\"]}", S.ctx);
        reply(fd, 200, "application/json", b.p); free(b.p); return;
    }
    if (strcmp(method, "POST") || api < 0) { reply_error(fd, 404, "not found"); return; }
    J *req = jparse(body);
    if (!req || req->t != 5) { jfree(req); reply_error(fd, 400, "invalid JSON body"); return; }
    if (given(jget(req, "images"))) { jfree(req); reply_error(fd, 400, "qe --listen: images are not supported"); return; }
    // JSON mode: Ollama's "format": "json" or a JSON schema; OpenAI's "response_format": {"type": "json_object"} or
    // {"type": "json_schema", "json_schema": {"schema": ...}}
    J *fm = jget(req, "format"), *rf = jget(req, "response_format"); const char *rft = jstr(rf, "type");
    J *sch = fm && fm->t == 5 ? fm : rft && !strcmp(rft, "json_schema") ? jget(jget(rf, "json_schema"), "schema") : NULL;
    int fmt = (fm && fm->t == 3 && !strcmp(fm->s, "json")) || (rft && !strcmp(rft, "json_object")) || sch, root = -1;
    if ((given(fm) && !fmt) || (given(rf) && !fmt && !(rft && !strcmp(rft, "text"))) || (rft && !strcmp(rft, "json_schema") && !sch)) {
        jfree(req); reply_error(fd, 400, "format: \"json\", a JSON schema, or response_format json_object / json_schema"); return;
    }
    if (sch) { root = js_compile(sch); if (js_err) { jfree(req); reply_error(fd, 400, js_err); return; } }
    else if (fmt) root = js_object();
    int think = jbool(req, "think", 0);   // Qwen3's thinking mode: the reasoning comes back as "thinking"
    if (fmt && (think || given(jget(req, "tools")))) { jfree(req); reply_error(fd, 400, "format: not with think or tools"); return; }
    if (think && api == OPENAI_CHAT) { jfree(req); reply_error(fd, 400, "think: use /api/chat or /api/generate"); return; }
    J *tools = jget(req, "tools");
    if (api == OLLAMA_GEN && given(tools)) { jfree(req); reply_error(fd, 400, "/api/generate: tools need /api/chat"); return; }
    Buf conv = {0}; int np = -1;
    if (api != OLLAMA_GEN) {
        J *m = jget(req, "messages");
        const char *err = !m || m->t != 4 ? "messages: an array is required" : render(&conv, m, tools, think);
        if (err) { free(conv.p); jfree(req); reply_error(fd, 400, err); return; }
        np = tok_encode(S.e->tok, conv.p, 1, S.p, S.ctx);
        int n = 0; for (J *x = m->kid; x; x = x->next) n++;
        if (np >= S.ctx && n > 1) {   // too long: drop the oldest messages (keeping system ones) as Ollama does, the
            int lo = 1, hi = n - 1, best = -1, npb = 0, npf = np;    // fewest that fit, by bisection (fewer messages,
            while (lo <= hi) {                                       // fewer tokens); npf: one more message than kept
                int mid = (lo + hi) / 2; J *a = keep_from(m, mid, n); Buf t = {0};
                err = render(&t, &a[n], tools, think); free(a);
                int k = err ? S.ctx : tok_encode(S.e->tok, t.p, 1, S.p, S.ctx); free(t.p);
                if (k < S.ctx) { best = mid; npb = k; hi = mid - 1; } else { npf = k; lo = mid + 1; }
            }
            if (best > 0) {
                if (best > 1) { J *a = keep_from(m, best - 1, n); Buf t = {0}; render(&t, &a[n], tools, think); free(a);
                                npf = tok_encode(S.e->tok, t.p, 1, S.p, S.ctx); free(t.p); }
                J *a = keep_from(m, best, n); conv.n = 0; render(&conv, &a[n], tools, think); free(a);
                np = tok_encode(S.e->tok, conv.p, 1, S.p, S.ctx);
                fprintf(stderr, "[qe] context: kept messages %d.. of %d (%d tokens; %d with one more)\n", best, n, npb, npf);
            }
        }
    } else {
        const char *pr = jstr(req, "prompt"), *sys = jstr(req, "system");
        if (!pr) { jfree(req); reply_error(fd, 400, "prompt: a string is required"); return; }
        if (jbool(req, "raw", 0)) bstr(&conv, pr);
        else {
            if (sys) { bstr(&conv, "<|im_start|>system\n"); bstr(&conv, sys); bstr(&conv, "<|im_end|>\n"); }
            bstr(&conv, "<|im_start|>user\n"); bstr(&conv, pr);
            bstr(&conv, think ? "<|im_end|>\n<|im_start|>assistant\n" : "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        }
    }
    // options: Ollama's defaults; on /v1 the OpenAI fields at the top level, temperature and top_p 1 by default (as
    // Ollama's OpenAI layer)
    J *o = api == OPENAI_CHAT ? req : jget(req, "options");
    int oa = api == OPENAI_CHAT;
    double temp = jnum(o, "temperature", oa ? 1.0 : 0.8), topp = jnum(o, "top_p", oa ? 1.0 : 0.9), minp = jnum(o, "min_p", 0);
    double rp = jnum(o, "repeat_penalty", 1.1), fp = jnum(o, "frequency_penalty", 0), pp = jnum(o, "presence_penalty", 0);
    int topk = (int)jnum(o, "top_k", 40), rl = (int)jnum(o, "repeat_last_n", 64);
    int np_ = (int)(oa ? jnum(o, "max_completion_tokens", jnum(o, "max_tokens", -1)) : jnum(o, "num_predict", -1));
    double sd = jnum(o, "seed", -1);
    J *st = jget(o, "stop"); int nstop = 0;   // a string or an array of strings (Ollama: options.stop; OpenAI: stop)
    for (J *x = st && st->t == 4 ? st->kid : st; x; x = st->t == 4 ? x->next : NULL) {
        if (x->t != 3) { if (x->t == 0 && st->t != 4) break; jfree(req); free(conv.p); reply_error(fd, 400, "stop: a string or an array of strings"); return; }
        if (!*x->s) continue;
        if (nstop == 16) { jfree(req); free(conv.p); reply_error(fd, 400, "stop: at most 16 strings"); return; }
        free(S.stop[nstop]); S.stop[nstop++] = strdup(x->s);
    }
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
    int stream = jbool(req, "stream", oa ? 0 : 1);
    J *so = jget(req, "stream_options"); int usage = oa && stream && jbool(so, "include_usage", 0);
    const char *model = jstr(req, "model");
    char *mcopy = strdup(model ? model : "qe");
    S.tools = given(tools);
    jfree(req);
    if (getenv("QE_PROMPT")) {   // tests/test_server.py: the rendered prompt of the last request, byte for byte
        FILE *f = fopen(getenv("QE_PROMPT"), "wb"); if (f) { fwrite(conv.p, 1, conv.n, f); fclose(f); }
    }
    if (np < 0) np = tok_encode(S.e->tok, conv.p, 1, S.p, S.ctx);
    free(conv.p);
    int room = S.ctx - np, gen_n = np_ > 0 && np_ < room ? np_ : room;
    if (gen_n < 1) { free(mcopy); reply_error(fd, 400, "the prompt fills the context (raise --ctx)"); return; }
    int np0 = 0; while (np0 < S.nkv && np0 < np - 1 && S.kv[np0] == S.p[np0]) np0++;   // the last prompt token always runs
    if (S.stash_max) {   // the prompt stash: one long cached prefix survives a request on another history (an agent's
        // system prompt across its title requests and sessions); restored when it covers more of the prompt
        int ns = 0; while (ns < S.nst && ns < np - 1 && S.stk[ns] == S.p[ns]) ns++;
        int keep_cur = S.nkv >= 512 && np0 < S.nkv / 2 && engine_kv_bytes(S.e, S.nkv) <= S.stash_max;
        struct timespec a, z; clock_gettime(CLOCK_MONOTONIC, &a);
        if (ns >= np0 + 256) {
            void *old = S.st, *cur = keep_cur ? malloc(engine_kv_bytes(S.e, S.nkv)) : NULL; int nsv = S.nst, ncur = S.nkv;
            if (cur) engine_kv_save(S.e, S.nkv, cur);   // a swap: the live prefix goes to the stash
            engine_kv_load(S.e, ns, nsv, old); free(old);
            int *t = S.kv; S.kv = S.stk; S.stk = t;     // the token arrays swap too (both ctx long)
            S.nkv = np0 = ns; S.st = cur; S.nst = cur ? ncur : 0;
            clock_gettime(CLOCK_MONOTONIC, &z);
            fprintf(stderr, "[qe] prompt stash: restored %d positions (%.3f s)%s\n", ns, (z.tv_sec - a.tv_sec) + (z.tv_nsec - a.tv_nsec) * 1e-9,
                    cur ? ", stashed the live ones" : "");
        } else if (keep_cur) {
            void *b = realloc(S.st, engine_kv_bytes(S.e, S.nkv));
            if (b) {
                S.st = b; engine_kv_save(S.e, S.nkv, S.st); memcpy(S.stk, S.kv, sizeof(int) * S.nkv); S.nst = S.nkv;
                clock_gettime(CLOCK_MONOTONIC, &z);
                fprintf(stderr, "[qe] prompt stash: kept %d positions (%zu MiB, %.3f s)\n", S.nst, engine_kv_bytes(S.e, S.nst) >> 20,
                        (z.tv_sec - a.tv_sec) + (z.tv_nsec - a.tv_nsec) * 1e-9);
            }
        }
    }
    S.fd = fd; S.stream = stream; S.failed = 0; S.text.n = 0; S.sent = 0; S.model = mcopy; S.api = api; S.tpos = -1; S.nstop = nstop; S.hit = 0;
    S.think = think; S.phase = 0; S.lstrip = 0; S.thk.n = 0; S.tsent = 0; if (S.thk.p) S.thk.p[0] = 0;
    static JF jfs; S.fmt = fmt; S.jf = &jfs; engine_mask(S.e, fmt);
    if (fmt) { jf_index(S.e); jf_init(&jfs, root); jf_mask(S.e, &jfs); }   // the first token's mask
    S.created = (long)time(NULL); snprintf(S.id, sizeof S.id, "chatcmpl-%08x%06x", (unsigned)rand(), (unsigned)S.created & 0xffffff);
    if (S.text.p) S.text.p[0] = 0;
    if (stream) {
        char hdr[160]; int hl = snprintf(hdr, sizeof hdr, "HTTP/1.1 200 OK\r\nContent-Type: %s\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
                                         oa ? "text/event-stream" : "application/x-ndjson");
        if (wall(fd, hdr, hl)) S.failed = 1;
        if (oa && !S.failed) { Buf b = {0}; head(&b); bstr(&b, "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}"); send_obj(&b); free(b.p); }
    }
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
    if (!S.text.p) bstr(&S.text, "");
    whole = S.thk.n ? utf8_whole(S.thk.p, S.thk.n) : 0;
    if (whole < S.thk.n) { S.thk.n = whole; bput(&S.thk, "\xEF\xBF\xBD", 3); }
    size_t te = thk_end();
    // the reply: text before the first tool call (trailing whitespace dropped when calls follow), then the calls
    Buf calls = {0}; int ncall = S.tpos >= 0 ? tool_calls(&calls, S.text.p + S.tpos, oa) : 0;
    size_t cl = S.tpos >= 0 ? (size_t)S.tpos : S.text.n;
    if (ncall) while (cl && (S.text.p[cl - 1] == '\n' || S.text.p[cl - 1] == ' ')) cl--;
    if (!ncall && S.tpos >= 0) cl = S.text.n;   // nothing parsed: the markers stay text
    const char *fin = ncall ? "tool_calls" : eos || S.hit ? "stop" : "length";
    Buf b = {0};
    if (stream) {
        if (te > S.tsent) emit_thinking(S.thk.p + S.tsent, te - S.tsent);
        if (cl > S.sent) emit(S.text.p + S.sent, cl - S.sent);
        if (ncall) {
            head(&b);
            if (oa) bstr(&b, "\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":");
            else bstr(&b, "\"message\":{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":");
            bput(&b, calls.p, calls.n); bstr(&b, oa ? "},\"finish_reason\":null}]}" : "},\"done\":false}");
            send_obj(&b); b.n = 0;
        }
    }
    head(&b);
    const char *ct = stream ? "" : S.text.p; size_t ctl = stream ? 0 : cl;
    long long tot = (long long)((t1.tv_sec - t0.tv_sec) * 1000000000LL + (t1.tv_nsec - t0.tv_nsec));
    if (oa) {
        if (stream) bfmt(&b, "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}]}", fin);
        else {
            bstr(&b, "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
            if (ncall && !ctl) bstr(&b, "null"); else bjson(&b, ct, ctl);
            if (ncall) { bstr(&b, ",\"tool_calls\":"); bput(&b, calls.p, calls.n); }
            bfmt(&b, "},\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}", fin, np, got, np + got);
        }
    } else {
        if (api == OLLAMA_CHAT) {
            bstr(&b, "\"message\":{\"role\":\"assistant\",\"content\":"); bjson(&b, ct, ctl);
            if (te && !stream) { bstr(&b, ",\"thinking\":"); bjson(&b, S.thk.p, te); }
            if (ncall && !stream) { bstr(&b, ",\"tool_calls\":"); bput(&b, calls.p, calls.n); }
            bstr(&b, "},");
        } else {
            bstr(&b, "\"response\":"); bjson(&b, ct, ctl); bstr(&b, ",");
            if (te && !stream) { bstr(&b, "\"thinking\":"); bjson(&b, S.thk.p, te); bstr(&b, ","); }
        }
        bfmt(&b, "\"done\":true,\"done_reason\":\"%s\",\"total_duration\":%lld,\"load_duration\":0,\"prompt_eval_count\":%d,"
             "\"prompt_eval_duration\":%lld,\"eval_count\":%d,\"eval_duration\":%lld}", eos || ncall || S.hit ? "stop" : "length", tot, np - np0,
             (long long)(tp * 1e9), got, (long long)(td * 1e9));
    }
    if (stream) {
        send_obj(&b);
        if (oa && usage) {
            b.n = 0; head(&b);
            bfmt(&b, "\"choices\":[],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}", np, got, np + got);
            send_obj(&b);
        }
        if (oa) { static const char done[] = "data: [DONE]\n\n"; chunk(fd, done, sizeof done - 1); }
        if (!S.failed) wall(fd, "0\r\n\r\n", 5);
    } else { bstr(&b, "\n"); reply(fd, 200, "application/json", b.p); }
    free(b.p); free(calls.p); free(mcopy);
}

// e: loaded, engine_ctx done (and the draft attached, if any)
// one HTTP/1.1 request from fd into r: headers (<= 1 MiB), then a body of Content-Length bytes (<= 64 MiB) or chunked
// (decoded in place); "Expect: 100-continue" gets its interim reply. NULL, or why the request is refused
static const char *read_req(int fd, Buf *r, char *method, char *path, char **body) {
    char tmp[65536], *he = NULL; ssize_t k;
    while (!he) {
        if (r->n > (1 << 20)) return "request headers too large";
        if ((k = recv(fd, tmp, sizeof tmp, 0)) <= 0) return "bad request";
        bput(r, tmp, k); he = memmem(r->p, r->n, "\r\n\r\n", 4);
    }
    size_t hl = he + 4 - r->p; long clen = -1; int chunked = 0, cont = 0;
    for (char *h = memmem(r->p, hl, "\r\n", 2); h && h + 2 < he; h = memmem(h + 2, he + 2 - (h + 2), "\r\n", 2)) {
        const char *v = h + 2;
        if (!strncasecmp(v, "Content-Length:", 15)) {
            char *e; long n = strtol(v + 15, &e, 10);
            while (*e == ' ' || *e == '\t') e++;
            if (e == v + 15 || n < 0 || (*e != '\r') || (clen >= 0 && n != clen)) return "bad Content-Length";
            clen = n;
        } else if (!strncasecmp(v, "Transfer-Encoding:", 18)) {
            const char *e = v + 18; while (*e == ' ') e++;
            if (strncasecmp(e, "chunked\r", 8)) return "Transfer-Encoding: only chunked is supported";
            chunked = 1;
        } else if (!strncasecmp(v, "Expect:", 7)) {
            const char *e = v + 7; while (*e == ' ') e++;
            cont = !strncasecmp(e, "100-continue\r", 13);
        }
    }
    if (chunked && clen >= 0) return "both Content-Length and chunked";
    if (clen > (64L << 20)) return "request body too large";
    if (sscanf(r->p, "%15s %511s", method, path) != 2) return "bad request line";
    char *q = strchr(path, '?'); if (q) *q = 0;
    if (cont && (clen > 0 || chunked)) wall(fd, "HTTP/1.1 100 Continue\r\n\r\n", 25);
    if (!chunked) {
        if (clen < 0) clen = 0;
        while (r->n < hl + clen) { if ((k = recv(fd, tmp, sizeof tmp, 0)) <= 0) return "bad request"; bput(r, tmp, k); }
        r->p[hl + clen] = 0; *body = r->p + hl; return NULL;
    }
    size_t rd = hl, wr = hl;   // chunked: size line, data, CRLF; decoded over the raw bytes (wr <= rd)
    for (;;) {
        char *nl;
        while (!(nl = memmem(r->p + rd, r->n - rd, "\r\n", 2))) {
            if (r->n - rd > 1024) return "bad chunk size";
            if ((k = recv(fd, tmp, sizeof tmp, 0)) <= 0) return "bad request";
            bput(r, tmp, k);
        }
        char *e; unsigned long n = strtoul(r->p + rd, &e, 16);
        if (e == r->p + rd || (*e != '\r' && *e != ';')) return "bad chunk size";
        if (n > (64UL << 20) || wr - hl + n > (64UL << 20)) return "request body too large";
        size_t ds = nl + 2 - r->p;   // data start
        if (!n) { r->p[wr] = 0; *body = r->p + hl; return NULL; }   // the last chunk (trailers are not read)
        while (r->n < ds + n + 2) { if ((k = recv(fd, tmp, sizeof tmp, 0)) <= 0) return "bad request"; bput(r, tmp, k); }
        if (memcmp(r->p + ds + n, "\r\n", 2)) return "bad chunk";
        memmove(r->p + wr, r->p + ds, n); wr += n; rd = ds + n + 2;
    }
}
int serve_http(Engine *e, const char *addr) {
    char host[256] = "127.0.0.1"; int port = 11435;
    const char *c = strrchr(addr, ':');
    if (c) { size_t l = c - addr; if (l >= sizeof host) l = sizeof host - 1; memcpy(host, addr, l); host[l] = 0; port = atoi(c + 1); }
    else port = atoi(addr);
    if (port <= 0 || port > 65535) { fprintf(stderr, "--listen: bad port in %s\n", addr); return 2; }
    engine_upload_join(e);
    S.e = e; S.ctx = e->ctx; S.p = malloc(sizeof(int) * S.ctx); S.kv = malloc(sizeof(int) * S.ctx); S.stk = malloc(sizeof(int) * S.ctx);
    { const char *m = getenv("QE_STASH_MB"); long mb = m ? atol(m) : 4096; S.stash_max = mb > 0 ? (size_t)mb << 20 : 0; } S.out = malloc(sizeof(int) * (S.ctx + 1));
    int s = socket(AF_INET, SOCK_STREAM, 0), one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons(port)};
    if (inet_pton(AF_INET, host, &a.sin_addr) != 1) { fprintf(stderr, "--listen: bad IPv4 address %s\n", host); return 2; }
    if (bind(s, (struct sockaddr *)&a, sizeof a) || listen(s, 16)) { perror("--listen"); return 1; }
    signal(SIGPIPE, SIG_IGN);
    fprintf(stderr, "[qe] listening on http://%s:%d (Ollama API: /api/chat, /api/generate; OpenAI: /v1/chat/completions), ctx %d\n", host, port, S.ctx);
    for (;;) {
        int fd = accept(s, NULL, NULL);
        if (fd < 0) {   // accept(2): pending network errors of the new connection are retried
            if (errno == EINTR || errno == ECONNABORTED || errno == EPROTO || errno == ENETDOWN || errno == ENOPROTOOPT ||
                errno == EHOSTDOWN || errno == ENONET || errno == EHOSTUNREACH || errno == EOPNOTSUPP || errno == ENETUNREACH ||
                errno == EMFILE || errno == ENFILE || errno == ENOBUFS || errno == ENOMEM) { if (errno != EINTR) usleep(10000); continue; }
            perror("accept"); return 1;
        }
        struct timeval tv = {30, 0}; setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);   // a client that stops reading is dropped after 30 s without progress
        Buf r = {0}; char method[16], path[512], *body; const char *err = read_req(fd, &r, method, path, &body);
        if (err) reply_error(fd, 400, err); else handle(fd, method, path, body);
        free(r.p); close(fd);
    }
}
