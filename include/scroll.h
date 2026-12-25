/* scroll.h: the one file every program here reads and writes (NAME.scr): a whole scroll as a deformed sheet of papyrus.

   The sheet is a grid of points, nu along its length (u, from the inner end outwards) by nv across it (v, along the scroll's axis), step mm apart when flat. Point (i, j): index i * nv + j.
   Places are in mm, order z y x, z near the scroll's axis; voxel k of a render at s mm has its middle at origin + (k + .5) s.
   Sides: recto faces the core when rolled, verso away from it. The normal n = d/du x d/dv, turned by `hand` so that it points to verso. Depth w: -.5 recto face, 0 middle, .5 verso face.
   T: the running turn, the sheet's winding angle / 2 pi in the roll before crushing, 0 at the inner end. It is a property of the material: rolling sets it, nothing later changes it.
   Quad (i, j) has the corners (i, j) (i+1, j) (i+1, j+1) (i, j+1) and is cut into triangles along (i, j) - (i+1, j+1), always.
   What is broken is marked, never taken out of the arrays. Fibres, cells and other fine detail are not stored: they are a function of (seed, u, v, w).
   Little endian; the header is 256 bytes, then the arrays in the order of the struct, each whole. */
#pragma once
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { SCR_VERSION = 1 };
enum {   /* q: a quad's marks */
    SQ_MISSING = 1,   /* no papyrus here: a hole, or lost */
    SQ_CUT_U = 2,     /* torn from quad (i+1, j) */
    SQ_CUT_V = 4,     /* torn from quad (i, j+1) */
    SQ_FLAKE = 8,     /* a loose piece off its place: it has papyrus but no turn */
    SQ_FUSED_IN = 16, /* recto grown together with what it touches */
    SQ_FUSED_OUT = 32,/* verso */
    SQ_CRUSHED = 64   /* bent or pressed past what papyrus takes: fibres broken */
};
typedef struct {
    char magic[8];                 /* "synscr1" */
    int64_t version, nu, nv;
    uint64_t seed;                 /* of the fine detail and the look */
    double step;                   /* mm between points when flat */
    double hand;                   /* +1: seen along +z (y down, x right) the sheet winds from +x towards +y going outwards; -1: the other way */
    double thick;                  /* mm: the middle thickness, before pressing */
    double lo[3], hi[3];           /* the box of all points, mm */
    char name[64];
    char pad[256 - 8 - 24 - 8 - 24 - 48 - 64];
} scr_head;
_Static_assert(sizeof(scr_head) == 256, "scr_head");
typedef struct {
    scr_head h;
    float *x;      /* [nu nv][3] mm, z y x: the sheet's middle surface */
    float *t;      /* [nu nv] mm: thickness here, now (less where pressed) */
    float *T;      /* [nu nv] running turn */
    float *ply;    /* [nu nv] mm: air between the two layers where they have parted, else 0; t does not include it */
    float *press;  /* [nu nv] 0..: the largest contact pressure it has borne, relative */
    uint8_t *q;    /* [nu nv] marks of the quad whose first corner this is; the last row and column unused */
} scr;

static inline int64_t scr_n(const scr *s) { return s->h.nu * s->h.nv; }
static inline int scr_alloc(scr *s)   /* h.nu and h.nv set; zeroed. 1: no memory */
{
    const size_t n = (size_t)scr_n(s);
    s->x = calloc(n, 12), s->t = calloc(n, 4), s->T = calloc(n, 4), s->ply = calloc(n, 4), s->press = calloc(n, 4), s->q = calloc(n, 1);
    return !s->x || !s->t || !s->T || !s->ply || !s->press || !s->q;
}
static inline void scr_free(scr *s) { free(s->x), free(s->t), free(s->T), free(s->ply), free(s->press), free(s->q), memset(s, 0, sizeof *s); }
static inline void scr_box(scr *s)
{
    for (int d = 0; d < 3; d++) s->h.lo[d] = 1e30, s->h.hi[d] = -1e30;
    for (int64_t i = 0; i < scr_n(s); i++) for (int d = 0; d < 3; d++) { const double v = s->x[3 * i + d]; if (v < s->h.lo[d]) s->h.lo[d] = v; if (v > s->h.hi[d]) s->h.hi[d] = v; }
}
static inline int scr_save(const char *path, scr *s)   /* 0: written */
{
    const size_t n = (size_t)scr_n(s);
    memcpy(s->h.magic, "synscr1", 8), s->h.version = SCR_VERSION, scr_box(s);
    FILE *f = fopen(path, "wb");
    if (!f) return 1;
    const int ok = fwrite(&s->h, 256, 1, f) == 1 && fwrite(s->x, 12, n, f) == n && fwrite(s->t, 4, n, f) == n && fwrite(s->T, 4, n, f) == n && fwrite(s->ply, 4, n, f) == n
        && fwrite(s->press, 4, n, f) == n && fwrite(s->q, 1, n, f) == n;
    return fclose(f) != 0 || !ok;
}
static inline int scr_load(const char *path, scr *s)   /* 0: read */
{
    memset(s, 0, sizeof *s);
    FILE *f = fopen(path, "rb");
    if (!f) return 1;
    int ok = fread(&s->h, 256, 1, f) == 1 && !memcmp(s->h.magic, "synscr1", 8) && s->h.version == SCR_VERSION && s->h.nu > 1 && s->h.nv > 1 && s->h.nu < (int64_t)1 << 24 && s->h.nv < (int64_t)1 << 20 && !scr_alloc(s);
    const size_t n = ok ? (size_t)scr_n(s) : 0;
    ok = ok && fread(s->x, 12, n, f) == n && fread(s->t, 4, n, f) == n && fread(s->T, 4, n, f) == n && fread(s->ply, 4, n, f) == n && fread(s->press, 4, n, f) == n && fread(s->q, 1, n, f) == n;
    fclose(f);
    if (!ok) scr_free(s);
    return !ok;
}
