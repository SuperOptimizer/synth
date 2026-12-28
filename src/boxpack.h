/* A box (docs/interfaces.md) as one compressed file, NAME.syn, read crop by crop: its box.txt, then each array in volcomp chunks of 128^3 (nwc's third_party/volcomp), exact but for the picture, whose step the packer is given, and the normals, step 1.
   ph is stored run on through its step and less the box's mean, in 1/512 turn; a box that holds the winding's axis has no such ph and is not packed. T, uv and w are not kept.
     "synbox1\0", int64 text's bytes, int64 arrays; the text; a pk_arr each; the chunks */
#ifndef BOXPACK_H
#define BOXPACK_H
#include "../third_party/volcomp/volcomp.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct { char nm[8]; int32_t dt, bytes; int64_t n[3], index; } pk_arr;   /* index: where the file has its chunks' ends, int64 [chunks + 1], z y x */
typedef struct { char path[900]; pk_arr a[12]; int na; char *txt; } pk_box;
enum { PKD = 128 };
#define PK_NONE (-32768)
#define PK_ONE 512
static int64_t pk_chunks(const pk_arr *a) { int64_t c = 1; for (int i = 0; i < 3; i++) c *= (a->n[i] + PKD - 1) / PKD; return c; }
static int pk_open(pk_box *b, const char *path)   /* 0: read */
{
    char m[8];
    int64_t h[2];
    memset(b, 0, sizeof *b), snprintf(b->path, sizeof b->path, "%s", path);
    FILE *f = fopen(path, "rb");
    if (!f) return 1;
    int bad = fread(m, 1, 8, f) != 8 || memcmp(m, "synbox1", 8) || fread(h, 8, 2, f) != 2 || h[0] < 0 || h[0] > 1 << 20 || h[1] < 1 || h[1] > 12;
    if (!bad) bad = !(b->txt = calloc((size_t)h[0] + 1, 1)) || fread(b->txt, 1, (size_t)h[0], f) != (size_t)h[0] || fread(b->a, sizeof *b->a, (size_t)h[1], f) != (size_t)h[1];
    b->na = bad ? 0 : (int)h[1];
    return fclose(f), bad;
}
static const pk_arr *pk_find(const pk_box *b, const char *nm) { for (int i = 0; i < b->na; i++) if (!strncmp(b->a[i].nm, nm, 8)) return &b->a[i]; return nullptr; }
/* the crop [e] at o of an array, inside it; 0: done */
static int pk_read(const pk_box *b, const char *nm, const int64_t o[3], const int64_t e[3], void *dst)
{
    const pk_arr *a = pk_find(b, nm);
    if (!a) return 1;
    for (int i = 0; i < 3; i++) if (o[i] < 0 || o[i] + e[i] > a->n[i]) return 1;
    const int64_t nc = pk_chunks(a), cy = (a->n[1] + PKD - 1) / PKD, cx = (a->n[2] + PKD - 1) / PKD, w = a->bytes;
    int64_t *ix = malloc(8 * (size_t)(nc + 1));
    uint8_t *v = malloc((size_t)(PKD * PKD * PKD) * (size_t)w), *c = nullptr;
    size_t cap = 0;
    FILE *f = fopen(b->path, "rb");
    int bad = !ix || !v || !f || fseeko(f, a->index, SEEK_SET) || fread(ix, 8, (size_t)(nc + 1), f) != (size_t)(nc + 1);
    for (int64_t z = o[0] / PKD; !bad && z * PKD < o[0] + e[0]; z++) for (int64_t y = o[1] / PKD; !bad && y * PKD < o[1] + e[1]; y++) for (int64_t x = o[2] / PKD; !bad && x * PKD < o[2] + e[2]; x++) {
        const int64_t i = (z * cy + y) * cx + x, q[3] = {z * PKD, y * PKD, x * PKD};
        const size_t l = (size_t)(ix[i + 1] - ix[i]);
        if (ix[i + 1] < ix[i] || l > 1 << 26) { bad = 1; break; }
        if (l > cap) { free(c), cap = l + l / 4; if (!(c = malloc(cap))) { bad = 1; break; } }
        if (!l) memset(v, 0, (size_t)(PKD * PKD * PKD) * (size_t)w);   /* (a chunk the scan does not hold) */
        else bad = fseeko(f, ix[i], SEEK_SET) || fread(c, 1, l, f) != l || volcomp_decode_typed(c, l, v, (size_t)(PKD * PKD * PKD) * (size_t)w, (volcomp_dtype)a->dt) != VOLCOMP_OK;
        int64_t lo[3], hi[3];
        for (int k = 0; k < 3; k++) lo[k] = q[k] > o[k] ? q[k] : o[k], hi[k] = q[k] + PKD < o[k] + e[k] ? q[k] + PKD : o[k] + e[k];
        for (int64_t zz = lo[0]; !bad && zz < hi[0]; zz++) for (int64_t yy = lo[1]; yy < hi[1]; yy++)
            memcpy((uint8_t *)dst + (((zz - o[0]) * e[1] + yy - o[1]) * e[2] + lo[2] - o[2]) * w, v + (((zz - q[0]) * PKD + yy - q[1]) * PKD + lo[2] - q[2]) * w, (size_t)((hi[2] - lo[2]) * w));
    }
    if (f) fclose(f);
    return free(ix), free(v), free(c), bad;
}
#endif
