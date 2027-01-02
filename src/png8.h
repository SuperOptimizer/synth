/* png8.h: 8-bit grey PNGs, read and written, and a line of small letters for a margin. Needs die-free callers only for zlib. */
#pragma once
[[noreturn]] static void die(const char *a, const char *b) { fprintf(stderr, "%s%s%s\n", a, b ? ": " : "", b ? b : ""); exit(1); }
static void png_chunk(FILE *f, const char *k, const uint8_t *p, uint32_t n)
{
    uint8_t b[8] = {(uint8_t)(n >> 24), (uint8_t)(n >> 16), (uint8_t)(n >> 8), (uint8_t)n}; memcpy(b + 4, k, 4); uLong c = crc32(crc32(0, nullptr, 0), b + 4, 4); if (n) c = crc32(c, p, n);
    const uint8_t e[4] = {(uint8_t)(c >> 24), (uint8_t)(c >> 16), (uint8_t)(c >> 8), (uint8_t)c}; if (fwrite(b, 1, 8, f) != 8 || (n && fwrite(p, 1, n, f) != n) || fwrite(e, 1, 4, f) != 4) die("cannot write a PNG", nullptr);
}
[[maybe_unused]] static void png_write(const char *nm, const uint8_t *u, int64_t w, int64_t h)
{
    FILE *f = fopen(nm, "wb"); if (!f) die("cannot open", nm);
    fwrite("\x89PNG\r\n\x1a\n", 1, 8, f); const uint8_t H[13] = {(uint8_t)(w >> 24), (uint8_t)(w >> 16), (uint8_t)(w >> 8), (uint8_t)w, (uint8_t)(h >> 24), (uint8_t)(h >> 16), (uint8_t)(h >> 8), (uint8_t)h, 8, 0, 0, 0, 0}; png_chunk(f, "IHDR", H, 13);
    enum { Z = 1 << 20 }; uint8_t *z = malloc(Z), *r = malloc((size_t)w + 1); z_stream s = {0}; if (!z || !r || deflateInit(&s, 6) != Z_OK) die("no memory", nullptr);
    s.next_out = z, s.avail_out = Z;
    for (int64_t y = 0; y <= h; y++) {   /* each row less the one above it */
        if (y < h) { r[0] = 2; for (int64_t x = 0; x < w; x++) r[x + 1] = (uint8_t)(u[y * w + x] - (y ? u[(y - 1) * w + x] : 0)); s.next_in = r, s.avail_in = (uInt)w + 1; }
        for (int e = Z_OK; s.avail_in || (y == h && e != Z_STREAM_END);) { e = deflate(&s, y == h ? Z_FINISH : Z_NO_FLUSH); if (!s.avail_out || e == Z_STREAM_END) png_chunk(f, "IDAT", z, (uint32_t)(Z - s.avail_out)), s.next_out = z, s.avail_out = Z; }
    }
    deflateEnd(&s), free(z), free(r), png_chunk(f, "IEND", nullptr, 0); if (fclose(f)) die("cannot write", nm);
}
[[maybe_unused]] static uint8_t *png_read(const char *nm, int64_t *w, int64_t *h)
{
    FILE *f = fopen(nm, "rb"); uint8_t b[8]; if (!f) die("cannot open", nm);
    if (fread(b, 1, 8, f) != 8 || memcmp(b, "\x89PNG\r\n\x1a\n", 8)) die("no PNG", nm);
    uint8_t *z = nullptr, *o = nullptr; size_t nz = 0; *w = *h = 0;
    while (fread(b, 1, 8, f) == 8) {
        const size_t n = (size_t)b[0] << 24 | (size_t)b[1] << 16 | (size_t)b[2] << 8 | b[3]; uint8_t c[4];
        if (!memcmp(b + 4, "IHDR", 4)) { uint8_t H[13]; if (n != 13 || fread(H, 1, 13, f) != 13 || H[8] != 8 || H[9] || H[12]) die("not a plain 8-bit grey PNG", nm); *w = (int64_t)H[0] << 24 | H[1] << 16 | H[2] << 8 | H[3], *h = (int64_t)H[4] << 24 | H[5] << 16 | H[6] << 8 | H[7]; }
        else if (!memcmp(b + 4, "IDAT", 4)) { if (!(z = realloc(z, nz + n + 1)) || fread(z + nz, 1, n, f) != n) die("a broken PNG", nm); nz += n; }
        else if (fseek(f, (long)n, SEEK_CUR)) die("a broken PNG", nm);
        if (fread(c, 1, 4, f) != 4) die("a broken PNG", nm);
    }
    fclose(f); if (*w < 1 || *h < 1 || *w > 1 << 20 || *h > 1 << 20) die("a PNG of no size", nm);
    const size_t W = (size_t)*w, N = (W + 1) * (size_t)*h; uint8_t *r = malloc(N); uLongf m = 0; if (!r) die("no memory", nullptr);
    z_stream s = {0}; if (inflateInit(&s) != Z_OK) die("no memory", nullptr);
    for (size_t i = 0; m < N;) { if (!s.avail_in && i < nz) { const size_t q = nz - i > 1 << 30 ? 1 << 30 : nz - i; s.next_in = z + i, s.avail_in = (uInt)q, i += q; } const size_t q = N - m > 1 << 30 ? 1 << 30 : N - m; s.next_out = r + m, s.avail_out = (uInt)q; const int e = inflate(&s, Z_NO_FLUSH); m += q - s.avail_out; if (e == Z_STREAM_END) break; if (e != Z_OK) die("a broken PNG", nm); }
    inflateEnd(&s), free(z); if (m != N || !(o = malloc(W * (size_t)*h))) die("a broken PNG", nm);
    for (size_t y = 0; y < (size_t)*h; y++) { const uint8_t *q = r + y * (W + 1); uint8_t *p = o + y * W; const uint8_t *up = y ? p - W : nullptr; for (size_t x = 0; x < W; x++) { const int a = x ? p[x - 1] : 0, c = up ? up[x] : 0, d = x && up ? up[x - 1] : 0; int g = 0; switch (q[0]) { case 1: g = a; break; case 2: g = c; break; case 3: g = (a + c) / 2; break; case 4: { const int e = a + c - d, i = abs(e - a), j = abs(e - c), k = abs(e - d); g = i <= j && i <= k ? a : j <= k ? c : d; } } p[x] = (uint8_t)(q[x + 1] + g); } }
    free(r); return o;
}
/* 5 x 7, one byte a column, lowest bit on top, from the space on */
static const uint8_t FONT5[95][5] = {{0, 0, 0, 0, 0}, {0, 0, 95, 0, 0}, {0, 7, 0, 7, 0}, {20, 127, 20, 127, 20}, {36, 42, 127, 42, 18}, {35, 19, 8, 100, 98}, {54, 73, 85, 34, 80}, {0, 5, 3, 0, 0}, {0, 28, 34, 65, 0}, {0, 65, 34, 28, 0}, {20, 8, 62, 8, 20}, {8, 8, 62, 8, 8}, {0, 80, 48, 0, 0}, {8, 8, 8, 8, 8}, {0, 96, 96, 0, 0}, {32, 16, 8, 4, 2},
    {62, 81, 73, 69, 62}, {0, 66, 127, 64, 0}, {66, 97, 81, 73, 70}, {33, 65, 69, 75, 49}, {24, 20, 18, 127, 16}, {39, 69, 69, 69, 57}, {60, 74, 73, 73, 48}, {1, 113, 9, 5, 3}, {54, 73, 73, 73, 54}, {6, 73, 73, 41, 30}, {0, 54, 54, 0, 0}, {0, 86, 54, 0, 0}, {8, 20, 34, 65, 0}, {20, 20, 20, 20, 20}, {0, 65, 34, 20, 8}, {2, 1, 81, 9, 6},
    {50, 73, 121, 65, 62}, {126, 17, 17, 17, 126}, {127, 73, 73, 73, 54}, {62, 65, 65, 65, 34}, {127, 65, 65, 34, 28}, {127, 73, 73, 73, 65}, {127, 9, 9, 9, 1}, {62, 65, 73, 73, 122}, {127, 8, 8, 8, 127}, {0, 65, 127, 65, 0}, {32, 64, 65, 63, 1}, {127, 8, 20, 34, 65}, {127, 64, 64, 64, 64}, {127, 2, 12, 2, 127}, {127, 4, 8, 16, 127}, {62, 65, 65, 65, 62},
    {127, 9, 9, 9, 6}, {62, 65, 81, 33, 94}, {127, 9, 25, 41, 70}, {70, 73, 73, 73, 49}, {1, 1, 127, 1, 1}, {63, 64, 64, 64, 63}, {31, 32, 64, 32, 31}, {63, 64, 56, 64, 63}, {99, 20, 8, 20, 99}, {7, 8, 112, 8, 7}, {97, 81, 73, 69, 67}, {0, 127, 65, 65, 0}, {2, 4, 8, 16, 32}, {0, 65, 65, 127, 0}, {4, 2, 1, 2, 4}, {64, 64, 64, 64, 64},
    {0, 1, 2, 4, 0}, {32, 84, 84, 84, 120}, {127, 72, 68, 68, 56}, {56, 68, 68, 68, 32}, {56, 68, 68, 72, 127}, {56, 84, 84, 84, 24}, {8, 126, 9, 1, 2}, {12, 82, 82, 82, 62}, {127, 8, 4, 4, 120}, {0, 68, 125, 64, 0}, {32, 64, 68, 61, 0}, {127, 16, 40, 68, 0}, {0, 65, 127, 64, 0}, {124, 4, 24, 4, 120}, {124, 8, 4, 4, 120}, {56, 68, 68, 68, 56},
    {124, 20, 20, 20, 8}, {8, 20, 20, 24, 124}, {124, 8, 4, 4, 8}, {72, 84, 84, 84, 32}, {4, 63, 68, 64, 32}, {60, 64, 64, 32, 124}, {28, 32, 64, 32, 28}, {60, 64, 48, 64, 60}, {68, 40, 16, 40, 68}, {12, 80, 80, 80, 60}, {68, 100, 84, 76, 68}, {0, 8, 54, 65, 0}, {0, 0, 127, 0, 0}, {0, 65, 54, 8, 0}, {8, 4, 8, 16, 8}};
[[maybe_unused]] static void png_text(uint8_t *o, int64_t w, int64_t h, int64_t x, int64_t y, int s, const char *t)
{
    for (; *t; t++, x += 6 * s) { const int c = (unsigned char)*t; if (c < 32 || c > 126) continue; for (int i = 0; i < 5; i++) for (int j = 0; j < 7; j++) if (FONT5[c - 32][i] >> j & 1) for (int a = 0; a < s; a++) for (int b = 0; b < s; b++) { const int64_t X = x + i * s + a, Y = y + j * s + b; if (X >= 0 && X < w && Y >= 0 && Y < h) o[Y * w + X] = 0; } }
}
