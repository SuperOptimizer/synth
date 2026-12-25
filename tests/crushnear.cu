/* crushnear.cu: the closest places of crush (all its bounds rest on them) against a fine sampling, in f64: the place lies in the triangle, by the shares given, and no sampled place is nearer. exit 1: wrong */
#define main crush_main
#include "../src/crush.cu"
#undef main
static uint64_t r_ = 7;
static double r1(double a, double b) { r_ += 0x9E3779B97F4A7C15ull; uint64_t z = r_; z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ull, z = (z ^ z >> 27) * 0x94D049BB133111EBull, z ^= z >> 31; return a + (b - a) * (double)(z >> 11) * 0x1p-53; }
static v3 near_(v3 c, double r) { return V((float)(c.x + r1(-r, r)), (float)(c.y + r1(-r, r)), (float)(c.z + r1(-r, r))); }
static double off(const v3 *p, const double *w, int n)   /* length of the sum of w p */
{
    double s[3] = {0, 0, 0};
    for (int i = 0; i < n; i++) s[0] += w[i] * p[i].x, s[1] += w[i] * p[i].y, s[2] += w[i] * p[i].z;
    return sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
}
int main(void)
{
    enum { N = 20000, M = 24 };
    int bad = 0, in = 0;
    const double eps = 3e-5;   /* mm: places up to 40 mm in f32 */
    for (int t = 0; t < N; t++) {
        const v3 o = near_(V(0, 0, 0), 40), a = near_(o, .3), b = near_(o, .3), c = near_(o, .3), p = near_(o, .3);
        const v3 pt[4] = {p, a, b, c};
        float w[3], s, u;
        const v3 at = tri_near(p, a, b, c, w), to[4] = {at, a, b, c};
        const double W[4] = {-1, w[0], w[1], w[2]}, d = off(pt, W, 4);
        int wrong = !(w[0] >= -1e-5f && w[1] >= -1e-5f && w[2] >= -1e-5f && fabsf(w[0] + w[1] + w[2] - 1) < 1e-5f) || off(to, W, 4) > eps;   /* the place is not where the shares say */
        in += w[0] > .01f && w[1] > .01f && w[2] > .01f;
        for (int i = 0; i <= M && !wrong; i++) for (int j = 0; i + j <= M; j++) { const double S[4] = {-1, 1 - (double)(i + j) / M, (double)i / M, (double)j / M}; wrong |= off(pt, S, 4) < d - eps; }
        const v3 g = seg_near(p, a, b, c, &s, &u), sg[4] = {p, a, b, c}, ends[2] = {g, V(0, 0, 0)};
        const double G[4] = {s - 1, -s, 1 - u, u}, one[2] = {1, 0}, dg = off(sg, G, 4);
        wrong |= s < 0 || s > 1 || u < 0 || u > 1 || fabs(off(ends, one, 2) - dg) > eps;
        for (int i = 0; i <= M && !wrong; i++) for (int j = 0; j <= M; j++) { const double x = (double)i / M, y = (double)j / M, S[4] = {x - 1, -x, 1 - y, y}; wrong |= off(sg, S, 4) < dg - eps; }
        bad += wrong;
    }
    printf("crushnear: %d triangles and pairs of edges, %d places inside the triangle, %d wrong\n", N, in, bad);
    return bad != 0;
}
