/* x87 code as the compilers of 1998-2005 made it for games, one timing line
 * each ("name checksum seconds", as tools/bench/ab.mjs --wine reads):
 *
 *   i686-w64-mingw32-gcc -O2 -march=pentium -mfpmath=387 -fno-math-errno fpbench.c -o fpbench.exe
 *   node tools/bench/ab.mjs --wine "fpbench.exe 4" old=WWT=/path/to/old/wwt new=
 *
 * The names ending in 24 run with the control word's precision at 24 bits,
 * which Direct3D sets for the programs it serves, the others at 53 bits,
 * which Windows starts a thread with. The checksums cover every result bit. */

#include <windows.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static LARGE_INTEGER freq;

static double now(void)
{
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / freq.QuadPart;
}

static void control(unsigned short cw)
{
    __asm__ volatile("fldcw %0" : : "m"(cw));
}

static unsigned hash(const void *p, size_t n)
{
    const unsigned char *b = p;
    unsigned h = 2166136261u;
    while (n--) h = (h ^ *b++) * 16777619u;
    return h;
}

static unsigned seed = 1;

static float rnd(void)
{
    seed = seed * 1103515245u + 12345u;
    return (float)((seed >> 8) & 0xffff) / 65536.0f - 0.5f;
}

#define N 1024
typedef struct { float x, y, z; } Vec;
typedef struct { Vec min, max; int valid; } Box;
static Vec in[N], out[N];
static Box boxes[N], sum;

/* Points through a 4x4 matrix with the perspective division. */
static unsigned transform(int n)
{
    static const float m[16] = {0.8f, 0.1f, -0.3f, 0.01f, -0.2f, 0.9f, 0.2f, 0.02f, 0.3f, -0.1f, 0.7f, 0.9f, 1.5f, -2.5f, 3.5f, 4.0f};
    unsigned h = 0;
    while (n--) {
        for (int i = 0; i < N; i++) {
            const Vec *v = &in[i];
            float w = 1.0f / (v->x * m[3] + v->y * m[7] + v->z * m[11] + m[15]);
            out[i].x = (v->x * m[0] + v->y * m[4] + v->z * m[8] + m[12]) * w;
            out[i].y = (v->x * m[1] + v->y * m[5] + v->z * m[9] + m[13]) * w;
            out[i].z = (v->x * m[2] + v->y * m[6] + v->z * m[10] + m[14]) * w;
        }
        h += hash(out, 64);
    }
    return h + hash(out, sizeof out);
}

/* Boxes grown to hold others: a compare and a branch per coordinate. */
static __attribute__((noinline)) Box *grow(Box *a, const Box *b)
{
    if (a->valid && b->valid) {
        if (b->min.x < a->min.x) a->min.x = b->min.x;
        if (b->min.y < a->min.y) a->min.y = b->min.y;
        if (b->min.z < a->min.z) a->min.z = b->min.z;
        if (b->max.x > a->max.x) a->max.x = b->max.x;
        if (b->max.y > a->max.y) a->max.y = b->max.y;
        if (b->max.z > a->max.z) a->max.z = b->max.z;
    } else if (b->valid) {
        *a = *b;
    }
    return a;
}

static unsigned bounds(int n)
{
    unsigned h = 0;
    while (n--) {
        sum.valid = 0;
        for (int i = 0; i < N; i++) grow(&sum, &boxes[(i * 7 + n) & (N - 1)]);
        h = h * 31 + hash(&sum, sizeof sum);
    }
    return h;
}

/* Vectors normalized and reflected through small calls. */
static __attribute__((noinline)) float dot(const Vec *a, const Vec *b)
{
    return a->x * b->x + a->y * b->y + a->z * b->z;
}

static __attribute__((noinline)) void normalize(Vec *v)
{
    float s = dot(v, v);
    if (s > 1e-8f) {
        s = 1.0f / sqrtf(s);
        v->x *= s;
        v->y *= s;
        v->z *= s;
    }
}

static unsigned reflect(int n)
{
    memcpy(out, in, sizeof out);
    while (n--) {
        for (int i = 0; i < N; i++) {
            const Vec *a = &in[(i + 1) & (N - 1)];
            float d = 2.0f * dot(&out[i], a);
            out[i].x -= d * a->x;
            out[i].y -= d * a->y;
            out[i].z -= d * a->z;
            normalize(&out[i]);
        }
    }
    return hash(out, sizeof out);
}

/* Double precision: bodies pulling at each other. */
static unsigned bodies(int n)
{
    static double p[8][3], v[8][3];
    for (int i = 0; i < 8; i++)
        for (int k = 0; k < 3; k++) p[i][k] = in[i * 3 + k].x * 10, v[i][k] = 0;
    while (n--) {
        for (int i = 0; i < 8; i++)
            for (int j = i + 1; j < 8; j++) {
                double d[3], r = 0.01;
                for (int k = 0; k < 3; k++) d[k] = p[i][k] - p[j][k], r += d[k] * d[k];
                double f = 0.001 / (r * sqrt(r));
                for (int k = 0; k < 3; k++) v[i][k] -= d[k] * f, v[j][k] += d[k] * f;
            }
        for (int i = 0; i < 8; i++)
            for (int k = 0; k < 3; k++) p[i][k] += v[i][k] * 0.01;
    }
    return hash(p, sizeof p);
}

/* 8 bytes at a time through the x87 stack, as fast memcpys did: every bit
 * has to arrive. */
static unsigned copy(int n)
{
    static unsigned long long a[N], b[N];
    for (int i = 0; i < N; i++) a[i] = ((unsigned long long)(seed = seed * 1103515245u + 12345u) << 32) | (seed ^ 0x5bd1e995u);
    while (n--) {
        for (int i = 0; i < N; i += 2)
            __asm__ volatile("fildll %2\n\tfildll %3\n\tfistpll %1\n\tfistpll %0" : "=m"(b[i]), "=m"(b[i + 1]) : "m"(a[i]), "m"(a[i + 1]) : "st", "st(1)");
        a[n & (N - 1)] ^= n;
    }
    return hash(b, sizeof b);
}

static void bench(const char *name, unsigned short cw, unsigned (*f)(int), int n)
{
    control(cw);
    double t0 = now();
    unsigned h = f(n);
    double t = now() - t0;
    control(0x27f);
    printf("%-12s %08x %8.3f\n", name, h, t);
}

int main(int argc, char **argv)
{
    int scale = argc > 1 ? atoi(argv[1]) : 1;
    QueryPerformanceFrequency(&freq);
    for (int i = 0; i < N; i++) {
        in[i].x = rnd(), in[i].y = rnd(), in[i].z = rnd();
        boxes[i].min.x = rnd(), boxes[i].min.y = rnd(), boxes[i].min.z = rnd();
        boxes[i].max.x = boxes[i].min.x + 0.1f, boxes[i].max.y = boxes[i].min.y + 0.2f, boxes[i].max.z = boxes[i].min.z + 0.3f;
        boxes[i].valid = 1;
    }
    bench("transform24", 0x07f, transform, 3000 * scale);
    bench("transform53", 0x27f, transform, 3000 * scale);
    bench("bounds24", 0x07f, bounds, 3000 * scale);
    bench("reflect24", 0x07f, reflect, 1500 * scale);
    bench("reflect53", 0x27f, reflect, 1500 * scale);
    bench("bodies53", 0x27f, bodies, 50000 * scale);
    bench("copy", 0x27f, copy, 10000 * scale);
    return 0;
}
