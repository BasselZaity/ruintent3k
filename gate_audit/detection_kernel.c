
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define AUDITORS 3
#define RATES 2
#define MONITORS (1 + AUDITORS * RATES)
#define SCENARIOS 4

typedef struct { uint64_t a, b; } Rng;
typedef struct { int n; const double *conf; const uint8_t *accept; const uint8_t *flag[AUDITORS]; } Pool;

static inline uint64_t next(Rng *r) {
    uint64_t x = r->a, y = r->b;
    r->a = y;
    x ^= x << 23;
    r->b = x ^ y ^ (x >> 17) ^ (y >> 26);
    return r->b + y;
}
static inline double unit(Rng *r) { return (next(r) >> 11) * 0x1.0p-53; }
static inline int below(Rng *r, int n) { return (int)(((next(r) >> 32) * (uint64_t)n) >> 32); }

static int compare(const void *p, const void *q) {
    double a = *(const double *)p, b = *(const double *)q;
    return (a > b) - (a < b);
}
static double quantile(double *v, int n, double q) {
    qsort(v, n, sizeof(double), compare);
    double k = q * (n - 1);
    int i = (int)k;
    return i + 1 < n ? v[i] + (k - i) * (v[i + 1] - v[i]) : v[n - 1];
}

typedef struct { double mean, scale, center[AUDITORS]; } Fit;

static Fit fit(const Pool *p, const int *idx, int n) {
    Fit f;
    double s = 0, s2 = 0;
    int accepted = 0, flags[AUDITORS] = {0};
    for (int i = 0; i < n; i++) {
        int k = idx[i];
        s += p->conf[k];
        s2 += p->conf[k] * p->conf[k];
        if (p->accept[k]) {
            accepted++;
            for (int a = 0; a < AUDITORS; a++) flags[a] += p->flag[a][k];
        }
    }
    f.mean = s / n;
    double sd = sqrt(fmax(s2 / n - f.mean * f.mean, 0));
    f.scale = 1 / fmax(sd, 0.02);
    for (int a = 0; a < AUDITORS; a++) f.center[a] = (flags[a] + 0.5) / (accepted + 1.0) + 0.025;
    return f;
}

typedef struct { const int *in; int n_in; const int *tier[3]; int n_tier[3]; } Stream;

static inline int draw(const Stream *s, int scenario, int shifted, Rng *r) {
    if (shifted && scenario && unit(r) < 0.3) {
        int t = scenario == 3 ? below(r, 3) : scenario;
        return s->tier[t][below(r, s->n_tier[t])];
    }
    return s->in[below(r, s->n_in)];
}

static double run(const Pool *p, const Stream *s, const Fit *f, int monitor, const double *rates, int scenario,
                  int n_pre, int n, const double *limits, double *alarms, int n_limits, Rng *r) {
    double stat = 0, peak = 0;
    for (int l = 0; l < n_limits; l++) alarms[l] = INFINITY;
    if (monitor == 0) {
        for (int t = 1; t <= n; t++) {
            int k = draw(s, scenario, t > n_pre, r);
            stat += (f->mean - p->conf[k]) * f->scale - 0.25;
            if (stat < 0) stat = 0;
            if (stat > peak) {
                peak = stat;
                for (int l = 0; l < n_limits; l++) if (stat > limits[l] && isinf(alarms[l])) alarms[l] = t;
            }
        }
        return peak;
    }
    int a = (monitor - 1) / RATES;
    double lg = log1p(-rates[(monitor - 1) % RATES]);
    double t = 0;
    while (1) {
        t += floor(log(1 - unit(r)) / lg) + 1;
        if (t > n) return peak;
        int k = draw(s, scenario, t > n_pre, r);
        if (!p->accept[k]) continue;
        stat += p->flag[a][k] - f->center[a];
        if (stat < 0) stat = 0;
        if (stat > peak) {
            peak = stat;
            for (int l = 0; l < n_limits; l++) if (stat > limits[l] && isinf(alarms[l])) alarms[l] = t;
        }
    }
}

static void shuffle(int *v, int n, Rng *r) {
    for (int i = n - 1; i > 0; i--) { int j = below(r, i + 1), x = v[i]; v[i] = v[j]; v[j] = x; }
}

void run_case(int n, const double *conf, const uint8_t *accept, const uint8_t *flags, int *groups, const int *sizes,
              const double *rates, int n_pre, int n_post, int folds, int fold_reps, int match_reps, int reps,
              uint64_t seed, double *out) {
    Rng r = {seed * 0x9E3779B97F4A7C15ULL + 1, seed ^ 0xD1B54A32D192ED03ULL};
    for (int i = 0; i < 20; i++) next(&r);
    Pool p = {n, conf, accept, {flags, flags + n, flags + 2 * n}};
    int *start[4], total = n_pre + n_post;
    for (int g = 0, o = 0; g < 4; o += sizes[g++]) { start[g] = groups + o; shuffle(start[g], sizes[g], &r); }
    int half = sizes[0] / 2;
    int *calib = start[0];
    Stream live = {start[0] + half, sizes[0] - half, {0}, {0}};
    for (int g = 1; g < 4; g++) { live.tier[g - 1] = start[g] + sizes[g] / 2; live.n_tier[g - 1] = sizes[g] - sizes[g] / 2; }
    Fit whole = fit(&p, calib, half);
    double limits[MONITORS][2], dummy[2];
    double *peaks = malloc(sizeof(double) * folds * fold_reps * MONITORS), *base = malloc(sizeof(double) * match_reps);
    int *copy = malloc(sizeof(int) * half);
    memcpy(copy, calib, sizeof(int) * half);
    for (int f = 0; f < folds; f++) {
        shuffle(copy, half, &r);
        Fit part = fit(&p, copy, half / 2);
        Stream held = {copy + half / 2, half - half / 2, {0}, {0}};
        for (int m = 0; m < MONITORS; m++)
            for (int i = 0; i < fold_reps; i++)
                peaks[(m * folds + f) * fold_reps + i] = run(&p, &held, &part, m, rates, 0, total, total, dummy, dummy, 0, &r);
    }
    for (int m = 0; m < MONITORS; m++) {
        limits[m][0] = fmax(quantile(peaks + m * folds * fold_reps, folds * fold_reps, 0.95), 1e-9);
        for (int i = 0; i < match_reps; i++) base[i] = run(&p, &live, &whole, m, rates, 0, total, total, dummy, dummy, 0, &r);
        limits[m][1] = quantile(base, match_reps, 0.95);
        for (int s = 0; s < SCENARIOS; s++)
            for (int i = 0; i < reps; i++) {
                double alarms[2];
                run(&p, &live, &whole, m, rates, s, n_pre, total, limits[m], alarms, 2, &r);
                for (int l = 0; l < 2; l++) out[((m * 2 + l) * SCENARIOS + s) * reps + i] = alarms[l];
            }
    }
    free(peaks); free(base); free(copy);
}
