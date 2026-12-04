/*
 * PC test: run the C pipeline on the raw test stream and compare every
 * decision with the Python reference written by ml/export_lda.py.
 *
 *   make -C firmware/emg test
 *
 * Pass criteria: features within 1e-3 relative (MAV, RMS, WL) or 1 count
 * (ZC, SSC: a float32 vs float64 rounding can flip a value sitting exactly
 * on the threshold), and identical raw and voted class for every decision.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "../emg_classifier.h"

static void *load(const char *path, size_t elem, size_t *n)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s (run: .venv/bin/python -m ml.export_lda)\n", path); exit(2); }
    fseek(f, 0, SEEK_END);
    long bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *buf = malloc((size_t)bytes);
    if (fread(buf, 1, (size_t)bytes, f) != (size_t)bytes) { fprintf(stderr, "short read %s\n", path); exit(2); }
    fclose(f);
    *n = (size_t)bytes / elem;
    return buf;
}

int main(void)
{
    size_t n_in, n_f, n_s, n_c;
    float *in = load("tests/vectors/input.f32", sizeof(float), &n_in);
    float *feat = load("tests/vectors/features.f32", sizeof(float), &n_f);
    float *scores = load("tests/vectors/scores.f32", sizeof(float), &n_s);
    int32_t *cls = load("tests/vectors/classes.i32", sizeof(int32_t), &n_c);
    size_t n_samples = n_in / EMG_N_CH, n_dec = n_c / 2;

    static emg_state_t st;
    emg_init(&st, NULL);
    size_t d = 0, raw_bad = 0, vote_bad = 0, feat_bad = 0;
    double max_rel = 0, max_score_rel = 0;
    for (size_t i = 0; i < n_samples; i++) {
        int k, v;
        float f[EMG_N_FEAT], s[EMG_N_CLASSES];
        if (!emg_push_sample(&st, &in[i * EMG_N_CH], &k, &v, f, s)) continue;
        if (d >= n_dec) { fprintf(stderr, "more decisions than expected\n"); return 1; }
        for (int j = 0; j < EMG_N_FEAT; j++) {
            float ref = feat[d * EMG_N_FEAT + j];
            int is_count = j >= 3 * EMG_N_CH;
            double err = fabs((double)f[j] - ref);
            if (is_count) { if (err > 1.0) feat_bad++; }
            else {
                double rel = err / (fabs(ref) + 1e-12);
                if (rel > max_rel) max_rel = rel;
                if (rel > 1e-3) feat_bad++;
            }
        }
        for (int c = 0; c < EMG_N_CLASSES; c++) {
            double ref = scores[d * EMG_N_CLASSES + c];
            double rel = fabs(s[c] - ref) / (fabs(ref) + 1.0);
            if (rel > max_score_rel) max_score_rel = rel;
        }
        if (k != cls[2 * d]) raw_bad++;
        if (v != cls[2 * d + 1]) vote_bad++;
        d++;
    }
    printf("samples %zu, decisions %zu (expected %zu)\n", n_samples, d, n_dec);
    printf("features out of tolerance: %zu   max relative error (MAV/RMS/WL): %.2e\n", feat_bad, max_rel);
    printf("max relative score error: %.2e\n", max_score_rel);
    printf("raw class mismatches: %zu   voted class mismatches: %zu   (vote length %d)\n",
           raw_bad, vote_bad, EMG_VOTE_N);
    int ok = d == n_dec && feat_bad == 0 && raw_bad == 0 && vote_bad == 0;
    printf("%s\n", ok ? "PASS: C pipeline matches Python" : "FAIL");
    printf("emg_state_t size: %zu bytes RAM\n", sizeof(emg_state_t));
    free(in); free(feat); free(scores); free(cls);
    return ok ? 0 : 1;
}
