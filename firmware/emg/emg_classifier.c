/*
 * EMG gesture classifier, see emg_classifier.h. Every step mirrors the
 * Python reference (ml/preprocess.py, ml/features.py, ml/evaluate.py) so the
 * test in tests/ can compare them decision by decision.
 */
#include <math.h>
#include <string.h>
#include "emg_classifier.h"

void emg_init(emg_state_t *s, const float *thr)
{
    memset(s, 0, sizeof(*s));
    for (int c = 0; c < EMG_N_CH; c++)
        s->thr[c] = thr ? thr[c] : EMG_DEFAULT_THR[c];
    s->calib_n = UINT32_MAX;  /* calibration off */
}

/* One sample through the biquad cascade, Direct Form I:
 *   y = b0 x + b1 x1 + b2 x2 - a1 y1 - a2 y2
 * Coefficients are stored as {b0, b1, b2, a1, a2} (scipy's signs). For
 * CMSIS-DSP arm_biquad_cascade_df1_f32 use EMG_SOS_CMSIS (a1, a2 negated). */
float emg_filter_step(float st[EMG_N_BIQUADS][4], float x)
{
    for (int k = 0; k < EMG_N_BIQUADS; k++) {
        const float *c = EMG_SOS[k];
        float *z = st[k];
        float y = c[0] * x + c[1] * z[0] + c[2] * z[1] - c[3] * z[2] - c[4] * z[3];
        z[1] = z[0]; z[0] = x;
        z[3] = z[2]; z[2] = y;
        x = y;  /* output of this stage feeds the next */
    }
    return x;
}

/* Feature order: MAV ch1..4, RMS ch1..4, WL ch1..4, ZC ch1..4, SSC ch1..4. */
void emg_features(const float win[EMG_N_CH][EMG_WIN], const float thr[EMG_N_CH],
                  float f[EMG_N_FEAT])
{
    for (int c = 0; c < EMG_N_CH; c++) {
        const float *x = win[c];
        float sabs = 0.f, ssq = 0.f, wl = 0.f;
        int zc = 0, ssc = 0;
        for (int i = 0; i < EMG_WIN; i++) {
            sabs += fabsf(x[i]);
            ssq += x[i] * x[i];
        }
        for (int i = 0; i < EMG_WIN - 1; i++) {
            float d = x[i + 1] - x[i];
            wl += fabsf(d);
            if (x[i] * x[i + 1] < 0.f && fabsf(d) >= thr[c]) zc++;
        }
        for (int i = 1; i < EMG_WIN - 1; i++) {
            float left = x[i] - x[i - 1], right = x[i + 1] - x[i];
            if (left * right < 0.f && (fabsf(left) >= thr[c] || fabsf(right) >= thr[c])) ssc++;
        }
        f[0 * EMG_N_CH + c] = sabs / EMG_WIN;
        f[1 * EMG_N_CH + c] = sqrtf(ssq / EMG_WIN);
        f[2 * EMG_N_CH + c] = wl;
        f[3 * EMG_N_CH + c] = (float)zc;
        f[4 * EMG_N_CH + c] = (float)ssc;
    }
}

/* LDA with the feature scaling already folded into W and b. */
int emg_lda(const float f[EMG_N_FEAT], float scores[EMG_N_CLASSES])
{
    int best = 0;
    float local[EMG_N_CLASSES];
    float *sc = scores ? scores : local;
    for (int k = 0; k < EMG_N_CLASSES; k++) {
        float acc = EMG_LDA_B[k];
        for (int j = 0; j < EMG_N_FEAT; j++) acc += EMG_LDA_W[k][j] * f[j];
        sc[k] = acc;
        if (acc > sc[best]) best = k;
    }
    return best;
}

/* Causal majority vote over the last EMG_VOTE_N decisions; ties go to the
 * most recent of the tied classes (same rule as ml/evaluate.py causal_vote). */
int emg_vote(emg_state_t *s, int decision)
{
    s->votes[s->vote_pos] = (int8_t)decision;
    s->vote_pos = (uint8_t)((s->vote_pos + 1) % EMG_VOTE_N);
    if (s->vote_count < EMG_VOTE_N) s->vote_count++;

    int counts[EMG_N_CLASSES] = {0}, top = 0;
    for (int i = 0; i < s->vote_count; i++) {
        int v = s->votes[(s->vote_pos - 1 - i + 2 * EMG_VOTE_N) % EMG_VOTE_N];
        if (++counts[v] > top) top = counts[v];
    }
    for (int i = 0; i < s->vote_count; i++) {  /* newest first */
        int v = s->votes[(s->vote_pos - 1 - i + 2 * EMG_VOTE_N) % EMG_VOTE_N];
        if (counts[v] == top) return v;
    }
    return decision;
}

void emg_calib_start(emg_state_t *s)
{
    memset(s->calib_sumsq, 0, sizeof(s->calib_sumsq));
    s->calib_n = 0;
    s->calib_skip = EMG_FS / 2;   /* ignore 0.5 s: filter start-up / settling */
}

int emg_calib_finish(emg_state_t *s)
{
    if (s->calib_n == 0 || s->calib_n == UINT32_MAX) { s->calib_n = UINT32_MAX; return -1; }
    float thr[EMG_N_CH];
    for (int c = 0; c < EMG_N_CH; c++) {
        thr[c] = EMG_THRESH_K * (float)sqrt(s->calib_sumsq[c] / s->calib_n);
        if (thr[c] > EMG_CALIB_MAX_RATIO * EMG_DEFAULT_THR[c] || thr[c] <= 0.f) {
            s->calib_n = UINT32_MAX;
            return -1;                /* implausible: keep the old thresholds */
        }
    }
    memcpy(s->thr, thr, sizeof(thr));
    s->calib_n = UINT32_MAX;
    return 0;
}

int emg_push_sample(emg_state_t *s, const float x[EMG_N_CH], int *raw_class, int *voted_class,
                    float features[EMG_N_FEAT], float scores[EMG_N_CLASSES])
{
    uint32_t pos = s->n_samples % EMG_WIN;
    int calib = s->calib_n != UINT32_MAX;
    if (calib && s->calib_skip) { s->calib_skip--; calib = 0; }
    for (int c = 0; c < EMG_N_CH; c++) {
        float y = emg_filter_step(s->biquad[c], x[c]);
        s->ring[c][pos] = y;
        if (calib) s->calib_sumsq[c] += (double)y * y;
    }
    if (calib) s->calib_n++;
    s->n_samples++;

    /* A decision when the first window is full, then every EMG_STEP samples. */
    if (s->n_samples < EMG_WIN || (s->n_samples - EMG_WIN) % EMG_STEP != 0) return 0;

    /* Unroll the ring buffer into time order (oldest first). */
    uint32_t oldest = s->n_samples % EMG_WIN;
    for (int c = 0; c < EMG_N_CH; c++)
        for (int i = 0; i < EMG_WIN; i++) s->win[c][i] = s->ring[c][(oldest + i) % EMG_WIN];

    float f_local[EMG_N_FEAT];
    float *f = features ? features : f_local;
    emg_features((const float (*)[EMG_WIN])s->win, s->thr, f);
    int k = emg_lda(f, scores);
    int v = emg_vote(s, k);
    if (raw_class) *raw_class = k;
    if (voted_class) *voted_class = v;
    return 1;
}
