# EMG classifier for the STM32F446

Plain C99, float32, no dynamic memory. The same code runs on the PC (to test it
against Python) and on the MCU.

| File | What |
|---|---|
| `emg_classifier.h/.c` | The real-time pipeline: filter → 200 ms ring buffer → 20 features → LDA → majority vote, plus power-on calibration. |
| `emg_model.h` | **Generated** by `ml/export_lda.py`: sizes, class names, filter coefficients, thresholds, LDA weights. |
| `tests/test_emg.c` | Feeds a recorded raw stream through the C code and compares every decision with Python. |

## Re-generate and test

```bash
.venv/bin/python -m ml.export_lda --subject 1 --votes 3   # from the project root
make -C firmware/emg test                                 # must print PASS
```

Last result (subjects 1 and 13, all 6 gestures + rest, 36 000 samples → 717 decisions):
0 raw and 0 voted mismatches, max feature error 8e-6 (relative). RAM: `sizeof(emg_state_t)`
= 7.0 KB (filter state, ring buffer, window scratch, vote, calibration). Model: 0.6 KB of
weights + 0.2 KB filter coefficients. The exported `emg_model.h` is a **pipeline demo**
(subject 1, the best subject); it is not representative of performance.

## Integrating on the STM32 (sketch)

```c
#include "emg_classifier.h"
static emg_state_t emg;
static volatile uint8_t have_sample;
static float sample[EMG_N_CH];

void app_init(void) {
    emg_init(&emg, NULL);            /* NULL = thresholds from emg_model.h            */
    emg_calib_start(&emg);           /* user relaxes ~3.5 s; first 0.5 s is skipped   */
}

/* 1 kHz timer-triggered ADC, DMA complete: only copy, never classify in the ISR. */
void adc_dma_complete_isr(const uint16_t adc[4]) {
    for (int c = 0; c < EMG_N_CH; c++)
        sample[c] = adc_to_input_units(adc[c]);   /* SAME units as the training data! */
    have_sample = 1;
}

void main_loop(void) {
    if (!have_sample) return;
    have_sample = 0;
    int raw, voted;
    if (emg_push_sample(&emg, sample, &raw, &voted, NULL, NULL))
        grip_controller_update(voted);           /* every 50 ms, see sim/controller.py */
    if (calibrating && emg.n_samples >= 3500 && emg_calib_finish(&emg) != 0)
        signal_user_recalibrate();               /* arm not relaxed / electrode off   */
}
```

The motor-control loop (1 kHz, encoders, INA219 current) runs at higher interrupt
priority. Features + LDA every 50 ms cost well under 1 % of the CPU (see
`results/evaluation/summary.md`, section 10). If the main loop can fall behind by
more than one sample, put a small FIFO between the ISR and `emg_push_sample`.

## Not in the C code yet (from the professor review)

- **Grip state machine** (Rest = hold, select-then-lock, release with 4× Open) and
  optional confidence rejection: designed and evaluated in `sim/controller.py` and
  `sim/evaluate_controller.py`; port it to C as `grip_controller_update()`.
- **Lead-off / saturation detection**: ADC near the rails or a flat channel →
  force hold and warn the user.
- **Grip force limit** from INA219 motor current; proportional speed from EMG amplitude.

## Things that bite

- **Units.** The model is only valid for inputs in the units it was trained on.
  The demo model uses BioPatRec's units; our hand must be retrained on our own
  recordings, converted from ADC counts exactly as `adc_to_input_units` does.
- **Class order.** Index → name is `EMG_CLASS_NAMES` (Rest = 0). The export
  reorders sklearn's alphabetical classes; do not reorder by hand.
- **CMSIS-DSP.** To use `arm_biquad_cascade_df1_f32` instead of `emg_filter_step`,
  pass `EMG_SOS_CMSIS` (a1, a2 already negated, as CMSIS expects) and keep one
  state array of 4 × `EMG_N_BIQUADS` floats per channel. Never reset it between windows.
- **Calibration.** `emg_calib_*` only sets the ZC/SSC thresholds from the noise of
  *this* sensor on *this* arm. It does not adapt the LDA to electrodes that moved:
  after putting the electrodes on again, a short retraining (1-2 repetitions per
  class) is the reliable fix. Re-run the calibration each time.
