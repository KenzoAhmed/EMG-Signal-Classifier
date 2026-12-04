# Datasets

Both are public 4-channel forearm sEMG datasets used to develop the pipeline before recording our own data.
Models trained here will NOT transfer to our sensor (different electrodes, gain, placement); they are for
building and validating the pipeline only.

## 1. `zenodo_4ch_gestures/` (main dataset — closest to our hardware)
- Source: Zenodo "EMG hand gesture dataset" v2.0, https://zenodo.org/records/7637557 (CC BY 4.0),
  zip md5 `a60e307a64f3065d4e00f17d1b212019` (verified).
- Paper: Toro-Ossaba et al., "LSTM Recurrent Neural Network for Hand Gesture Recognition Using EMG Signals",
  Appl. Sci. 2022, 12, 9700. Real-time accuracy reported: 87 ± 7 % (the 99 % offline figure used a random
  shuffle of windows, i.e. leaky).
- Hardware: custom 4-channel armband, **dry electrodes**, microcontroller ADC, **fs = 1 kHz**.
- 8 healthy subjects, 20–30 y. `raw/subject N/{0..4}.txt`: tab-separated, 4 columns (channels), ~20 000 rows.
- Gestures (paper Fig. 1 order): open hand, power grip, pinch grip, point to, rock.
  **File-to-gesture mapping 0–4 is not stated** — assumed to follow that order; file 0 is near rest amplitude.
- Structure: each file is ONE sustained ~20 s contraction. No repetitions, no rest, no transitions.
  → evaluate with time-block splits (with a gap), not random windows.

## 2. `biopatrec_10mov4ch/` (second dataset — proper evaluation)
- Source: BioPatRec data repository, session "10mov4chForearmUntargeted",
  https://github.com/biopatrec/biopatrec/tree/Data_Repository/10mov4chForearmUntargeted
  (Ortiz-Catalan et al., Source Code Biol. Med. 2013).
- Hardware: MyoAmpF4F2 (in-house), 4 bipolar disposable Ag/AgCl electrodes (gel), untargeted,
  equally spaced around the proximal third of the forearm; HP 20 Hz, LP 400 Hz, 50 Hz notch; 14-bit; **fs = 2 kHz**.
- 20 subjects (`raw/1.mat` … `raw/20.mat`), non-amputees; details in `raw/Subjects Info.xlsx`.
- Each file: struct `recSession` with `sF=2000`, `nM=10`, `nR=3`, `cT=3`, `rT=3`, `nCh=4`,
  `tdata` of shape **(36000 samples, 4 channels, 10 movements)**.
- Movements (`recSession.mov`): Open Hand, Close Hand, Flex Hand, Extend Hand, Pronation, Supination,
  Side Grip, Fine Grip, Agree, Pointer.
- Timing per movement (verified on the envelope): contraction 0–3 s, rest 3–6 s, ×3 repetitions.
  → rest class can be cut from the rest periods; supports leave-one-repetition-out and leave-one-subject-out.
- Plan: downsample to 1 kHz to match our acquisition rate; trim onset/offset of each contraction
  (reaction time) before windowing.
