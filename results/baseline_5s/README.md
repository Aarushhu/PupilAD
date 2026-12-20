# Earlier results with the 5 s baseline

These are the digit span (ds003838) and LC Effort Index results from 19–20 Dec 2026, when the
baseline was the 5 s before the first digit (with the 2.3 mm small-baseline rule). The 5 s window
also covered about 2 s of the memorize/listen instruction, so on 20 Dec 2026 it was changed to the
3 s baseline period of the experiment (Pavlov et al., 2022). The current 3 s results are in
[`../ds003838/`](../ds003838/) and [`../lcei/`](../lcei/). All three versions (0.5 s, 5 s, 3 s) are
compared in [`docs/methods_ds003838.md`](../../docs/methods_ds003838.md).

To reproduce these files, set `BASELINE_S = 5.0` in `src/pupilad/ds003838/preprocess.py` and rerun
`make preprocess quality-table features validate lcei`. The rerun overwrites the current results, so
copy them elsewhere first.
