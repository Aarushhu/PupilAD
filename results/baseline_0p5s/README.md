# Earlier results with the 0.5 s baseline

These are the digit span (ds003838) and LC Effort Index results from before the baseline was
changed from 0.5 s to 5 s on 19 Dec 2026 (and then to 3 s on 20 Dec 2026). They are kept so every
version can be reported. The current 3 s results are in [`../ds003838/`](../ds003838/) and
[`../lcei/`](../lcei/), the 5 s results are in [`../baseline_5s/`](../baseline_5s/), and all three
versions are compared in [`docs/methods_ds003838.md`](../../docs/methods_ds003838.md).

To reproduce these files, set `BASELINE_S = 0.5` in `src/pupilad/ds003838/preprocess.py` and rerun
`make preprocess features validate lcei`. This was checked on 20 Dec 2026: the statistics matched
apart from rounding. The rerun overwrites the current results, so copy them elsewhere first.
