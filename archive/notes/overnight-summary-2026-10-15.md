# Overnight experiment results October 15 2026

> **October training log** · [Final time-series results](../../reports/results.md)

All three scheduled training jobs completed normally, sequentially, and within the authorized overnight window. The queue ran from **7:40 p.m. October 14 to 5:50 a.m. October 15**, America/Vancouver. No further training was started after it ended. The temporary progress heartbeat is now paused. Checkpoints, histories, settings and receipts are retained; no paid compute or publication occurred.

| Work | Completed outcome | Remaining |
| --- | --- | --- |
| FordA Transformer | 25 epochs, early stopping, epoch 15 selected; development accuracy 370/721 = 51.3176%, matching a training-majority classifier | Resolve the local architecture bottleneck and intended recipe; preserve this negative run; final evaluation, reflection and packaging |
| YOLO 640 | All 20 epochs, selected epoch 20; Ultralytics validation mAP50–95 0.14850 | Validation error/size/class analysis, latency, justified improvement cycle, final evaluation and packaging |
| YOLO 320 | All 20 epochs, selected epoch 16; Ultralytics validation mAP50–95 0.05669 | Include in the resolution and efficiency comparison |

The 640-pixel run took 5 h 58 min 56 s; 320 pixels took 1 h 48 min 4 s. Higher resolution gained 9.181 percentage points of validation mAP50–95 at 3.32 times the full training wall time. These are single-seed Ultralytics validation results, not official VisDrone challenge scores or an inference-speed measurement.

FordA's selected checkpoint predicts class 0 for every development example. Its local pinned architecture normalizes singleton feature channels and then averages time, leaving almost only each input sequence's near-zero mean for classification; the detailed report records this static diagnosis. No corrected model was trained or substituted for the preserved run.

**Official FordA TEST and VisDrone test-dev remain unscored.** Completed weather results and their overlap caveat are unchanged. Neither project is submission-complete. The next work is the FordA recipe check/correction decision, YOLO validation diagnostics and improvement cycle, final frozen evaluation, required reflection, reproducibility and detailed rubric/submission checks.

[FordA result and diagnosis](../../reports/forda-full-2026-10-14.md) · YOLO resolution comparison (outside this repository, `../../yolo-detection/reports/resolution-comparison-2026-10-15.md`) · queue completion (local file `outputs/overnight-20261014/state.json`) · course handoff (outside this repository, `../../HANDOFF.md`).
