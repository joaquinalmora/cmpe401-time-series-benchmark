# AP learning-rate follow-up — October 15, 2026

Scientific trial status: **complete**; 20 completed epochs; 872.92s committed supervised time. Reason: normal completed fit. A normally completed session can still leave a partial scientific trial.

Selected epoch 10: development accuracy **51.318%**, CE 0.692800. Historical AP 1e-4: 51.318%, CE 0.692665.

Fresh seed 401; only learning rate changes 1e-4→1e-3, with unchanged AP architecture/dropout, batch 8, max 50 epochs, patience 10, deterministic shuffle and minimum-development-CE selection. The unchanged pinned constructor and seed recreate initialization; historical raw initial tensors were not retained for direct comparison. The original run stays untouched.

Common-epoch comparison covers 15 epochs. Full training/development histories and per-epoch contrasts are in results.json; differing stopping points are retained. Training loss and development scores answer different questions.

The completed higher-LR follow-up did not improve development performance: class counts [721, 0], changed decisions versus historical AP 0, CE change +0.000134587. Training CE 0.710995→0.692931; the small-subset fitting gain did not transfer under this frozen recipe. Outputs are near the class prior with small probability variation, rather than exactly constant. Stop AP experimentation; emphasize the stronger FCN/MiniRocket references. This does not establish that attention cannot work. Official TEST stays closed. The development split has already been exposed. No extra seed, grid, cap increase or final scoring is launched automatically.

[Protocol](../../docs/forda-ap-lr-followup.md) · [Verified temporal references](../forda-references-20261015/summary.md) · [Cached verification](verification.json) · [Histories and controls](results.json).

![Complete available development histories](learning-histories.png)
