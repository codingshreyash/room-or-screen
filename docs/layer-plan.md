# Test plan for layers 1 to 24

I’ll repeat the [telephone test](protocol.md) at each of the 24 layers, numbered from 1. Only the layer changes. I’ll keep the encoder frozen and use the same classifier, training assignments, speaker splits, room splits and held-out TV brands.

## Comparisons

1. Use the mixed training recipe on the filter-only test to revisit the original gunshot result. The first target is the clean layer 7 detection rate at zero. Compare mixed layer 7 and all other layers at that same detection rate.
2. On G.711, compare the G.711 specialist with the same specialist at layer 7. Use the replay retention cutoff from training, shared by both sounds. Also compare with the original clean layer 7 probe at zero.
3. Show the other channels and screams separately. Keep AMR-NB out of training. Use the G.711 specialist on AMR-NB.

For each comparison, report false alarms and detection at fixed rules. For a separate ranking check, match the number of detections on the test set. This uses test labels and cannot supply a cutoff for a new clip. At a fixed cutoff, I’ll count a drop in false alarms as an improvement only if replay detection stays the same or increases.

## Layer selection before the 320-clip test

Use the original test to explore all layers. For each of the two main questions, pick the layer from 1 to 6 with the lowest gunshot false alarm rate at the specified matched detection rate. Break ties in favor of the lower layer number. Keep the same layer for screams. Freeze these choices before scoring the larger 320-clip check. Report the full sweep as exploratory. The 320 clips were previously scored at layer 7, so this is a check on transfer across clips and rooms. The brand groups and test speakers stay the same.

For uncertainty, resample paired speakers and TV brands. Compare the selected probe against the corresponding layer 7 probe. Treat the fits as fixed. A point estimate with no loss does not prove equal detection on future calls.

## Thresholds

The default mixed cutoff is zero. A specialist uses its own replay retention cutoff in each fold. To match the specialist to layer 7 of the same recipe, move those four cutoffs by one common offset. To compare with the historical clean layer 7 target, use the original pooled raw-score diagnostic.

Also check a training-only rule for the two main channels. For each held-out brand group, score validation speakers on that channel with the clean layer 7 probe. Count the replays it detects at zero, pooling gunshots and screams. Set the candidate cutoff to detect that same number on validation speakers. Keep the cutoff fixed for both sounds and all test recordings. This adds filter-only calibration to the mixed probe. No filter-only examples enter its model fit. This rule does not affect layer selection.
