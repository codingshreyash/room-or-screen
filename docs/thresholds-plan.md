# Can two replay thresholds reduce false alarms?

Keep the [four-band model](frequency.md) with half the gunshot weight from the audio and learned attention for screams. Keep layers 2, 3 and 6, the trained weights and the sound classifier fixed. Change only the replay threshold.

## Before scoring

For each training seed and each group of test brands, use G.711 predictions for held-out training speakers. Rebuild the sound predictions with the same four speaker folds. Each fit excludes all TV brands in its test group. Use the equal-weight network’s training replay counts as the target for each true sound.

- **Separate thresholds.** Select the highest cutoff between adjacent replay scores that retains the target count for each labeled sound in the training data. At inference, use the predicted sound type to choose the cutoff.
- **Joint selection.** Choose the two cutoffs together. Account for sound classification errors on the held-out training speakers. Require at least the target number of detections for each true sound. Minimize the larger of the two increases in false alarm counts over equal weighting, then the total number of false alarms. Break ties by closeness to the separate thresholds. Both sounds have equal numbers of reference clips.
- Compare both methods with equal weighting, the previous single threshold calibrated against equal weighting, and the original frequency model.

Freeze all thresholds before scoring the test sets. Each reference and replay gets its own predicted sound type. Use that prediction to select both the pooling rule and the cutoff. Test labels are only for measuring results. Keep the G.711 fits and thresholds for AMR-NB.

## Success criterion

The main test uses separate thresholds, G.711, seed 347 and all seven sets. Require strictly fewer false alarms for both sounds and at least as many replays caught for each sound as the equal-weight network. Repeat with seeds 348 and 349, the joint selection rule and the five AMR-NB sets. Also report the result against the previous shared threshold to isolate the effect of using two cutoffs.

Give each recording and TV profile equal weight. Use 4,000 paired resamples of speakers and brands for 95% intervals. Report results by set and brand. The same simulated TV profiles and recordings were used in earlier experiments. This comparison is exploratory.
