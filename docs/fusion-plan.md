# Combining layers 2, 3 and 6

I’ll compare one classifier trained on layers 2, 3 and 6 with the layer 7 classifier. I’ll keep the same four groups of TV brands, training events, rooms, speakers, codec assignments and frozen encoder. In each fold, exclude every profile of the test brands from fitting and calibration.

The earlier layer sweep used all three previous evaluation sets. Treat comparisons on those sets as exploratory. For the main check, reserve 192 new gunshots and 192 new screams. Use speech from 32 new speakers and 32 unused indoor room responses. Keep the same TV groups. Each sound gets six events per speaker and six per room. Use a single decision rule for both sounds.

## Primary test

Train one logistic regression on the 6,144 features from the three layers together. Standardize on training data. Divide the original C by three to compensate for the wider input. Compare with layer 7 trained on the same G.711 audio. The layer 7 cutoff is the original replay retention cutoff from training.

For each fold, use the same out-of-fold training scores for both approaches. Count detections by layer 7 for each sound. For the joint probe, find the highest threshold that keeps at least that many detections for each sound. Take the lower of the two thresholds and use it for all clips in that fold. No test labels enter this rule.

I’ll count the combined classifier as an improvement only if it reduces false alarms and detects at least as many replays for each sound on the new clips. Check the four brand groups separately. Estimate uncertainty by resampling speakers and brands together. A point estimate cannot establish zero loss on future recordings.

## Additional comparisons

- Evaluate mixed training on the original filter and on G.711. Use the mixed layer 7 threshold of zero as the reference.
- Apply the G.711 fits and cutoffs unchanged to AMR-NB, which stays out of training. Score the earlier data on all previously tested channels.
- Compare the joint model with averaging the three raw scores. Report the original cutoff rule for both, plus layers 2, 3 and 6 separately.
- For a ranking diagnostic only, use test labels to match layer 7 detection. Also compare with clean layer 7 at its higher detection target. Keep these results separate from fixed decisions.

## Follow-up after the first G.711 result

The combined classifier missed more scream replays than layer 7 in the first G.711 test. I’ll try a lower cutoff to retain more replays. Within each training fold, draw training speakers with replacement 4,000 times. Recompute the common cutoff on every draw. Use the 10th percentile of these values, which favors retaining replays. Keep the original layer 7 cutoff fixed.

Check this rule once on a separate 128 gunshots and 128 screams with eight unused validation speakers and eight unused indoor responses. Report both the original shared cutoff and the conservative cutoff. Do not change either based on these new scores. This is a secondary check with fewer independent speakers. Keep it separate from the first results.
