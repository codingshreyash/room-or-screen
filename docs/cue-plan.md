# Do recording cues affect replay decisions?

I’ll test the existing contrastive network on layers 2, 3 and 6. I want to know whether the score changes when only the recording of the background event changes. Then I’ll remove directions associated with that change and measure the effect on unseen TV brands.

## Controlled changes

Use the 240 previous paired clips and 80 previously unused event recordings. The new set reuses 40 evaluation speakers and room responses with new speech excerpts. Within each sound, pair two recordings with different speakers and different room responses. Render all eight combinations of the two background recordings, two speech excerpts and two rooms on G.711 without a TV filter.

Compare the fraction of replay decisions that flip when changing each factor on its own. Also measure how well the score follows the same background when both speech and room change. Check whether the hidden features can identify that recording among all recordings of the same sound across these changes. These checks measure sensitivity to the audio. They cannot establish memorization.

## Remove recording cues

For each training reference, change the background to a different recording of the same sound assigned to the same training speaker. Keep speech and room fixed. In each training fold, standardize on the original inputs and find the principal directions of the differences between matched reference clips. Never use a validation speaker or a test clip for that fit.

- In the main test remove the 32 directions accounting for the most squared change. As a stronger check remove the full span of the training differences.
- Apply the same projection to every clip and retrain the contrastive model with its original schedule. Keep single-clip scoring. Neither inference nor calibration needs the identity of the test recording.
- Compare with the unchanged contrastive classifier for the same seed and cutoff rule, and with layer 7. Use seeds 347, 348 and 349. Seed 347 and the original shared cutoff are the primary comparison. Also check the lower cutoff that favors replay detection. Use only training speakers to set cutoffs.

## Check the result

Test the 40 new events of each type first on G.711. Check all four earlier G.711 sets and AMR-NB wherever available. Keep the same 33 simulated TV profiles in four groups of held-out brands. A win requires fewer false alarms and no fewer replay detections for each sound on the same set. Report uncertainty by resampling speakers and brands together 4,000 times. Report the two cue removal strengths separately.
