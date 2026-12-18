# Test plan for matched audio pairs

Can a classifier reduce false alarms for gunshots and screams while catching at least as many TV replays of each sound?

## What changes in training

I’ll keep the [32-unit network](nonlinear-plan.md) and its 6,144 inputs from layers 2, 3 and 6. In each training group, the event, speech, room and G.711 channel are identical. One clip has no TV filter. Four have different TV filters.

1. **Contrastive training** is the main experiment. For each replay, I’ll compare its hidden activations with those of another replay and the matching reference. I want the two replays to be closer to each other. I’ll use cosine similarity before dropout and a two-way contrastive loss with temperature 0.1. Average all 12 ordered replay pairs in each group. Add half this average to the original balanced classification loss.
2. **Score ranking** is a separate check. Instead of comparing hidden activations, I’ll ask the network to give each replay a higher score than its matching reference. Add half the average pairwise logistic loss to the original classification loss.
3. **Ordinary training** uses the original classification loss alone. Compare each method with the ordinary network at the same seed, layer 7 and the combined linear classifier.

Use the earlier training schedule, speaker folds, four groups of TV brands and cutoff rules unchanged. Pick the epoch on training speakers for each fit. Use the lower cutoff from the earlier study as the main rule. Also report the original shared cutoff. Seed 347 is the main run. Seeds 348 and 349 are repeats. Never use a test brand to fit or calibrate the classifier that scores it.

## What counts as success

The classifier hears one clip at a time. It gets no matching reference, device ID or event label. Use one cutoff per fit for both sounds. On the same set, false alarms must fall for each sound and detections must hold or rise for each sound. Check this separately against each baseline. Record how often a replay scores higher than its matching reference as a separate diagnostic. Correct ordering alone does not meet the goal.

The primary G.711 check uses 120 unused recordings of each sound, new speech excerpts, 40 evaluation speakers and 40 previously used evaluation room responses. Reject two-second windows that overlap a different annotated event class. Keep the three previous G.711 sets separate. Use the same 33 simulated TV profiles from 19 brands. Also score the first, 40-per-sound and new sets on AMR-NB without changing weights or cutoffs.

Report results by sound and held-out group. Use 4,000 paired resamples of speakers and brands to estimate uncertainty in rate changes. Do not adjust thresholds on test results.
