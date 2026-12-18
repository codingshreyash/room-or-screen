# Will weighting the frames help?

The [one-frame control](temporal.md) gave all 26 frames the same weight. I’ll keep its 32 learned features per frame and ask a small network to assign the weights. The input is still the output of layers 2, 3 and 6 of the frozen Nemotron ASR encoder.

## Before training

For each frame, use 16 hidden units and a single score. Apply softmax over the frames of that clip. Use the weights for both the mean and the standard deviation. For a second test, learn separate weights for each of the 32 features. Start both models with equal frame weights. Keep the original initialization of the other layers, training pairs, loss, optimizer and epoch choices.

Use the [same evaluation sets](temporal-plan.md) and hold out the same four groups of TV brands. Exclude each test group from training, scaling and cutoff selection for its own fit. Use held-out training speakers to choose the epoch and one cutoff for both sounds. Keep the G.711 models and cutoffs for AMR-NB.

## What counts as an improvement

The main test is shared attention versus the one-frame network with equal weights, using G.711, seed 347 and the original cutoff rule called `preserve`. Require fewer false alarms for both sounds and no reduction in either replay detection rate. Repeat with seeds 348 and 349. Check the second cutoff rule, the 32 separate sets of weights and AMR-NB. Also compare with the earlier temporal CNN and the contrastive network trained on clip summaries.

Report pooled rates and results by set and brand. Weight each recording and TV profile equally. Use 4,000 paired resamples of speakers and brands for 95% intervals. Keep any checks that require test labels separate.

Measure how concentrated the weights are. Also replace learned weights with equal weights at test time, leaving the fitted network and cutoff untouched. This checks whether the learned weights actually change decisions. These are exploratory tests on existing recordings and simulated TV profiles.
