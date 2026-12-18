# Can frame order help detect TV replays?

I’ll extract all valid frames from layers 2, 3 and 6 of the frozen Nemotron ASR encoder. Each two-second clip gives 26 frames with 3,072 numbers per frame. I’ll check their means and standard deviations against the summaries used in the earlier experiments.

## Before training

I’ll standardize each feature using only training frames for the current fit. A linear layer will reduce each frame to 32 channels. Two one-dimensional convolutions with three frames per kernel will combine neighboring frames. I’ll pool the mean and standard deviation after those convolutions. The output will be one replay score per clip. I’ll keep the weighted classification loss and [matched pair loss](contrastive.md).

For a control, I’ll train the same network with one-frame kernels. This control can use all the individual frames but its score cannot depend on their order. For a second check, I’ll shuffle the frames after encoding and apply the trained temporal model without recalibration. The ASR encoder itself already uses context.

I’ll use the same four held-out groups of TV brands and four training speaker folds as before. I’ll select the epoch by the lower of the two sound-specific validation AUROCs. I’ll keep the same two cutoff rules and one cutoff for both sounds in each fit. No test brand enters fitting or calibration for its own model.

## Evaluation

Use the [previous test sets](separate.md), with 702 different recordings per sound for G.711 and 414 for AMR-NB. Weight each recording and each TV profile equally. AMR-NB uses the G.711 weights and cutoffs. This comparison reuses clips and TV profiles from earlier experiments.

The primary comparison is the temporal CNN against the contrastive network trained on clip summaries. Use G.711, seed 347 and the training cutoff rule called `preserve`. Require lower false alarm rates for both sounds and no loss in either replay detection rate. Repeat with seeds 348 and 349. Check the `conservative` cutoff, AMR-NB, the one-frame model and the previous separate recording penalties of 0.5 and 0.1. Report results for each seed and check whether the gain repeats.

Use 4,000 paired resamples of speakers and brands for 95% intervals. Keep any cutoff checks that use test labels separate.
