# Can different pooling rules help gunshots and screams?

Use the same 26 frames from layers 2, 3 and 6 as the [attention experiment](attention.md). Keep the same one-frame network, replay loss, matched pairs, optimizer, epoch choices, speaker splits and four held-out groups of TV brands.

## Before training

Train with the known sound type. For screams use shared attention. For gunshots measure how much the 32 learned features rise from the preceding frame. Sum the squared positive changes. Normalize the 26 scores to sum to one, with no rise at the first frame. Give half the weight to these changes and spread the rest equally over the clip. Fall back to equal weights if there is no rise. Use each set of weights for both the mean and standard deviation. Use a shared replay classifier.

Test two more versions. Give the changes all the weight or none. The last version gives gunshots equal weights and keeps attention for screams.

At validation and test time, predict the sound type from each clip alone. Use logistic regression on the three ASR layers’ means and standard deviations. Fit the scaler and classifier on training examples only, excluding each validation speaker and test brand from the corresponding fit. Use the same sound predictions across seeds and versions. Report prediction errors for both references and replays. As a diagnostic, repeat scoring with the correct sound type and keep the learned replay cutoffs fixed.

## Evaluation

The main comparison is the half-weight version against [equal pooling](temporal.md) on pooled G.711 audio with seed 347 and the training cutoff rule called `preserve`. Require fewer false alarms for both sounds and no decrease in replay detection for either. Also compare with shared attention and the temporal CNN. Repeat with seeds 348 and 349, the second cutoff rule and AMR-NB. Use the same G.711 fits and cutoffs on AMR-NB.

Use the same sets and profile weights as before. Report paired 95% intervals from 4,000 resamples of speakers and brands. Check whether a common cutoff adjustment could keep both G.711 detection rates, then check one adjustment per sound. Keep these checks separate because they require test labels. This is an exploratory test on reused recordings and simulated TV profiles.
