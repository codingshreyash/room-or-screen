# Can separate frequency bands help with gunshots?

Keep [attention for screams](hybrid.md). For gunshots, use the decoded telephone mix to weight the 26 frames from layers 2, 3 and 6. The hidden features have no frequency labels. Measure frequency in the audio itself.

## Before training

Use 80 ms Hann windows at 80 ms intervals, centered on the encoder time grid. Reflect the signal at the ends. Measure the root of the summed spectral power in four bands with edges at 300, 700, 1,300, 2,100 and 3,400 Hz. Normalize each band over time within the clip. Use equal weights for a silent band.

Give each band its own group of eight learned features. For each group, pool the mean and standard deviation over time with that band's weights. The main model gives half the weight to the band and spreads half equally over all frames. A second model gives all the weight to the band. As a control, give all 32 features the same weights from the whole telephone band, with the same half and half mix as the main model.

Keep the earlier sound classifier, shared output layer, training pairs, loss and calibration. At validation and testing, classify each mix independently. Only a separate diagnostic may use the true sound type to choose the pooling rule.

## What counts as an improvement

Use the same seven G.711 sets and five AMR-NB sets, four groups of held-out brands and training speaker splits as the previous experiment. Train on G.711 and use the same models and cutoffs on AMR-NB. No test brand enters the training or calibration of the model that scores it.

For the main comparison use G.711, seed 347 and the training cutoff rule called `preserve`. Require fewer false alarms for both sounds and at least as many replay detections for each, compared with equal weights for both sounds. Also compare with equal weights for gunshots and attention for screams, the whole-band control and the previous transient model. Repeat with seeds 348 and 349 and the second cutoff rule.

Report pooled results, set and brand results, and 95% intervals from 4,000 paired resamples of speakers and brands. Check the effect of one common cutoff adjustment and separate adjustments per sound. Keep adjustments that require test labels separate. These are exploratory comparisons on reused recordings and simulated TV profiles.
