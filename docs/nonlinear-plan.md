# Test plan for a small neural network on layers 2, 3 and 6

I’ll replace the logistic regression with a small neural network. I’ll keep the encoder, G.711 µ-law training clips, 6,144 inputs and four groups of TV brands from the [linear experiment](fusion-plan.md). Never use a test brand to fit the corresponding classifier, choose its training length or set its cutoff. Use one score and one cutoff per fit for both sounds. Do not supply the sound label at inference.

## Fit and select on training speakers

- Standardize each input on the current fit only. Use 32 hidden units, ReLU, 20% dropout during training and one output logit. Train with AdamW at 0.0005 and class-balanced binary cross entropy. Keep each reference with its four training replays in the same batch.
- Use the original four training speaker folds to compare epochs 4, 8, 16 and 32. For each held-out group of TV brands, choose the epoch that maximizes the lower of the two sound-specific validation AUROCs. Break ties in favor of the earlier epoch. Refit using all training speakers.
- Use seed 347 for the main comparison. Repeat with 348 and 349 to measure sensitivity to initialization and batch order. Report every seed. Do not select one after scoring.
- Set the cutoff using the [second linear test](fusion.md) rule. Resample training speakers 4,000 times. Take the 10th percentile of the cutoffs that retain at least the layer 7 replay count for each sound. Also report the original rule without resampling. Compare with combined logistic regression under each corresponding rule and layer 7 under its original rule.

## Score fixed models

Repeat the two G.711 tests of 192 and 128 events per sound. Both sets informed the earlier research. Also score 40 unused gunshot recordings and 40 unused scream recordings with new speech excerpts. This last set reuses 40 evaluation speakers and 40 room responses. All three sets use the same 33 TV profiles. None of these speakers, responses or event files enter training.

For each sound, I’ll check whether the network reduces false alarms and detects at least as many replays as layer 7. Both sounds have to meet both criteria on the same set. Repeat the comparison against the combined linear classifier. Report each set and brand group. Check uncertainty in paired changes by resampling speakers and TV brands 4,000 times. Do not pool clips as independent replays.

As a separate transfer check, apply the same G.711 models and cutoffs to AMR-NB on the first set and the 80 new recordings. No AMR-NB audio enters the fit or cutoff selection.
