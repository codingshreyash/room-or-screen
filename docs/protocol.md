# Test plan

The main question is whether a probe that hears coded audio during training makes fewer false replay calls. Keep the old test clips and the old decision threshold for that comparison. Report replay detection beside the false alarm rate.

## Fixed choices

- Use the output of layer 7 of the frozen Nemotron ASR encoder. Use one classifier for both types of sound.
- Use the same 120 event files and the same 90 training rooms for both probes. Give each probe 1,800 examples per fold.
- In each fold, exclude all models from the test brands. Use 30 separate room responses for evaluation. Do not use test speakers or event files for training or calibration.
- Train the clean probe on the source mixes. Give the mixed probe equal numbers of original, G.711 µ-law, G.722 and Opus mixes. Give each event three distinct paths over its three training rooms.
- Test the original 300–3,400 Hz condition, all three training codecs and AMR-NB. Use AMR-NB only for evaluation. Check AMR-NB again on 60 new recordings and new speech excerpts.
- Give each of the 33 TV profiles equal weight. Report results by event type. Keep the original threshold of zero as the primary comparison.

## Threshold checks

The default cutoff of zero can be a poor fit for a new channel. Test two other policies. Both use scores from four validation folds split by training speaker. Each validation score comes from a model that excluded that speaker.

1. To limit false alarms, take the 90th percentile of reference scores.
2. To retain more detections, take the 20th percentile of replay scores.

Use the nearest higher or lower observed score, respectively. Use the G.711 cutoffs for the filter-only test and for AMR-NB. For the other codecs, use cutoffs from the corresponding training path. A cutoff is shared across sound types. It can miss its target on new data.

Compare the same policies on the clean probe. This separates a change in the decision rule from a change in the learned scores. Use AUROC to check ranking across all cutoffs. No policy in this experiment is a call-handling rule.

## Additional check after the first results

The G.711 specialist gave different results on the original and fresh clips. Freeze all fits and cutoffs. Test another 160 gunshots and 160 screams. Use 32 other room responses, new speech excerpts from the same 16 test speakers and the same TV folds. Use the training partition of AudioSet-Strong-10 as a source of unused recordings. Exclude all source IDs used by earlier tests or training.

The main comparison here is the G.711 specialist at the training-derived replay retention cutoff against the clean probe at zero on G.711. Check both false alarms and replay detection. Repeat the original filter-only comparison and the equal-detection diagnostic. Results for this check stay separate from the original test. Do not select a new model or threshold on these clips.
