# Can I suppress recording identity without losing replay detection?

I’ll compare the existing [contrastive network](contrastive.md) with the same network trained against a recording classifier. The inputs are the 6,144 features from layers 2, 3 and 6 of the frozen ASR encoder.

## Training

In every training group I’ll replace the background with another recording of the same sound assigned to the same speaker. I’ll use the reference and the four available TV versions of both recordings for identity prediction. The original five clips alone supply the replay and contrastive losses. Hold out whole brands and use the same training speaker folds as before. A swapped recording must belong to the current training fold.

The identity classifier gets the 32 hidden activations before dropout. It has to distinguish recordings of the same sound, with a separate set of candidate IDs for each sound. It gets two updates on detached features per batch. Reverse its gradient into the replay network and increase the strength over the first four epochs. Use 0.1 as the main strength and 0.5 as a stronger check. Discard the identity classifier after fitting. The replay classifier receives one clip and no sound label.

Keep the previous learning rate, optimizer, epoch selection and cutoffs. Use seed 347 for the main result and seeds 348 and 349 for repeats. Use the original shared cutoff rule for the primary comparison and the lower cutoff as a check. Choose both from training speakers.

## Evaluation

Use 22 new recordings of each class with new speech excerpts, 22 evaluation speakers and 22 evaluation room responses. Check the five earlier G.711 sets separately. On AMR-NB keep the same models and cutoffs. In each of the four groups, exclude the test brands from fitting, epoch selection and cutoff selection.

Test recording identity independently of the training classifier. Use [the controlled swaps](cues.md) to match the same recording after changing both the voice and room. Measure how often a change to the event alone flips the replay decision. Check the new set and both earlier sets with controlled swaps.

Compare against the unchanged contrastive network at the same seed and cutoff rule. Also compare with layer 7. Require fewer false alarms and at least as many detections for both sounds in the same test. Report 95% intervals from 4,000 paired resamples of speakers and brands. Keep any threshold check using test labels separate.
