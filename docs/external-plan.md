# External audio test plan

## Data

Use all 61 labeled files from the Galaxy S9 Evans in Kabealo et al. (Zenodo 7004819) and all 51 screams in the public Deeply sample (OpenSLR 99). The phone with the largest number of clips, first alphabetically in a tie, gives one microphone per event. Use two seconds around the first annotated shot or the middle of a scream. Keep the source recordings out of training and calibration. Pair each with a different held-out speech excerpt from the check set. Use the first 51 excerpts alone as a separate speech control for the sound decision.

## Replay

Keep the four brand splits, three seeds and G.711 cutoffs from the [threshold experiment](thresholds-plan.md). Report the separate rule and the shared rule on G.711, then AMR-NB. The primary result is the percentage of direct recordings the separate rule labels as TV in seed 347. Give each recording one vote by averaging the four signed score margins before thresholding at zero. Also report the share per split.

Use the same speech and level for a separate simulation with all 33 TV profiles. Use the fit that excluded the test brand for each profile. Do not add room responses to these field recordings. Count physical replays only when a documented TV recording of the same event is available. No physical pair means no estimate of physical replay detection.

## Audio input to Nemotron Decision

Test a small supervised connector from Nemotron ASR layers 2, 3 and 6 to the frozen 4-bit Decision 8B model. Use only training examples to align the audio to the embeddings of three descriptions (gunshot, scream, speech alone). Test the three-way choice on G.711 with the external events and speech controls. Compare with the same question without audio variation, and with a classifier using the same audio features. Report counts for each class. This is a limited sound recognition task. It cannot decide the origin of playback or the urgency of a call.
