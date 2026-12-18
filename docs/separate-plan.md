# Separate recording penalties for gunshots and screams

I’ll keep one replay network on frozen layers 2, 3 and 6. The earlier recording classifier already restricted a guess to recordings of the same sound. I’ll give each sound its own recording classifier and control how much of its gradient to reverse. Neither classifier nor the sound label is available when I score a test clip.

## Before fitting

The primary setting is 0.5 for gunshots and 0.1 for screams. In the [previous experiment](adversarial.md), the larger penalty made gunshots harder to match across voices and rooms, but made screams easier to match on the last 44 clips. I’ll test every unequal pair drawn from 0, 0.1 and 0.5 as a sensitivity check. Zero turns off that sound’s contribution to the identity penalty. Each sound still contributes to the replay and contrastive losses.

I’ll use the same speakers, swaps, TV groups, epoch selection and cutoff rules as in the [previous plan](adversarial-plan.md). Each brand group stays out of training and calibration for its own model. I’ll keep one cutoff per fit, shared by both sounds. Seed 347 and the training rule called `preserve` are primary. I’ll repeat with seeds 348 and 349 and check the `conservative` rule.

## What counts as an improvement

Compare with the contrastive network at the same seed and cutoff rule. Both false alarm rates must fall and neither replay detection rate may fall. Also check both earlier equal penalties, 0.1 and 0.5. Report each seed and require the result to repeat across all three before calling it consistent.

Pool the six earlier G.711 sets and the 160 recordings per sound from the layer sweep’s `check` set. Weight the 702 recordings per sound and 33 simulated TV profiles equally. Also report each set separately. Keep the five AMR-NB sets separate from G.711. These are existing evaluation clips, so this is an exploratory comparison. No brand in the test group for a fit may enter that fit.

For the main comparison, resample speakers and TV brands together in 4,000 paired draws for 95% intervals. Repeat the [recording match and swap tests](cues.md) where available. Report any cutoff check that needs test labels separately.
