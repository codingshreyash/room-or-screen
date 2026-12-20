# More recordings and more questions

## What counts as a win?

The main comparison uses the same [163 G.711 clips](audio-decision.md), three options, order and question as the earlier run. Count a win if the new connector gets at least 145 correct. The earlier classifier got 144. Compare paired wins and losses. Use an exact two-sided sign test on disagreements as a descriptive check. Some clips share speakers or sessions.

Also score 180 clips made from 60 gunshots, 60 screams and 60 speech controls. The event files come from the AudioSet evaluation split. Use eight held-out foreground speakers. Keep the two test sets separate. Neither supplies gradients, normalization statistics, checkpoints or thresholds. Some AudioSet recordings have appeared in earlier replay experiments. This is a test of transfer to recordings unseen by these sound classifiers. The earlier external benchmark is familiar from past experiments.

## Training

Use one clip from each of 2,680 different AudioSet training videos across ten event types. Mix each event with two different speech excerpts. Use a room response on one of them. Add 1,080 speech-only controls. Use G.711 and layers 2, 3 and 6. Keep the 4-bit Decision model and ASR encoder frozen.

Train the acoustic part of the connector on all 6,440 examples with eleven sound labels. Initialize two continuous state vectors from short descriptions. Train a residual projection through Decision with six three-way questions in different option orders and two yes/no wordings for each sound. To fit the Mac, average the representations of clips of the same class for each training question. Follow with a short pass on individual clips. Keep the original three-way question and the earlier scream question out of training. Run the full model on each test clip separately.

## Controls

Reproduce the earlier classifier. Refit its logistic regression on the expanded three-way training set. Also test a linear classifier with the richer features and the new acoustic network without Decision. Use the same forced choice among gunshot, scream and speech for each. Report accuracy by sound and the yes/no confusion counts for the original 163 clips. Do not use either test to choose the final connector.

Before reading the test predictions I added one control for the original 163 clips. Run the same 8B model with the learned residual set to zero. This isolates the effect of the question-training stage from the effect of the new acoustic networks.
