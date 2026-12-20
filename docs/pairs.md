# What changed after 2,056 individual audio questions?

The extra training did not beat the linear classifier on any set. It also left the connector slightly below its starting score on all three. A difference of one or two clips is too small to conclude that training generally hurts performance.

| Three-way choice | Original | Second | New recordings |
|---|---:|---:|---:|
| Linear classifier | 162/163 (99.4%) | 168/180 (93.3%) | 95/108 (88.0%) |
| Starting connector | 148/163 (90.8%) | 156/180 (86.7%) | 86/108 (79.6%) |
| After individual training | 146/163 (89.6%) | 155/180 (86.1%) | 85/108 (78.7%) |

I asked “Which sound is present in this clip?” The options were a gunshot with speech, a human scream with speech and speech alone. Beating 162 out of 163 would have required a perfect score on the original test.

## Which answers changed?

Compared with the starting connector, the new version lost two correct answers on the original set. On the second set it fixed two errors and made three new ones. On the new recordings it fixed none and made one new error.

Compared with the linear classifier on the 108 new clips, the new connector corrected one error and made 11 new ones. It recognized 23 of 36 gunshots, 26 of 36 screams and all 36 speech-only controls. The classifier recognized 28 gunshots, 31 screams and all 36 controls.

| New event mixes | Linear classifier | Trained connector |
|---|---:|---:|
| No other label in the window | 32/36 | 26/36 |
| Another label in the window | 27/36 | 23/36 |

Both methods missed more events when a second sound was labeled in the same window. The groups contain different recordings, so these counts cannot tell us what caused the errors.

## Does the connector recognize a scream when asked directly?

I asked “Is a person screaming in the audio?” On the original set, both versions detected 42 of 51 screams with no false alarms on 112 other clips.

On the new recordings, both detected 25 of 36 screams. False alarms rose from five to six among 72 clips without a labeled scream. All six came from gunshot mixes. The absence of false alarms on the original set did not carry over.

## What did I train?

I continued from the [earlier connector](diverse.md). Its acoustic networks had already seen the 2,056 training clips. In that experiment, most updates through Decision used class averages. This time each clip had its own question, answer and loss. I averaged the losses in each batch after Decision had scored the clips separately.

| Question | Pairs | Updates |
|---|---:|---:|
| Choose gunshot, scream or speech alone | 1,440 | 480 |
| Answer yes or no about one sound | 616 | 154 |
| Total | 2,056 | 634 |

I used 1,520 different background recordings and 536 speech-only clips. The training set had 536 examples each of gunshots, screams and speech alone, plus 56 examples each of eight other sounds. I used only one mix per background video. Some mixes shared foreground speech excerpts.

I used six three-way questions and varied the answer order for each. I also used two yes/no templates for each of eleven classes. That gave 28 distinct prompts. The two test questions were absent from training. The [batch log](../results/pairs_training.csv) gives the question, answer order, row indices in the training array, targets and loss for each update.

I froze the Nemotron ASR encoder, the three acoustic networks, the sound descriptions and the 4-bit Decision 8B model. I updated the 576 by 8,192 matrix that adjusts the two audio vectors. Gradients passed through all 34 layers of Decision. The linear classifier ran separately. It supplied no training targets or inputs to Decision.

Training took 60 minutes on a 16 GB M1 Pro. MLX reported a peak of 8.35 GB. I used the final update. A separate fit of the linear classifier reproduced all 451 of its decisions.

## Did the acoustic networks make mistakes during training?

The starting acoustic networks gave the correct sound over 95% of the weight on all 2,056 training clips. They had already learned from these clips. The projection saw very few ambiguous inputs.

| Set | Highest weight on the target | Over 95% on the target |
|---|---:|---:|
| Training | 2,056/2,056 | 2,056/2,056 |
| Original | 146/163 | 118/163 |
| Second | 153/180 | 133/180 |
| New | 85/108 | 68/108 |

These are the weights on **eleven sound descriptions** before the learned correction. They describe the input to Decision. The earlier acoustic baseline picked the largest of only three scores. Neither measure gives a calibrated probability of an event.

One way to test this gap is to train the acoustic networks on one group of recordings and the projection on another. That would give the projection examples of mistakes from the acoustic networks. Keep a third group for testing.

## Which recordings were new?

The [original and second tests](diverse.md#test-sets-and-limits) were familiar from the last experiment. Neither contributed to training. For the new test, I reserved 108 mixes before scoring the model. It has 36 gunshots, 36 screams and 36 speech-only clips. Each includes a different [LibriSpeech](https://www.openslr.org/12) excerpt. The eight speakers also appeared in the second test. All eight were absent from training.

I used 72 previously unused video IDs from [AudioSet Strong 10](https://huggingface.co/datasets/LakoreAI/AudioSet-Strong-10), drawing from both of its public partitions. I checked the IDs, file hashes and two-second waveforms against the earlier training and test data. A different upload or encoding of the same sound could escape these checks.

I paired each gunshot with a scream that had the same additional sound annotation. The same speaker supplied three different speech excerpts for each group of three clips. I set each background 6 dB below speech and passed all clips through G.711 µ-law. The [manifest](../data/pairs.csv) lists the source IDs, offsets, speech excerpts and other labels.

The new clips test recognition of a labeled event in a mix. Shared speakers and sessions limit the number of independent observations. The forced choice cannot tell us whether an event came from a physical TV or how to prioritize an emergency call.

## Run on Apple silicon

With the [previous experiment](diverse.md#run-on-apple-silicon) cached, run `make pairs`. On a fresh checkout, run `make setup` and `make diverse` first. The model weights and audio stay under `cache/`.

The training job saves the projection and Adam state every 20 updates. If interrupted, rerun `make pairs-train`, then `make pairs-score pairs-report`. The report verifies the training schedule and recomputes the counts from the cached predictions.

To use the final connector with your own recording, center the event in the file. The command reads the middle two seconds and applies the telephone codec.

```sh
make pairs-clip CLIP=/path/to/mix.wav
make pairs-clip CLIP=/path/to/mix.wav QUESTION=scream
```

[Plan](pairs-plan.md) · [Accuracy](../results/pairs.csv) · [Paired changes](../results/pairs_changes.csv) · [Clip decisions](../results/pairs_clips.csv) · [Scream question](../results/pairs_scream.csv) · [Acoustic weights](../results/pairs_acoustic.csv)
