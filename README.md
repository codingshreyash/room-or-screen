# Room or Screen

I wanted to see whether audio could help a decision model prioritize 911 calls. A scream in the room and a scream from a TV could both show up as `[screaming]` in a transcript. For dispatch, I’m more concerned about a real event being classified as TV playback than the reverse.

I thought the early layers of a speech recognizer might retain enough information to distinguish TV playback from a sound in the room, even over a phone line. I tested that with gunshots and screams. On the G.711 telephone codec, the layer 2 classifier labeled more than half the clips without a TV filter as replays.

## What happened with new recordings?

I tested 61 live-fire clips from one phone and 51 human scream clips from 31 contributors. I added speech and passed the mixes through G.711. The classifier called 33 gunshot clips and 26 scream clips TV playback. None had a TV filter.

I could not verify a matching physical TV recording for any of these events. [The external test](docs/external.md) separates the false alarm counts from the simulation results and explains how to score physical pairs.

## Can Nemotron Decision take audio?

I trained a small connector that turns two seconds of audio into two vectors. A frozen 4-bit copy of Nemotron Decision 8B reads them with a question. No transcript is needed.

I tested speech alone, speech with a scream and speech with a gunshot. The small audio classifier got 144 of 163 clips right. Decision got 138 right with the initial connector and 125 after training through the model.

When I asked whether a person was screaming, the trained model missed 34 of 51 screams. [Audio input, controls and results](docs/audio-decision.md).

## Did more training data help?

I trained the acoustic part of a new connector on 6,440 clips made from 2,680 different event recordings and speech controls. I then trained the part that feeds Decision using 28 prompts, first with class averages and then with individual clips. Decision passed the original target by four clips. That improvement did not repeat on the second set.

| Three-way choice | Original set | Second set |
|---|---:|---:|
| Original linear classifier | 144/163 (88.3%) | 165/180 (91.7%) |
| New Decision connector | 148/163 (90.8%) | 156/180 (86.7%) |
| Linear classifier with more data | 162/163 (99.4%) | 168/180 (93.3%) |

When asked directly about screams, the new connector caught 42 of 51 and gave no false alarms on 112 other clips. I would use the expanded linear classifier for the three-way test. The [larger training experiment](docs/diverse.md) covers the held-out recordings, the scream question and the controls.

## Did individual audio questions help?

I trained the connector through all 34 layers of Decision on 2,056 individual audio-question pairs. The earlier connector used class averages for most updates. I compared both versions with the same linear classifier on three sets of recordings.

| Three-way choice | Original | Second | New recordings |
|---|---:|---:|---:|
| Linear classifier | 162/163 (99.4%) | 168/180 (93.3%) | 95/108 (88.0%) |
| Starting connector | 148/163 (90.8%) | 156/180 (86.7%) | 86/108 (79.6%) |
| After individual training | 146/163 (89.6%) | 155/180 (86.1%) | 85/108 (78.7%) |

The connector got one or two fewer answers right on each set after training. The acoustic networks had already learned all 2,056 training clips. They gave the right sound the highest weight every time. The next experiment should give the connector examples where those networks make mistakes.

[Training details, the new recordings and the scream question](docs/pairs.md)

## How I tested replay

I couldn’t find a public dataset with the same event recorded directly and through a TV, so I simulated playback using filters based on measured TV frequency responses.

I made two versions of each two-second clip. I kept the voice, background sound, room response and volume the same. In one version, I filtered the background sound to simulate a TV speaker. I passed both versions through the same telephone channel.

I used [NVIDIA’s Nemotron 3.5 ASR encoder](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) without changing its weights. I trained a small classifier on the output of each of its 24 layers. Each classifier heard one clip at a time.

I tested 33 simulated TV profiles from 19 brands. For each TV, I excluded its entire brand from training and threshold selection.

- A **false alarm** means the classifier reported a TV replay when I hadn’t added the TV filter.
- **Replay detection** is the share of simulated replays the classifier caught.

## Telephone filtering and codec training

I limited 40 gunshot clips to the telephone band of 300–3,400 Hz. At layer 7, the classifier trained on the original audio had an 82.1% false alarm rate. I tried training on codecs to fix that. False alarms fell by 21.3 percentage points and replay detection fell by 14.0 points.

| Layer 7 training | False alarms | Replay detection |
|---|---:|---:|
| Original audio | 82.1% | 94.3% |
| Original audio plus G.711, G.722 and Opus | 60.8% | 80.3% |

When I adjusted the threshold to catch the same 94.3% of replays, false alarms went back up to 81.5%. I needed the test labels to make that comparison.

## Layer 2 vs. layer 7 on G.711

I trained both classifiers on G.711 µ-law and set their thresholds using training data. I then tested them on 160 additional gunshots and 160 additional screams with 32 new room responses.

| Sound | Layer | False alarms | Replay detection |
|---|---:|---:|---:|
| Gunshot | 7 | 62.6% | 83.8% |
| Gunshot | 2 | 56.0% | 85.0% |
| Scream | 7 | 66.7% | 82.5% |
| Scream | 2 | 56.2% | 79.3% |

Layer 2 produced fewer false alarms for both sounds. It caught slightly more gunshot replays and missed more scream replays. I singled out layer 2 after seeing these results. On both smaller sets, it caught fewer gunshot replays than layer 7.

## Combining layers 2, 3 and 6

I trained one logistic regression on the outputs of all three layers. On 192 new gunshots and 192 new screams sent through G.711, it made fewer false alarms than layer 7 in every group of TV brands. It caught 80.8% of gunshot replays, up from 80.4%. It caught 71.4% of scream replays, down from 74.4%.

I lowered the cutoff and tested another 128 clips of each sound. The gap for screams narrowed to 14 fewer detections in 4,224 comparisons. The classifier labeled 60.1% of the screams without a TV filter as replays. [Results for both cutoffs](docs/fusion.md).

## Neural network vs. logistic regression

I replaced the linear classifier with a network that has 32 hidden units. On the set of 128 screams, false alarms fell from 60.1% to 57.8%. Replay detection fell from 80.8% to 77.1%, or 156 fewer detections across the 33 TV profiles.

On 80 new recordings, the network reduced false alarms and detected more replays than layer 7 for both sounds. I couldn’t reproduce that result with two other random seeds. [Results for all three runs](docs/nonlinear.md).

## Training on matched pairs

I trained the network to group TV replays of the same sound together and separate them from the matching clip without a TV filter. At test time it heard one clip at a time.

On 120 new gunshots and 120 new screams, one of the two cutoffs reduced false alarms and preserved replay detection for both sounds compared with layer 7. All three runs met that goal with this cutoff. None did on the three earlier G.711 sets.

Compared with the same network trained without the extra loss, the contrastive network caught more scream replays on the new clips. It also raised scream false alarms from 45.2% to 49.7%. [Results for matched pairs](docs/contrastive.md).

## Does the recording itself matter?

I replaced one scream with another and kept the speech, room and telephone channel the same. Neither clip had a TV filter. The classifier changed its decision in 52.3% of these comparisons.

I removed the 32 feature directions that changed most when I swapped background recordings during training. On 40 new screams, false alarms fell from 52.1% to 36.1%. Replay detection fell from 82.5% to 69.0%. [The recording swap test](docs/cues.md) covers both gunshots and screams.

## Adversarial training

I trained a second classifier to identify individual recordings. I rewarded the replay network when it made that task harder. On 44 new recordings, the stronger penalty cut gunshot false alarms from 48.3% to 42.0% and scream false alarms from 49.4% to 44.9%. It also missed 15 more gunshot replays and 28 more scream replays out of 726 per sound.

Across six G.711 sets, no run reduced false alarms for both sounds while preserving replay detection for both. [Results and recording tests](docs/adversarial.md).

## Separate penalties for gunshots and screams

I gave each sound its own recording classifier and used a stronger penalty for gunshots. I tested 702 recordings of each sound on G.711. Gunshot false alarms fell from 48.7% to 43.9% and scream false alarms fell from 54.7% to 45.6%. Replay detection fell from 82.4% to 78.9% for gunshots and from 77.5% to 71.2% for screams.

I tried six penalty pairs. None reduced false alarms for both sounds while preserving both detection rates on the combined recordings. [Results for both codecs and the cutoff checks](docs/separate.md).

## Does frame order help?

I kept all 26 frames from layers 2, 3 and 6 and trained a small convolutional network to compare neighboring frames. On G.711, gunshot false alarms fell from 48.7% to 44.1% and scream false alarms fell from 54.7% to 46.9%. Replay detection fell from 82.4% to 82.1% for gunshots and from 77.5% to 71.3% for screams.

When I used the test labels to match the earlier replay detection rates, false alarms fell for gunshots and rose for screams in all three runs. A network that processed one frame at a time also improved the gunshot result. [Frame order and cutoff tests](docs/temporal.md).

## Does weighting the frames help?

I let a small network give more weight to some of the 26 frames from layers 2, 3 and 6. I compared it with the same network trained with equal frame weights. On G.711, gunshot false alarms fell from 42.3% to 40.9% and scream false alarms fell from 47.4% to 44.5%. Replay detection also fell, from 81.2% to 80.0% for gunshots and from 72.4% to 70.8% for screams.

I tried two ways to weight the frames, three seeds and two cutoff rules. None reduced both false alarm rates and kept both detection rates on the combined sets for either codec. [Attention results and cutoff checks](docs/attention.md).

## Should gunshots and screams use different weights?

I used attention for screams. For gunshots I gave more weight to sudden increases in the frame features. A separate classifier chose the rule for each clip.

On G.711 the model caught 263 more scream replays and missed 161 more gunshot replays than equal weighting. It made 44 more gunshot false alarms and one more scream false alarm across 23,166 comparisons per sound. Even when I supplied the correct sound type, no run met all four goals on the combined sets. [Results for both codecs and the cutoff checks](docs/hybrid.md).

## Can separate frequency bands help?

I measured four frequency bands in the decoded telephone audio. For gunshots, the model gave more weight to frames with a stronger signal in each band. For screams, it used attention.

In the main G.711 run, gunshot false alarms fell from 42.29% to 41.41% and scream false alarms fell from 47.36% to 45.42%. Replay detection fell from 81.19% to 80.73% for gunshots and from 72.40% to 71.92% for screams.

I tried a second way to set the cutoff using held-out training speakers. Replay detection improved for both sounds in all three runs on both codecs. Gunshot false alarms also rose each time. [Frequency bands, controls and cutoff checks](docs/frequency.md).

## Do separate replay thresholds help?

I used only training speakers to set a different cutoff for each sound. Compared with one shared cutoff on G.711, the model made 19 fewer gunshot false alarms and 455 fewer scream false alarms. It missed 22 more gunshot replays and 312 more scream replays across 23,166 comparisons per sound.

The gunshot cutoff stayed the same. Every gunshot decision that changed came from a clip the model classified as a scream. [How I chose and tested the cutoffs](docs/thresholds.md).

## Limitations

I tested sound recognition and replay detection separately. I haven’t tested real 911 calls or trained Decision to prioritize calls. I wouldn’t use these scores to lower the priority of a call.

The classifier might just be picking up the filter I added. I need to record real pairs before reading much into any of this. I’d record the same sound directly and through a TV with the microphone in the same place, then repeat that across TVs, rooms and phones.

[Method and data sources](docs/method.md) · [Test plan](docs/protocol.md) · [Codec results](docs/results.md) · [All 24 layers](docs/layers.md)

## Run on a Mac

All of it ran on an M1 Pro with 16 GB. Install [uv](https://docs.astral.sh/uv/) and Apple’s Command Line Tools. From the repository directory, run these commands.

```sh
make setup
make run
```

`make setup` creates a local Python environment and builds the AMR codec. `make run` downloads and verifies the inputs, runs the layer 7 experiment and writes the results to `results/`. It uses the Mac GPU when available. It doesn’t play audio or use the microphone.

Allow 6 GB of free space for the default run. On my Mac it took about 8 to 10 minutes after the downloads.

- To repeat the scoring with cached features, run `make score verify`.
- To test all 24 layers, run `make layers` after setup. Allow 18 GB of free space.
- To combine layers 2, 3 and 6, run `make fusion` after setup. Allow 22 GB of free space.
- To train the small neural network and compare it with both linear classifiers, run `make nonlinear` after setup.
- To repeat the matched pair experiments, run `make contrastive` after setup.
- To test the effect of individual recordings, run `make cues` after setup.
- To repeat the adversarial training experiment, run `make adversarial` after setup.
- To try separate penalties for gunshots and screams, run `make separate` after setup.
- To train the temporal CNN and the one-frame control, run `make temporal` after setup. The frame files use an additional 23 GiB.
- To test shared and per-feature attention, run `make attention` after setup. It reuses the same frame files.
- To test attention for screams and transient pooling for gunshots, run `make hybrid` after setup.
- To use frequency bands for gunshots and attention for screams, run `make frequency` after setup.
- To test separate replay thresholds for gunshots and screams, run `make thresholds` after setup.
- To test new live-fire and human scream recordings, run `make external` after setup.
- To train and test the Decision audio connector on Apple silicon, run `make audio-decision` after setup. Then use `make audio-clip CLIP=/path/to/mix.wav` to score a local file.
- To repeat the larger experiment, run `make diverse` after setup. Use `make diverse-clip CLIP=/path/to/mix.wav` for the new connector or `make diverse-linear-clip CLIP=/path/to/mix.wav` for the expanded classifier.
