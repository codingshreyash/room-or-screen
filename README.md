# Room or Screen

I started with a question about 911 calls. A caller is speaking calmly, but someone is screaming in the background. How much should that scream affect the priority of the call? What if it’s coming from a TV?

The caller’s words could be identical in both cases. Even a transcript that says `[screaming]` leaves out the part I care about. **Can a model tell where the scream came from?**

My hypothesis is that the early layers of a speech recognizer retain clues about playback. I wanted to see if those clues survive telephone compression and carry over to TV brands the model hasn’t heard during training.

## How I tested it

I made two versions of each two-second clip. I kept the voice, background sound, room response and volume the same. In one version, I filtered the background sound to simulate a TV speaker. I passed both versions through the same telephone channel.

I used [NVIDIA’s Nemotron 3.5 ASR encoder](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) without changing its weights. I trained a small classifier on the output of each of its 24 layers. Each classifier heard one clip at a time.

I tested 33 simulated TV profiles from 19 brands. For each TV, I excluded its entire brand from training and threshold selection.

- A **false alarm** means the classifier reported a TV replay when I hadn’t added the TV filter.
- **Replay detection** is the share of simulated replays the classifier caught.

## Why I track both rates

In one test, I limited the audio to 300–3,400 Hz on 40 gunshot clips to approximate a telephone line. Training with three telephone codecs cut the false alarm rate by 21.3 percentage points. That looked promising until I counted the replays the classifier missed.

| Layer 7 training | False alarms | Replay detection |
|---|---:|---:|
| Original audio | 82.1% | 94.3% |
| Original audio plus G.711, G.722 and Opus | 60.8% | 80.3% |

When I adjusted the threshold to catch the same 94.3% of replays, false alarms went back up to **81.5%**. I needed the test labels to make that comparison. On a new call, I wouldn’t have them.

## What I found in the early layers

I trained and tested on G.711 µ-law, a telephone codec. I set each classifier’s threshold using training data. Then I tested 160 additional gunshots and 160 additional screams with 32 new room responses.

| Sound | Layer | False alarms | Replay detection |
|---|---:|---:|---:|
| Gunshot | 7 | 62.6% | 83.8% |
| Gunshot | 2 | 56.0% | 85.0% |
| Scream | 7 | 66.7% | 82.5% |
| Scream | 2 | 56.2% | 79.3% |

Layer 2 produced fewer false alarms for both sounds. It caught slightly more gunshot replays and missed more scream replays. I singled out layer 2 after seeing these results. On both smaller sets, it caught fewer gunshot replays than layer 7.

I think the encoder picks up some of the changes I simulated. I still wouldn’t trust it to identify the source. Even at layer 2, the classifier labeled more than half of the clips without the TV filter as replays.

## What if I combine layers 2, 3 and 6?

I trained one classifier on all three layers. On 192 new gunshots and 192 new screams sent through G.711, it made fewer false alarms than layer 7 in every group of TV brands. It caught 80.8% of gunshot replays, up from 80.4%. It caught 71.4% of scream replays, down from 74.4%.

I lowered the cutoff and tested another 128 clips of each sound. The gap for screams narrowed to 14 fewer detections in 4,224 comparisons. The classifier still labeled **60.1% of the screams without a TV filter** as replays. [See the two tests and the effect of the cutoff](docs/fusion.md).

## Does a small neural network help?

I replaced the linear classifier with a network that has 32 hidden units. On the set of 128 screams, false alarms fell from 60.1% to 57.8%. Replay detection also fell, from 80.8% to 77.1%. That cost 156 detections across the 33 TV profiles.

The network beat layer 7 on all four measures in one test with 80 new recordings. I trained it twice more with different random starting weights. Neither repeat met all four goals. [See the results for both sounds and both codecs](docs/nonlinear.md).

## What would convince me

I’d like to record the same sound directly and through a physical TV, with the microphone in the same place. I’d repeat that test with different TVs, rooms and phones.

So far, I’ve simulated TV playback. I haven’t tested real 911 calls. **I wouldn’t use this score to lower the priority of a call.**

[Method and data sources](docs/method.md) · [Test plan](docs/protocol.md) · [Codec results](docs/results.md) · [All 24 layers](docs/layers.md)

## Run on a Mac

I ran this on an M1 Pro with 16 GB of memory. Install [uv](https://docs.astral.sh/uv/) and Apple’s Command Line Tools. From the repository directory, run these commands.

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
