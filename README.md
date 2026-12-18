# Room or Screen

Can a speech model tell when a background gunshot or scream came from a TV?

We made two versions of each clip. Both contain the same voice, sound and room response. One version also has a filter that simulates a TV speaker. We passed both versions through the same telephone channel.

A **false alarm** means the classifier called the version without the TV filter a replay. **Detection** tells us how many simulated replays it caught.

## Which layer worked best?

We [tested all 24 encoder layers](docs/layers.md). On 160 additional G.711 gunshots, layer 2 gave 56.0% false alarms and 85.0% detection. Layer 7 gave 62.6% and 83.8%. Layer 2 missed more scream replays. Its gunshot advantage also varied across sets.

The comparisons below use layer 7.

## Did telephone training help?

The original 82% result came from a 300–3,400 Hz filter. We repeated that test on the same 40 gunshots.

| Training | False alarms | Replays detected |
|---|---:|---:|
| Original audio | 82.1% | 94.3% |
| Original audio plus G.711, G.722 and Opus | 60.8% | 80.3% |

The second classifier missed more replays. When we matched detection at 94.3%, its false alarm rate rose to **81.5%**. We used test labels to match the rates. We could not set that cutoff in advance.

## What happened on G.711?

We trained a separate classifier on G.711 µ-law audio. We set its cutoff using the training clips. Then we compared it with the original classifier on 320 new recordings. Both classifiers heard G.711 audio with 32 new room responses.

| Sound | Original false alarms | G.711 false alarms | Original detection | G.711 detection |
|---|---:|---:|---:|---:|
| 160 gunshots | 75.7% | 62.6% | 88.9% | 83.8% |
| 160 screams | 64.7% | 66.7% | 79.0% | 82.5% |

For gunshots, false alarms fell in all four groups of TV brands. The classifier still marked more than half of the gunshot references as replays.

## What this test can show

We tested 33 simulated TV profiles from 19 brands. For each test, we kept the entire brand out of training. We used measured room responses and real codec software. We did not record physical TVs or emergency calls. **Do not use this score to dismiss a sound on a call.**

[See the results by codec and TV group](docs/results.md) · [Read the method](docs/method.md) · [Check the test plan](docs/protocol.md)

## Run on a Mac

We used an M1 Pro with 16 GB of memory. Allow 6 GB of free space. Install [uv](https://docs.astral.sh/uv/) and Apple's Command Line Tools. From the repository directory, run these commands.

```sh
make setup
make run
```

The first command creates a local Python environment and builds the AMR codec. The second downloads and checks the inputs, runs the tests, and writes the results to `results/`. It uses the Mac GPU when available. It does not play audio or access the microphone. Allow about 8 to 10 minutes on this Mac after the downloads.

The default run trains small classifiers on layer 7 of the frozen Nemotron ASR encoder. Nemotron Decision is outside this test. To repeat the scoring with cached features, run `make score verify`. To test all 24 layers after setup, run `make layers`. Allow 18 GB of free space for the full sweep.
