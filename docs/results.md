# What changed on the telephone channels?

## Original test

Each cell gives **false alarms / replays detected** at the default cutoff. Lower is better for the first number. Higher is better for the second. Each row uses the same 40 gunshots or 40 screams. A mixed probe saw clean, G.711, G.722 and Opus audio during training.

| Channel | Gunshots, clean | Gunshots, mixed | Screams, clean | Screams, mixed |
|---|---:|---:|---:|---:|
| Filter only | 82.1% / 94.3% | 60.8% / 80.3% | 78.1% / 89.9% | 62.0% / 78.3% |
| G.711 µ-law | 71.1% / 85.8% | 27.7% / 60.5% | 69.8% / 80.5% | 46.2% / 60.8% |
| G.722 | 14.2% / 55.6% | 19.4% / 60.6% | 36.1% / 58.9% | 35.5% / 62.0% |
| Opus | 29.9% / 62.5% | 27.0% / 62.0% | 42.7% / 64.4% | 40.3% / 63.7% |
| AMR-NB | 19.2% / 29.7% | 7.2% / 19.8% | 22.5% / 33.7% | 19.2% / 26.7% |

The original 82.1% figure came from the filter alone. Adding G.711 changes the test signal, even for the clean probe. Compare the two probes **within** a row.

On the filter test, mixed training reduced gunshot false alarms by 21.3 percentage points. It also reduced replay detection by 14.0 points. The approximate 95% intervals for these reductions were 5.5 to 38.6 points and 5.1 to 23.3 points.

AMR-NB stayed out of training. The 7.2% false alarm rate looks good until you see that the probe missed four out of five simulated gunshot replays. On 30 fresh gunshots, the mixed probe gave 16.9% false alarms and detected 31.5% of replays. Its AUROC was 0.622, close to 0.623 for the clean probe.

## Equal detection

Use the test labels to find the point where each probe catches the same number of replays. This is a diagnostic. The cutoff is unknown for a future recording.

| Original gunshots | Detection target | Clean false alarms | Mixed false alarms | Channel specialist false alarms |
|---|---:|---:|---:|---:|
| Filter only | 94.3% | 82.1% | 81.5% | 78.9% |
| G.711 µ-law | 85.8% | 71.1% | 65.7% | 59.5% |

On the filter test, almost all of the apparent gain from mixed training disappears at equal detection. We saw the same pattern on 160 additional gunshots in 32 other rooms. At the original cutoff, mixed training reduced false alarms from 89.8% to 66.8%. Detection fell from 95.3% to 83.8%. At equal detection, the false alarm rates were 89.8% and 89.2%.

## G.711 with a cutoff set on training audio

After the first comparison, we trained a probe only on G.711. We used its training scores to choose a cutoff that aims to keep 80% of replays. We compared this probe with the original clean probe at zero. This changes both training and cutoff. We fixed both choices before the additional check.

| G.711 set | Clean false alarms | Specialist false alarms | Clean detection | Specialist detection |
|---|---:|---:|---:|---:|
| 40 original gunshots | 71.1% | 59.2% | 85.8% | 85.7% |
| 30 fresh gunshots | 71.1% | 68.6% | 83.3% | 84.3% |
| 160 additional gunshots | 75.7% | 62.6% | 88.9% | 83.8% |
| 40 original screams | 69.8% | 63.5% | 80.5% | 81.4% |
| 30 fresh screams | 62.2% | 58.2% | 80.7% | 77.5% |
| 160 additional screams | 64.7% | 66.7% | 79.0% | 82.5% |

On the 160 additional gunshots, false alarms fell by 13.1 percentage points. The paired 95% interval for this reduction spans 6.8 to 19.4 points. Detection fell by 5.1 points. Its interval ranges from a loss of 11.2 points to a gain of 1.0 point. On screams the false alarm rate rose by 2.0 points. Its interval ranges from a reduction of 5.3 points to an increase of 10.9 points.

At equal detection of 88.9% on these additional gunshots, the G.711 specialist gave 68.8% false alarms. The clean probe gave 75.7%. This result uses test labels to match detection.

### Which TVs were difficult?

Each row below uses the same 160 additional gunshots on G.711. The reference never goes through a TV. Its score can change across rows because each row uses a different fitted probe.

| Held-out group | Profiles | Clean false alarms | Specialist false alarms | Clean detection | Specialist detection |
|---|---:|---:|---:|---:|---:|
| 0, LG and Samsung | 11 | 80.6% | 59.4% | 90.3% | 75.2% |
| 1 | 8 | 71.9% | 65.0% | 90.1% | 90.4% |
| 2 | 7 | 80.0% | 65.0% | 94.4% | 93.6% |
| 3 | 7 | 68.1% | 62.5% | 79.9% | 80.0% |

The specialist reduced false alarms in every group on these gunshots. Most of the lost detections came from the LG and Samsung group. The smaller set of 30 fresh gunshots showed fewer false alarms in only two groups. Performance depends on the recordings as well as the held-out brands.

## Result files

The CSV files use fractions. Multiply a rate by 100 to get a percentage.

- [Main results](../results/summary.csv), [counts for each TV](../results/by_tv.csv) and [paired differences](../results/differences.csv) compare mixed and clean training at each cutoff.
- [Specialist results](../results/specialists.csv) include the follow-up sets and all three cutoffs. [Per-TV rates](../results/specialist_by_tv.csv) and [paired changes](../results/specialist_changes.csv) compare the specialist at `retain_replays` with the clean probe at `zero`.
- [Equal-detection results](../results/matched_detection.csv) use the clean probe's detection rate or an 80% target. See the [method](method.md) for the calculation.
