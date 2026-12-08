## The goal
A PyTorch model that takes about half a second of 16 kHz audio and says speech,
music or noise, and keeps working on recordings it has never heard.


1. Fixed input: Every clip becomes the same 24 × 32 log-mel picture (512-point
   FFT, hop of 256, 24 bands). 
2. A model the board can run: A small depthwise separable CNN, about 100K
   parameters or fewer, with only ReLU, convolution and batch norm. The laptop
   version can then be quantized and ported without redesign.

# Classes Aiming for classifying
1. Music
2. Noise
3. Speech
4. Silence

# Resournces
Audio Processing (using librosa): https://www.youtube.com/playlist?list=PL-wATfeyAMNqIee7cH3q1bh4QJFAaeNv0

# Datasets
1. MUSAN
2. UrbanSound8K (excluding children_playing (speech) and street_music (music))


Four requirements make that goal precise:

## The parts

Part 1: data in three folders.
    Put speech, music and noise clips into three folders, load them with
    torchaudio, convert to 16 kHz mono, and print the clip count per class. 

**Part 2: the feature function.** Write one function that turns audio into the
24 × 32 picture, and plot one example per class side by side. 

*Done when:* you can point at the plot and say how speech, music and noise
differ. This is where the Velardo videos pay off.

**Part 3: windows and the split.** Cut clips into half-second windows and split by source file. Add a check that no file appears in two splits. *Done when:* the check passes and you know the window count in each split.

**Part 4: baselines, from dumb to less dumb.**
- **4a, the course version:** zero-crossing rate, RMS and spectral centroid fed to a simple classifier. This covers the hand-crafted features the Signals brief asks for.
- **4b:** a small MLP on the flattened picture, which is our original model.

*Done when:* you have two accuracy numbers. Everything later has to beat these.

**Part 5: the CNN.** Train the depthwise separable CNN on the same split, and print the accuracy and a confusion matrix. *Done when:* you can say whether the CNN beats the MLP, and by how much.

**Part 6: robustness.** Add noise at several SNR levels to the test set, plus the Rayleigh and Nakagami-m fading cases from the course. Then retrain with the same noise as augmentation. *Done when:* you have an accuracy-versus-SNR plot with and without augmentation.

**Part 7: freeze it.** Record some clips of your own and test on them. Then save the weights, the feature settings and a few test clips with their expected outputs. This is the "golden model" that the board must match later. *Done when:* the final numbers are written down.

Quantization and the STM32 come after part 7.

Part 4: goal and plan
The goal

Part 4 answers two questions before you build the CNN:

What score is the floor? If a logistic regression on three numbers (RMS, ZCR, centroid) already gets 85%, the CNN has to beat 85%, and "the CNN gets 90%" means much less than it sounds. These baselines are the numbers Part 5 is judged against.
Does the dataset contain shortcuts? A model can score well by learning something that isn't "what the sound is": the loudness of a dataset, the sample rate of a source, the dataset's recording style. If level alone separates speech, music and noise, a CNN will happily use it and fail on your own recordings. Part 4 finds that out cheaply, with models that take seconds to train.

It is also your first PyTorch training loop (baseline D), which Part 5 reuses.

What each baseline tells you
Baseline	Input	What it tells you
A	RMS threshold	Silence is separable by level (should be ~100%, since you defined it that way). This is a labelling sanity check, not a result.
B	RMS, ZCR, centroid	The "course version": how far three hand-made features get.
C	24 band means (time-averaged log-mel)	How much spectral shape alone gives, with no temporal information.
D	Flattened 24×32 MLP	Adds time structure, with no convolution. Closest to the CNN, so the CNN must beat this one in particular.
RMS-only 4-class	RMS	Loudness leak check. Well above chance on speech/music/noise means a gain shortcut.
B on shuffled labels	Same as B	Pipeline leak check. Must land near 25%.
What to do, in order, before writing code

1. Decide the labelled table. You said you want one file, so there is no windows_labeled.csv. Use windows.csv, which now has the label column. Drop rows where label == "drop". Confirm the four classes exist in train and val.

2. Sample, seeded. Up to 5000 train and 2000 val windows per class. Check first that the counts per class and split are large enough (silence may be the limiting class). Keep path, start_sample, category, dataset, original_label, group_id, so you can break results down by source later. Don't touch test.

3. Extract features once and cache them. For each sampled window: load, mono, resample, slice 8000 samples, then compute ZCR, spectral centroid and the 24×32 log-mel (RMS is already in the table). Save one .npz containing features, labels and the source columns. This is the slow step, so cache it and never repeat it.

The centroid needs a power spectrum. Decide now whether to compute it from the full STFT (mean over frames) or from the whole window. Pick one and write it down.
Use the same loader as windows.csv, so the RMS and the audio agree. Spot-check a few windows by recomputing the RMS.

4. Standardise with train statistics only. For the features, per-feature mean and std from train. For the log-mel, one global mean and one global std (single numbers), never per clip. Save these values, since they go into the golden model later.

5. Train and score the baselines on val. A, B, C, D, then the confusion matrix, per-class recall and balanced accuracy, plus the 3-class number (silence merged into noise).

6. Break down results by source. Silence recall split by origin (speech-, music- or noise-derived), and noise recall split by MUSAN versus UrbanSound8K.

7. Run the shortcut checks. RMS-only 4-class, and B with shuffled labels.

8. Write the notes file. The table, the best baseline's confusion matrix, the RMS-only and shuffled results, and the config values (thresholds, seed, sample sizes).

Things to watch for
Silence is easy by construction. Judge models on speech, music and noise. Silence accuracy tells you about your labelling, not your model.
Silence has mixed origins. Silence windows come from speech, music and noise recordings (plus the custom file). Report silence recall by origin so you know whether the model handles all of them.
Noise is two sources. MUSAN and UrbanSound8K differ in sample rate, length and padding. If noise recall is high on one and low on the other, the model may be recognising the dataset.
Val is balanced by design. Accuracy on a balanced set is readable but isn't what deployment looks like. That's fine for now.
Music val has only about 5 artists. Small differences between baselines on music are noise, so don't over-read 1 to 2 points.
Test stays locked. Use val for every decision. Test is touched once, at the end.
What "done" looks like

You have one table (baseline × 4-class balanced accuracy × 3-class accuracy × per-class recall), a confusion matrix for the best baseline, the RMS-only number, the shuffled-label number near 25%, and a notes file. If the shuffled-label run is not near chance, or RMS-only is far above chance on speech/music/noise, stop and investigate before Part 5.

Do you want to start with steps 1 to 3 (sample and cache the features)? That's the part that needs careful code, and the rest is quick once the cache exists.


# TLDR

A PyTorch model that takes about half a second of 16 kHz audio and labels it
speech, music, noise or silence, and keeps working on recordings it has never
heard.

Classes: speech, music, noise, silence.
Chatter: crowd chatter is noise unless one speaker clearly stands out.
Input: a 24 × 32 log-mel picture (512-point FFT, hop of 256, 24 bands).
Level: one fixed gain across the whole dataset, with no per-clip loudness
normalisation, so silence stays quiet.
Pause windows: windows cut from speech or music that are below the silence
threshold become silence, or get dropped.
Split: by source recording, using UrbanSound8K's own folds for the noise data.
Model size: a small depthwise separable CNN, about 100K parameters or fewer.
Order: the model runs perfectly on the computer first. Quantization and the STM32 come after.
