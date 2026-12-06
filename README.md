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