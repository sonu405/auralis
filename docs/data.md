

mu = -1.4356, sd = 4.9221 (full train, float16 storage, these replace the earlier values).

Thresholds T_DIG = -90, T_SIL = -60, T_GUARD = -46, window 0.5 s, 24×32 log-mel config, sampler 20,000 draws per epoch, 30 epochs, cosine LR, 3 seeds.

=== cnn: last-5-epoch mean per seed ===

     bal4  rec_sp_mu_no  recall_music  recall_noise  recall_silence  recall_speech  train_acc  train_loss  val_loss
0  0.955         0.940         0.946         0.902             1.0          0.973      0.982       0.052     0.116
1  0.948         0.931         0.921         0.898             1.0          0.973      0.979       0.060     0.141
2  0.954         0.939         0.945         0.903             1.0          0.970      0.982       0.054     0.125

mean:
 bal4              0.953
rec_sp_mu_no      0.937
recall_music      0.937
recall_noise      0.901
recall_silence    1.000
recall_speech     0.972
train_acc         0.981
train_loss        0.055
val_loss          0.128
dtype: float64

std:
 bal4              0.004
rec_sp_mu_no      0.005
recall_music      0.014
recall_noise      0.002
recall_silence    0.000
recall_speech     0.002
train_acc         0.001
train_loss        0.004
val_loss          0.013

dtype: float64
         speech  music  noise  silence
speech   113985   1738   1717      190
music       316  84294   5190       38
noise       358   1853  20548       29
silence       0      1      0     6164


The earlier baselines (RMS-only 0.395, B 0.465, C 0.631 on the three real classes) were on a different, balanced val set, so label them as such.