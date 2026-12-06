


# Why 16KHz monotone? 

Speech is well recognized under 8KHz. For music, however, if we want to just classify that its music, then 8KHz is more than 
decent but further classification between music, we must account for music frequencies above 8KHz. 

For our project, most of the classification we need can be done through audio at 8KHz. 
By nyquist theorem, to capture the audio frequencies upto 8KHz, we must sample at 16KHz. 

Also, the audio is usually available in stereo format. For our model, monotone is enough so we convert to that.

