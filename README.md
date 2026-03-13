
# Troika.py

A Python implementation of the **TROIKA** framework, a robust method for heart rate monitoring using wrist-type photoplethysmographic (PPG) signals during intensive physical exercise.

## Overview

This implementation follows the multi-stage framework proposed in the original TROIKA paper, which effectively handles motion artifacts in PPG signals by combining **Signal Decomposition (SSA)**, **Sparse Signal Reconstruction (SSR)**, and **Spectrum Peak Tracking (SPT)**.

### Results

The algorithm successfully tracks heart rate even under significant motion noise (demonstrated using the PPG-DaLiA dataset):

## Core Components

* **Signal Decomposition (SSA):** Uses Singular Spectrum Analysis to decompose the signal and remove motion-corrupted components.
* **Sparse Signal Reconstruction (SSR):** Implements an M-FOCUSS algorithm to reconstruct a sparse spectrum from the processed signals.
* **Spectrum Peak Tracking (SPT):** Tracks the dominant heart rate frequency over time, accounting for harmonic relationships and signal quality using kurtosis.

## Implementation Details

The code is designed with modularity in mind:

```python
from Troika import Troika

# Initialize the framework
tracker = Troika(N=4096, T=8.0, S=2.0)

# Execute on PPG and Accelerometer data
# ppg: numpy array of PPG data
# acc: numpy array of 3-axis accelerometer data
# fs: sampling frequency
heart_rate_history = tracker.execute(ppg, acc, fs=25.0)

```

The difference between paper and my implementation is:

Regarding the SSA implementation, I followed the autogrouping procedure detailed in RSSA, specifically utilizing w-correlation and frequency-based grouping. Furthermore, drawing from the initialization approach in the JOSS paper, I incorporated a kurtosis-based selection criterion, constrained to a predefined range.

These modifications result in a more robust and stable heart rate (HR) estimation.

## Results

The TROIKA framework effectively mitigates motion artifacts by decomposing the PPG signal and reconstructing a sparse spectrum. The following image demonstrates a typical heart rate estimation result obtained using the [PPG-DaLiA](https://archive.ics.uci.edu/dataset/495/ppg+dalia) dataset (series 6 activity 1):

![Result](cache/troika/S6-25hz/result_act_1_1.png)
![Corresponded-Bland-Altman](cache/troika/S6-25hz/bland_altman_1_1.png)

However, there still have serial series which cannot estminate quite fit. Might because tracking to harmonic spectrum or other reason:
![Result-unfit](cache/troika/s1-64hz/result_act_3_3.png)
![Corresponded-Bland-Altman](cache/troika/s1-64hz/bland_altman_3_3.png)  

## References

This implementation is based on the following research:

1. **Framework:** [Z. Zhang, Z. Pi, and B. Liu, “TROIKA: A general framework for
 heart rate monitoring using wrist-type photoplethysmographic signals
 during intensive physical exercise,” IEEE Transactions on Biomedical
 Engineering, vol. 62, no. 2, pp. 522–531, 2015.](https://arxiv.org/pdf/1409.5181)
2. **Sparse Reconstruction:** Cotter, S. F., Rao, B. D., Engan, K., & Kreutz-Delgado, K. (2005). [Sparse solutions to linear inverse problems with multiple measurement vectors IEEE Transactions on Signal Processing, 53(7), 2477–2488.](https://www.google.com/search?q=https://www.researchgate.net/profile/Kjersti-Engan/publication/3319305_Sparse_solutions_to_linear_inverse_problems_with_multiple_measurement_vectors/links/0912f5092299976f26000000/Sparse-solutions-to-linear-inverse-problems-with-multiple-measurement-vectors.pdf) 
3. **Signal Decomposition:** Singular Spectrum Analysis with R.