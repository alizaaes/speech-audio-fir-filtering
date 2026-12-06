# Speech Audio Noise Reduction Using FIR Filters

**Course:** Numerical Computing Systems  
**Department:** Department of Electrical Engineering & Technology, University of Lahore  
**Program:** BS Embedded Systems  
**Instructor:** Sir Asim  

---

## Overview

This project implements a complete digital signal processing (DSP) and numerical computing pipeline in Python to analyze, corrupt, and filter clean human speech. Using a mono speech sample from the public **LJ Speech Dataset**, the system simulates real-world acoustic and electrical interference (white Gaussian noise at multiple SNR levels and 50 Hz power-line hum), verifies Discrete Fourier Transform (DFT) implementations from scratch against Fast Fourier Transform (FFT), and designs linear-phase Type I Finite Impulse Response (FIR) filters to attenuate noise and evaluate quantitative restoration metrics.

---

## Team Members & Contributions (20% Equal Share Each)

| Group Member | SAP ID | Share | Primary Role & Responsibilities |
| :--- | :--- | :---: | :--- |
| **Mansoor Ali** | `70190498` | 20% | Dataset selection, Task 1 audio loading, sample-rate/peak/RMS calculation, clean speech waveform plotting, and introduction write-up. |
| **Fatima Alfarhan** | `70187433` | 20% | Task 2 white Gaussian noise generation (`20 dB`, `10 dB`, `0 dB`), 50 Hz sinusoidal hum modeling, combined noise synthesis, and input SNR verification. |
| **Muhammad Abdullah** | `70191004` | 20% | Task 3 FFT spectral analysis of clean and noisy signals, Direct DFT (nested-loop) and Matrix DFT implementation, and numerical error verification against FFT. |
| **Aliza Arshad** | `70190476` | 20% | Task 5 low-pass (`101-tap`) and notch (`1,001-tap`) FIR filter design via SciPy `firwin`, plus impulse, magnitude, and unwrapped phase response plotting and analysis. |
| **Muhammad Muaz Majid** | `70190478` | 20% | Task 6 linear convolution filtering, FIR group-delay compensation and clean reference alignment, output SNR/MSE evaluation, listening assessment, and conclusion. |

---

## Project Structure

```text
Speech-Audio-Noise-Reduction-FIR/
├── audio/
│   ├── clean.wav                  # Original LJ Speech sample (LJ001-0001.wav, 22,050 Hz)
│   ├── noisy_20dB.wav             # Clean speech + 20 dB white Gaussian noise
│   ├── noisy_10dB.wav             # Clean speech + 10 dB white Gaussian noise
│   ├── noisy_0dB.wav              # Clean speech + 0 dB white Gaussian noise
│   ├── noisy_50hz.wav             # Clean speech + 50 Hz sinusoidal hum
│   ├── combined_noisy.wav         # Clean speech + 10 dB white noise + 50 Hz hum
│   ├── lowpass_filtered.wav       # Combined noisy signal filtered via 101-tap Low-Pass FIR
│   └── notch_filtered.wav         # Combined noisy signal filtered via 1,001-tap Notch FIR
├── graphs/                        # Generated time-domain, FFT/DFT, and filter response plots
├── main.py                        # Main Python processing & visualization script
├── README.md                      # Project documentation
└── Speech_Audio_Filtering_Group_Report_Final_v7.pdf
```

---

## Prerequisites & Installation

Ensure you have **Python 3.8+** installed, then install the required scientific computing and audio processing libraries:

```bash
pip install numpy scipy matplotlib soundfile
```

### Libraries Used
* **NumPy (`numpy`)**: Signal generation, power/SNR calculations, nested-loop & matrix DFT arithmetic.
* **SciPy (`scipy.signal`)**: Windowed-sinc FIR filter design (`firwin`), frequency response analysis (`freqz`), and fast linear convolution (`fftconvolve`).
* **Matplotlib (`matplotlib.pyplot`)**: Time-domain waveforms, FFT/DFT magnitude comparisons, and impulse/magnitude/phase plots.
* **SoundFile (`soundfile`)**: Reading and writing uncompressed WAV audio files.

---

## How to Run

1. Place the clean mono speech recording (`LJ001-0001.wav`) inside the `audio/` directory as `clean.wav`.
2. Execute the main script from the root project directory:
   ```bash
   python main.py
   ```
3. All processed `.wav` outputs will be saved to `audio/`, and all 17 diagnostic figures will be exported to `graphs/`.

---

## Processing Pipeline & Key Results

### 1. Audio Characterization (Task 1)
* **Source:** `LJ001-0001.wav` (LJ Speech Dataset)
* **Sample Rate:** $22,050\text{ Hz}$ (Mono, 1 channel)
* **Length & Duration:** $212,893\text{ samples}$ ($9.655\text{ seconds}$)
* **Amplitude Metrics:** $\text{Peak} = 0.864929$, $\text{RMS} = 0.096776$

### 2. Noise Synthesis & Input SNR (Task 2)
* **White Gaussian Noise:** Generated at target SNRs of **$20\text{ dB}$**, **$10\text{ dB}$**, and **$0\text{ dB}$**.
* **50 Hz Sinusoidal Hum:** Modeled with amplitude $A = 0.1 \times \text{Peak} = 0.086493$, yielding an input SNR of **$3.99\text{ dB}$**.
* **Combined Interference:** $10\text{ dB}$ white Gaussian noise + $50\text{ Hz}$ hum, yielding an overall input SNR of **$3.02\text{ dB}$**.

### 3. Spectral & DFT Verification (Task 3)
* **FFT Analysis:** Confirmed clean speech energy lies predominantly below $4,000\text{ Hz}$, while the combined noisy spectrum exhibits a sharp peak at $50\text{ Hz}$ and an elevated broadband noise floor.
* **DFT Implementation ($N = 32$):** Verified against `np.fft.fft` with machine-precision agreement:
  * **Direct DFT (Nested Loops) Max Error:** $4.60 \times 10^{-15}$
  * **Matrix DFT (Vandermonde Matrix) Max Error:** $4.69 \times 10^{-15}$

### 4. Linear-Phase FIR Filter Design (Task 5)
Two Type I symmetric FIR filters were designed via `scipy.signal.firwin` (Hamming window):
* **Low-Pass FIR Filter:** $M = 101\text{ taps}$ (Order $100$), cutoff $= 4,000\text{ Hz}$, group delay $= 50\text{ samples}$ ($\approx 2.27\text{ ms}$), stopband attenuation $> 55\text{ dB}$.
* **Band-Stop (Notch) FIR Filter:** $M = 1,001\text{ taps}$ (Order $1,000$), stopband $= 48\text{–}52\text{ Hz}$, group delay $= 500\text{ samples}$ ($\approx 22.68\text{ ms}$).

### 5. Filtering Performance & Assessment (Task 6)
Filtered signals were aligned by compensating for exact linear-phase group delay $D = (M - 1) / 2$ against identically filtered clean reference signals:

| Metric | Low-Pass Filter ($4,000\text{ Hz}$) | Notch Filter ($48\text{–}52\text{ Hz}$) |
| :--- | :---: | :---: |
| **Input SNR (Combined Noisy)** | $3.02\text{ dB}$ | $3.02\text{ dB}$ |
| **Output SNR** | $3.35\text{ dB}$ | $3.72\text{ dB}$ |
| **SNR Improvement** | **$+0.33\text{ dB}$** | **$+0.70\text{ dB}$** |
| **Mean Squared Error (MSE)** | $0.004075$ | $0.003965$ |

* **Key Takeaway:** Narrowband interference ($50\text{ Hz}$ hum) can be selectively targeted without degrading vocal clarity, whereas broadband white Gaussian noise overlaps the core speech intelligibility band ($300\text{–}3,400\text{ Hz}$), illustrating the fundamental trade-off of static frequency-selective FIR filtering.

---

## References

1. Ito, K. & Johnson, L. (2017). *The LJ Speech Dataset*. https://keithito.com/LJ-Speech-Dataset/
2. Harris, C. R. et al. (2020). Array programming with NumPy. *Nature*, 585, 357–362.
3. Virtanen, P. et al. (2020). SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python. *Nature Methods*, 17, 261–272.
4. Hunter, J. D. (2007). Matplotlib: A 2D Graphics Environment. *Computing in Science & Engineering*, 9(3), 90–95.
5. Bechtold, B. *Python-SoundFile Documentation*. https://python-soundfile.readthedocs.io/
