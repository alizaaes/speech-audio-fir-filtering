
from py_compile import main

import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
from pathlib import Path

# Locate project folders
BASE_DIR = Path(__file__).parent
AUDIO_DIR = BASE_DIR / "audio"
GRAPH_DIR = BASE_DIR / "graphs"

# Load clean audio
audio_path = AUDIO_DIR / "clean.wav"
audio, sample_rate = sf.read(audio_path)

# Calculate audio properties
number_of_samples = len(audio)
duration = number_of_samples / sample_rate
peak_amplitude = np.max(np.abs(audio))
rms = np.sqrt(np.mean(audio ** 2))

# Display results
print("\nTASK 1: CLEAN AUDIO ANALYSIS")
print("----------------------------")
print("Sample Rate:", sample_rate, "Hz")
print("Number of Samples:", number_of_samples)
print("Duration:", duration, "seconds")
print("Peak Amplitude:", peak_amplitude)
print("RMS:", rms)

# Create time axis
time = np.arange(number_of_samples) / sample_rate

# Plot waveform
plt.figure(figsize=(12, 4))
plt.plot(time, audio)
plt.title("Original Clean Speech Signal")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid(True)

# Save graph
GRAPH_DIR.mkdir(exist_ok=True)
plt.savefig(GRAPH_DIR / "clean_waveform.png")

plt.show()

# =====================================
# TASK 2: ADDING NOISE TO SPEECH
# =====================================

# Function to calculate signal power
def calculate_power(signal):
    return np.mean(signal ** 2)


# Function to calculate SNR
def calculate_snr(clean, noisy):
    noise = noisy - clean

    signal_power = calculate_power(clean)
    noise_power = calculate_power(noise)

    return 10 * np.log10(signal_power / noise_power)


# Function to add white Gaussian noise
def add_white_noise(clean, snr_db):

    signal_power = calculate_power(clean)

    # Calculate required noise power
    noise_power = signal_power / (10 ** (snr_db / 10))

    # Generate random noise
    noise = np.random.normal(
        0,
        np.sqrt(noise_power),
        len(clean)
    )

    return clean + noise


# Create noisy audio files
snr_values = [20, 10, 0]

for snr in snr_values:

    noisy_audio = add_white_noise(audio, snr)

    actual_snr = calculate_snr(audio, noisy_audio)

    filename = AUDIO_DIR / f"noisy_{snr}dB.wav"

    sf.write(filename, noisy_audio, sample_rate)

    print(f"\nTarget SNR: {snr} dB")
    print(f"Actual SNR: {actual_snr:.2f} dB")

    # Plot noisy waveform
    plt.figure(figsize=(12, 4))
    plt.plot(time, noisy_audio)
    plt.title(f"Noisy Speech Signal - {snr} dB SNR")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.grid(True)

    plt.savefig(GRAPH_DIR / f"noisy_{snr}dB.png")
    plt.show()

# =====================================
# TASK 2: ADDING 50 Hz HUM
# =====================================

# Set the amplitude of the hum
hum_amplitude = 0.1 * peak_amplitude

# Generate 50 Hz sinusoidal interference
hum = hum_amplitude * np.sin(2 * np.pi * 50 * time)

# Add hum to clean speech
noisy_50hz = audio + hum

# Calculate actual SNR
actual_snr = calculate_snr(audio, noisy_50hz)

# Save noisy audio
sf.write(
    AUDIO_DIR / "noisy_50Hz.wav",
    noisy_50hz,
    sample_rate
)

# Display results
print("\n50 Hz HUM ANALYSIS")
print("------------------")
print("Hum Frequency: 50 Hz")
print("Hum Amplitude:", hum_amplitude)
print("Actual SNR:", round(actual_snr, 2), "dB")

# Plot waveform
plt.figure(figsize=(12, 4))
plt.plot(time, noisy_50hz)
plt.title("Speech with 50 Hz Hum")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid(True)

plt.savefig(GRAPH_DIR / "noisy_50Hz.png")
plt.show()

# =====================================
# TASK 2: COMBINED NOISE
# =====================================

# Generate white noise at 10 dB
white_noisy = add_white_noise(audio, 10)

# Extract the white noise component
white_noise = white_noisy - audio

# Combine white noise and 50 Hz hum
combined_noisy = audio + white_noise + hum

# Calculate actual SNR
combined_snr = calculate_snr(audio, combined_noisy)

# Save combined noisy audio
sf.write(
    AUDIO_DIR / "combined_noise.wav",
    combined_noisy,
    sample_rate
)

# Display results
print("\nCOMBINED NOISE ANALYSIS")
print("-----------------------")
print("White Noise Target SNR: 10 dB")
print("Hum Frequency: 50 Hz")
print("Actual Combined SNR:", round(combined_snr, 2), "dB")

# Plot combined noisy signal
plt.figure(figsize=(12, 4))
plt.plot(time, combined_noisy)
plt.title("Speech with White Noise and 50 Hz Hum")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid(True)

plt.savefig(GRAPH_DIR / "combined_noise.png")
plt.show()

# =====================================
# TASK 3: FREQUENCY ANALYSIS USING FFT
# =====================================

# Calculate FFT of clean and noisy signals
clean_fft = np.fft.rfft(audio)
noisy_fft = np.fft.rfft(combined_noisy)

# Generate frequency axis
frequencies = np.fft.rfftfreq(
    len(audio),
    d=1/sample_rate
)

# Calculate magnitude
clean_magnitude = np.abs(clean_fft)
noisy_magnitude = np.abs(noisy_fft)

# Plot frequency spectrum
plt.figure(figsize=(12, 5))

plt.plot(frequencies, clean_magnitude, label="Clean Speech")
plt.plot(frequencies, noisy_magnitude, label="Combined Noisy Speech", alpha=0.7)

plt.title("Frequency Spectrum of Clean and Noisy Speech")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.xlim(0, 5000)
plt.legend()
plt.grid(True)

plt.savefig(GRAPH_DIR / "fft_comparison.png")
plt.show()

print("\nTASK 3: FFT ANALYSIS")
print("-------------------")
print("FFT analysis completed.")
print("Number of frequency points:", len(frequencies))

# =====================================
# TASK 3: DFT USING DIRECT AND MATRIX METHODS
# =====================================

# Select a short section of 32 samples
N = 32
x = audio[:N]

# ---------- DIRECT DFT ----------

direct_dft = np.zeros(N, dtype=complex)

for k in range(N):
    for n in range(N):
        direct_dft[k] += x[n] * np.exp(-2j * np.pi * k * n / N)


# ---------- MATRIX DFT ----------

n = np.arange(N)
k = np.arange(N)

DFT_matrix = np.exp(
    -2j * np.pi * np.outer(k, n) / N
)

matrix_dft = DFT_matrix @ x


# ---------- FFT FOR COMPARISON ----------

fft_result = np.fft.fft(x)

# Calculate differences
direct_difference = np.max(
    np.abs(direct_dft - fft_result)
)

matrix_difference = np.max(
    np.abs(matrix_dft - fft_result)
)

# Display results
print("\nDFT COMPARISON")
print("--------------")
print("Direct DFT vs FFT difference:", direct_difference)
print("Matrix DFT vs FFT difference:", matrix_difference)

# Plot comparison
plt.figure(figsize=(10, 5))

plt.plot(np.abs(fft_result), label="FFT")
plt.plot(np.abs(direct_dft), "--", label="Direct DFT")
plt.plot(np.abs(matrix_dft), ":", label="Matrix DFT")

plt.title("Comparison of DFT Methods")
plt.xlabel("Frequency Index")
plt.ylabel("Magnitude")
plt.legend()
plt.grid(True)

plt.savefig(GRAPH_DIR / "dft_comparison.png")
plt.show()

# =====================================
# TASK 5: FIR FILTER DESIGN
# =====================================

from scipy.signal import firwin, freqz

# ---------- LOW-PASS FILTER ----------

lowpass_taps = 101
lowpass_cutoff = 4000

lowpass_coefficients = firwin(
    lowpass_taps,
    lowpass_cutoff,
    fs=sample_rate,
    pass_zero="lowpass"
)


# ---------- NOTCH FILTER ----------

notch_taps = 1001

notch_coefficients = firwin(
    notch_taps,
    [48, 52],
    fs=sample_rate,
    pass_zero="bandstop"
)


# ---------- FREQUENCY RESPONSE ----------

# Low-pass response
freq_lp, response_lp = freqz(
    lowpass_coefficients,
    worN=4096,
    fs=sample_rate
)

# Notch response
freq_notch, response_notch = freqz(
    notch_coefficients,
    worN=4096,
    fs=sample_rate
)


# ---------- PLOT LOW-PASS RESPONSE ----------

plt.figure(figsize=(12, 5))

plt.plot(
    freq_lp,
    20 * np.log10(np.maximum(np.abs(response_lp), 1e-10))
)

plt.title("Low-Pass FIR Filter Frequency Response")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude (dB)")
plt.grid(True)

plt.savefig(GRAPH_DIR / "lowpass_response.png")
plt.show()


# ---------- PLOT NOTCH RESPONSE ----------

plt.figure(figsize=(12, 5))

plt.plot(
    freq_notch,
    20 * np.log10(np.maximum(np.abs(response_notch), 1e-10))
)

plt.title("50 Hz Notch FIR Filter Frequency Response")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude (dB)")
plt.grid(True)

plt.savefig(GRAPH_DIR / "notch_response.png")
plt.show()


# ---------- DISPLAY FILTER INFORMATION ----------

print("\nTASK 5: FIR FILTER DESIGN")
print("-------------------------")

print("LOW-PASS FILTER")
print("Taps:", lowpass_taps)
print("Order:", lowpass_taps - 1)
print("Cutoff Frequency:", lowpass_cutoff, "Hz")

print("\nNOTCH FILTER")
print("Taps:", notch_taps)
print("Order:", notch_taps - 1)
print("Stopband: 48–52 Hz")

# =====================================
# TASK 5: IMPULSE AND PHASE RESPONSES
# =====================================

# ---------- IMPULSE RESPONSES ----------

plt.figure(figsize=(12, 5))

plt.stem(lowpass_coefficients)

plt.title("Low-Pass FIR Impulse Response")
plt.xlabel("Sample Index")
plt.ylabel("Amplitude")
plt.grid(True)

plt.savefig(GRAPH_DIR / "lowpass_impulse.png")
plt.show()


plt.figure(figsize=(12, 5))

plt.stem(notch_coefficients)

plt.title("Notch FIR Impulse Response")
plt.xlabel("Sample Index")
plt.ylabel("Amplitude")
plt.grid(True)

plt.savefig(GRAPH_DIR / "notch_impulse.png")
plt.show()


# ---------- PHASE RESPONSES ----------

plt.figure(figsize=(12, 5))

plt.plot(freq_lp, np.unwrap(np.angle(response_lp)))

plt.title("Low-Pass FIR Phase Response")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Phase (Radians)")
plt.grid(True)

plt.savefig(GRAPH_DIR / "lowpass_phase.png")
plt.show()


plt.figure(figsize=(12, 5))

plt.plot(freq_notch, np.unwrap(np.angle(response_notch)))

plt.title("Notch FIR Phase Response")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Phase (Radians)")
plt.grid(True)

plt.savefig(GRAPH_DIR / "notch_phase.png")
plt.show()

print("\nImpulse and phase response plots generated successfully.")

# =====================================
# TASK 6: APPLYING FIR FILTERS
# =====================================

from scipy.signal import fftconvolve

# Apply low-pass FIR filter using convolution
lowpass_filtered = fftconvolve(
    combined_noisy,
    lowpass_coefficients,
    mode="full"
)

# Calculate filter delay
lowpass_delay = (lowpass_taps - 1) // 2

# Remove filter delay and keep original signal length
lowpass_filtered = lowpass_filtered[
    lowpass_delay:lowpass_delay + len(audio)
]

# Save filtered audio
sf.write(
    AUDIO_DIR / "lowpass_filtered.wav",
    lowpass_filtered,
    sample_rate
)

# Plot filtered waveform
plt.figure(figsize=(12, 4))
plt.plot(time, lowpass_filtered)

plt.title("Speech After Low-Pass FIR Filtering")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid(True)

plt.savefig(GRAPH_DIR / "lowpass_filtered.png")
plt.show()

print("\nTASK 6: LOW-PASS FILTERING")
print("--------------------------")
print("Low-pass filtering completed.")
print("Filter delay:", lowpass_delay, "samples")

# Apply notch FIR filter using convolution
notch_filtered = fftconvolve(
    combined_noisy,
    notch_coefficients,
    mode="full"
)

# Calculate and remove filter delay
notch_delay = (notch_taps - 1) // 2

notch_filtered = notch_filtered[
    notch_delay:notch_delay + len(audio)
]

# Save filtered audio
sf.write(
    AUDIO_DIR / "notch_filtered.wav",
    notch_filtered,
    sample_rate,
    subtype="FLOAT"
)

# Plot filtered waveform
plt.figure(figsize=(12, 4))
plt.plot(time, notch_filtered)

plt.title("Speech After 50 Hz Notch Filtering")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid(True)

plt.savefig(GRAPH_DIR / "notch_filtered.png")
plt.show()

print("\nNOTCH FILTERING")
print("----------------")
print("Notch filtering completed.")
print("Filter delay:", notch_delay, "samples")

# =====================================
# TASK 6: PERFORMANCE EVALUATION
# =====================================

# Filter the original clean audio for fair comparison
clean_lp_full = fftconvolve(audio, lowpass_coefficients, mode="full")
clean_notch_full = fftconvolve(audio, notch_coefficients, mode="full")

# Align clean reference signals
clean_lp = clean_lp_full[
    lowpass_delay:lowpass_delay + len(audio)
]

clean_notch = clean_notch_full[
    notch_delay:notch_delay + len(audio)
]

# Calculate output SNR and MSE
def evaluate_filter(clean_reference, filtered_signal):

    residual_noise = filtered_signal - clean_reference

    output_snr = 10 * np.log10(
        np.mean(clean_reference ** 2) /
        np.mean(residual_noise ** 2)
    )

    mse = np.mean(residual_noise ** 2)

    return output_snr, mse


# Evaluate low-pass filter
lp_snr, lp_mse = evaluate_filter(clean_lp, lowpass_filtered)

# Evaluate notch filter
notch_snr, notch_mse = evaluate_filter(clean_notch, notch_filtered)

# Calculate input SNR
input_snr = calculate_snr(audio, combined_noisy)

# Calculate SNR improvement
lp_improvement = lp_snr - input_snr
notch_improvement = notch_snr - input_snr

# Display results
print("\nTASK 6: FILTER PERFORMANCE")
print("--------------------------")

print("Input SNR:", round(input_snr, 2), "dB")

print("\nLOW-PASS FILTER")
print("Output SNR:", round(lp_snr, 2), "dB")
print("SNR Improvement:", round(lp_improvement, 2), "dB")
print("MSE:", lp_mse)

print("\nNOTCH FILTER")
print("Output SNR:", round(notch_snr, 2), "dB")
print("SNR Improvement:", round(notch_improvement, 2), "dB")
print("MSE:", notch_mse)

# =====================================
# FINAL CHECK: 50 Hz NOISE REDUCTION
# =====================================

# Calculate frequency spectra
noisy_fft = np.abs(np.fft.rfft(combined_noisy))
notch_fft = np.abs(np.fft.rfft(notch_filtered))

frequencies = np.fft.rfftfreq(
    len(audio),
    d=1 / sample_rate
)

# Focus on frequencies between 0 and 150 Hz
mask = frequencies <= 150

plt.figure(figsize=(12, 5))

plt.plot(
    frequencies[mask],
    noisy_fft[mask],
    label="Before Notch Filtering"
)

plt.plot(
    frequencies[mask],
    notch_fft[mask],
    label="After Notch Filtering"
)

plt.title("50 Hz Hum Reduction")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.legend()
plt.grid(True)

plt.savefig(GRAPH_DIR / "50Hz_comparison.png")
plt.show()

print("\nFinal 50 Hz comparison graph generated.")
