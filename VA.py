
import math
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4



BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"                    # Set your local dataset directory path
DATA_DIR.mkdir(parents=True, exist_ok=True)  
WINDOW_SIZE = 4096
STEP_SIZE = 2048  # Standard segment size for vibration 
FS=200000/3


def load_run_csv_gear(file_path,window_size=WINDOW_SIZE):
    """
    Loads a PHM 2009 run CSV file and returns a NumPy array 
    containing all channels/columns.
    """
    step = window_size // 2
    hamming = np.hamming(window_size)
    coherent_gain = np.mean(hamming)

    all_results = {}
    data = pd.read_csv(file_path, header=None)

    for channel_name, column_index in (("channel_0", 0), ("channel_1", 1)):
        signal = data.iloc[:, column_index].to_numpy(dtype=float)
        channel_windows = []

        for start in range(0, len(signal) - window_size + 1, step):
            raw_window = signal[start:start + window_size]
            signal_b = raw_window * hamming / coherent_gain
            channel_windows.append(signal_b)

        all_results[channel_name] = np.asarray(channel_windows)

    return all_results


def load_run_csv_bearing(
    file_path,
    fs,
    window_size=WINDOW_SIZE,
    lowcut=3000.0,
    highcut=10000.0,
    ):
    """
    Load a run CSV and prepare envelope windows for bearing analysis.

    Returns:
        {
            "channel_0": array with shape (number_of_windows, window_size),
            "channel_1": array with shape (number_of_windows, window_size),
        }
    """
    nyquist = fs / 2.0

    if not 0 < lowcut < highcut < nyquist:
        raise ValueError(
            "Bandpass frequencies must satisfy "
            "0 < lowcut < highcut < fs / 2."
        )

    step = window_size // 2
    hamming = np.hamming(window_size)
    coherent_gain = np.mean(hamming)

    sos = butter(
        N=4,
        Wn=(lowcut, highcut),
        btype="bandpass",
        fs=fs,
        output="sos",
    )

    data = pd.read_csv(file_path, header=None)
    all_results = {}

    for channel_name, column_index in (
        ("channel_0", 0),
        ("channel_1", 1),
    ):
        raw_signal = data.iloc[:, column_index].to_numpy(dtype=float)

        if len(raw_signal) < window_size:
            raise ValueError(
                f"{channel_name} has fewer than "
                f"{window_size} samples."
            )
        

        if not np.all(np.isfinite(raw_signal)):
            raise ValueError(
                f"{channel_name} contains non-finite values."
            )

        filtered_signal = sosfiltfilt(sos, raw_signal)
        envelope = np.abs(hilbert(filtered_signal))

        
        channel_windows = []

        for start in range(
            0,
            len(envelope) - window_size + 1,
            step,
        ): # Add 1 because range() excludes the stop value, so this includes the last valid start index.

            envelope_window = envelope[start:start + window_size]
            envelope_ac = envelope_window - np.mean(envelope_window)
            prepared_window = envelope_ac * hamming / coherent_gain

            channel_windows.append(prepared_window)

        all_results[channel_name] = np.asarray(channel_windows)

    return all_results



def compute_input_shaft_frequency(csv_file_path: Path) -> float:
    """Calculate the input shaft frequency (Hz) from the tachometer signal (Column 3).

    Sampling rate is 66,666.67 Hz and tachometer has 10 pulses per revolution.
    """
    sample_rate = 200_000 / 3  # Hz
    pulses_per_revolution = 10

    # Read the CSV; the third column is the tachometer signal (index 2)
    data = pd.read_csv(csv_file_path, header=None)
    tachometer = data.iloc[:, 2].to_numpy(dtype=float)

    # Detect rising pulses using the midpoint between min and max
    threshold = (tachometer.min() + tachometer.max()) / 2
    tachometer_binary = tachometer > threshold

    # Find sample indices where the signal changes from low to high
    rising_edges = np.flatnonzero(np.diff(tachometer_binary.astype(np.int8)) == 1)

    if len(rising_edges) < 2:
        raise ValueError(
            f"Not enough tachometer pulses were detected in {csv_file_path.name}."
        )

    # Calculate the time between consecutive pulses
    pulse_intervals = np.diff(rising_edges) / sample_rate

    # Convert pulse intervals to shaft frequency in Hz
    hz_per_interval = 1 / (pulse_intervals * pulses_per_revolution)

    # Return the median frequency to reject outliers
    return float(np.median(hz_per_interval))



def calculate_bearing_frequencies(shaft_frequency):
    """
    Calculate BPFO and BPFI for an ER-10K bearing.

    Args:
        shaft_frequency (float): Bearing shaft rotation frequency in Hz.

    Returns:
        tuple[float, float]: BPFO and BPFI in Hz, respectively.
    """
    number_of_balls = 8
    ball_diameter = 0.3125   # inches
    pitch_diameter = 1.319   # inches
    contact_angle_deg = 0.0

    geometry_ratio = (
        ball_diameter / pitch_diameter
     * math.cos(math.radians(contact_angle_deg)))

    bpfo = (
        number_of_balls / 2
        * shaft_frequency
        * (1 - geometry_ratio)
    )

    bpfi = (
        number_of_balls / 2
        * shaft_frequency
        * (1 + geometry_ratio)
    )

    return bpfo, bpfi



def detect_bearing_fault(
    prepared_window,
    fs,
    bpfo_freq,
    bpfi_freq,
    tolerance=17.0,
):
    """
    Detect bearing fault-related peaks from a prepared envelope window.

    The input window is assumed to have already been:
    band-pass filtered, converted to an envelope, mean-centered,
    and Hamming-windowed by load_run_csv_bearing.
    """
    prepared_window = np.asarray(prepared_window, dtype=np.float32)

    if prepared_window.ndim != 1:
        raise ValueError("prepared_window must be a one-dimensional array.")

    if len(prepared_window) == 0:
        raise ValueError("prepared_window must not be empty.")

    if not np.all(np.isfinite(prepared_window)):
        raise ValueError("prepared_window contains non-finite values.")

    env_fft = np.abs(np.fft.rfft(prepared_window))
    env_freqs = np.fft.rfftfreq(len(prepared_window), d=1.0 / fs)

    def get_peak(freq_target):
        mask = (
            (env_freqs >= freq_target - tolerance)
            & (env_freqs <= freq_target + tolerance)
        )

        if not np.any(mask):
            return 0.0

        return float(np.max(env_fft[mask]))

    energy_bpfo = get_peak(bpfo_freq)
    energy_bpfi = get_peak(bpfi_freq)

    return energy_bpfo, energy_bpfi




def detect_gear_fault(signal, fs, f_shaft, teeth_count, tolerance=17.0):
    """
    Computes the gear mesh frequency (GMF) and the average sideband-to-GMF energy ratio.

    This ratio is later compared against the healthy baseline (e.g. > 4x baseline)
    to identify gear tooth damage.

    Args:
        signal (np.ndarray): 1D vibration signal array for a single window.
        fs (float): Sampling rate in Hz.
        f_shaft (float): Shaft rotational frequency in Hz.
        teeth_count (int): Number of gear teeth on the monitored gear.
        tolerance (float, optional): Frequency search band (+/- Hz) around each peak. Defaults to 2.0.

    Returns:
        gmf (float): Calculated Gear Mesh Frequency (f_shaft * teeth_count).
        sideband_ratio (float): Ratio of mean sideband amplitude to GMF peak amplitude.
    """
    gmf = f_shaft * teeth_count
    n = len(signal)
    
    # Compute FFT
    fft_vals = np.abs(np.fft.rfft(signal - np.mean(signal)))
    freqs = np.fft.rfftfreq(n, 1/fs)

    # Extract energy at GMF
    idx_gmf = np.where((freqs >= gmf - tolerance) & (freqs <= gmf + tolerance))[0]
    gmf_energy = np.max(fft_vals[idx_gmf]) if len(idx_gmf) > 0 else 0
    
    # Extract energy at sidebands (GMF +/- f_shaft)
    max_order = 3
    sideband_results = []
    sideband_energies = []


    for order in range(1, max_order + 1):
        expected_sidebands = [
        gmf - order * f_shaft,
        gmf + order * f_shaft
    ]

        for sideband_frequency in expected_sidebands:
            idx_sideband = np.where(
                (freqs >= sideband_frequency - tolerance) &
                (freqs <= sideband_frequency + tolerance)
            )[0]

            sideband_amplitude = (
                np.max(fft_vals[idx_sideband])
                if len(idx_sideband) > 0
                else 0.0
            )

            sideband_results.append({
                "order": order,
                "expected_frequency": sideband_frequency,
                "amplitude": sideband_amplitude,
                "indices": idx_sideband
            })
            sideband_energies.append(sideband_amplitude)

    
    # Determine fault status
    sideband_ratio = np.mean(sideband_energies) / (gmf_energy + 1e-6)
    #is_faulty = sideband_ratio > 0.15
    
    return gmf, sideband_ratio




def detect_window_faults(
    current_gear_windows,
    baseline_gear_windows,
    current_bearing_windows,
    baseline_bearing_windows,
    fs,
    input_shaft_frequency,
    window_number,
    
):
    """Analyze one window from both channels against matching baseline windows."""

    fault_threshold = 4.0
    epsilon = 1e-12

    bpfo_freq, bpfi_freq = calculate_bearing_frequencies(
        shaft_frequency=input_shaft_frequency)

    components = [
        {
            "name": "Gear 1",
            "type": "gear",
            "shaft_frequency": input_shaft_frequency,
            "teeth_count": 32,
        },
        {
            "name": "Gear 2",
            "type": "gear",
            "shaft_frequency": input_shaft_frequency / 3,
            "teeth_count": 96,
        },
        {
            "name": "Gear 3",
            "type": "gear",
            "shaft_frequency": input_shaft_frequency / 3,
            "teeth_count": 48,
        },
        {
            "name": "Gear 4",
            "type": "gear",
            "shaft_frequency": input_shaft_frequency * 48 / (3 * 80),
            "teeth_count": 80,
        },
    ]

    for bearing_number in range(1, 7):
        components.append(
            {
                "name": f"Bearing {bearing_number}",
                "type": "bearing",
                "bpfo": bpfo_freq,
                "bpfi": bpfi_freq,
            }
        )

    all_results = {}

    for channel_name in ("channel_0", "channel_1"):
    # پنجره‌های مخصوص چرخ‌دنده
        current_gear_window = np.asarray(current_gear_windows[channel_name], dtype=float)
        baseline_gear_window = np.asarray(baseline_gear_windows[channel_name][window_number], dtype=float)

    # پنجره‌های مخصوص بلبرینگ
        current_bearing_window = np.asarray(current_bearing_windows[channel_name], dtype=float)
        baseline_bearing_window = np.asarray(baseline_bearing_windows[channel_name][window_number], dtype=float)
        

        detected_faults = {}

        for component in components:
            component_name = component["name"]

            if component["type"] == "gear":
                _, baseline_value = detect_gear_fault(
                    signal=baseline_gear_window,
                    fs=fs,
                    f_shaft=component["shaft_frequency"],
                    teeth_count=component["teeth_count"],
                )

                _, current_value = detect_gear_fault(
                    signal=current_gear_window,
                    fs=fs,
                    f_shaft=component["shaft_frequency"],
                    teeth_count=component["teeth_count"],
                )

                if (
                    not np.isfinite(baseline_value)
                    or baseline_value <= 0
                    or not np.isfinite(current_value)
                    or current_value < 0
                ):
                    continue

                ratio = current_value / baseline_value

                if np.isfinite(ratio) and ratio >= fault_threshold:
                    detected_faults.setdefault(
                        component_name, []
                    ).append(window_number)

            elif component["type"] == "bearing":
                baseline_bpfo, baseline_bpfi = detect_bearing_fault(
                    prepared_window=baseline_bearing_window,
                    fs=fs,
                    bpfo_freq=component["bpfo"],
                    bpfi_freq=component["bpfi"],
                )

                current_bpfo, current_bpfi = detect_bearing_fault(
                    prepared_window=current_bearing_window,
                    fs=fs,
                    bpfo_freq=component["bpfo"],
                    bpfi_freq=component["bpfi"],
                )

                is_faulty = False

                for current_value, baseline_value in (
                    (current_bpfo, baseline_bpfo),
                    (current_bpfi, baseline_bpfi),
                ):
                    if (
                        not np.isfinite(baseline_value)
                        or baseline_value <= epsilon
                        or not np.isfinite(current_value)
                        or current_value < 0
                    ):
                        continue

                    ratio = current_value / baseline_value

                    if np.isfinite(ratio) and ratio >= fault_threshold:
                        is_faulty = True

                if is_faulty:
                    detected_faults.setdefault(
                        component_name, []
                    ).append(window_number)

        all_results[channel_name] = detected_faults

    return all_results


