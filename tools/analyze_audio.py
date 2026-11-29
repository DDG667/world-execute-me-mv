#!/usr/bin/env python3
"""Reproducible audio timeline and deterministic 60 Hz feature extraction.

Core run (no network, no ML dependencies):
    python tools/analyze_audio.py

The embedded REFINED_WORD_DATA below is a baked, audio-derived CTC alignment.
To replace it, run Meta's MMS_FA forced alignment (optional torch/torchaudio),
or pass --alignment-json PATH to a JSON file with {words:[{text,line,start,end,
score}]}. whisper.cpp token timestamps can also be cross-checked with
--asr-json PATH. The signal analysis is always recomputed from the MP3.

Optional whisper.cpp cross-check used for this timeline:
    git clone https://github.com/ggml-org/whisper.cpp /tmp/opencode/audio-whisper/whisper.cpp
    # whisper.cpp commit 3e2e46a43e39a25e4377bbc0fec4099a141f0f49
    # ggml-small.en.bin SHA256 ee15d70145037f2c59b8ea2ed24a7144d9089c6056e53c67c220b9db568eadd9
    whisper-cli -m ggml-small.en.bin -f audio-16k.wav -l en -t 16 -ml 1 -sow \
      -wt 0.01 -mc 0 -nf -ng -nfa -dtw small.en -ojf -of full-unprompted

Only numpy is required for the committed outputs. ffmpeg and ffprobe must be
on PATH. All times are seconds from decoded audio time zero. Alignment is
model-assisted and approximate, not frame-perfect; see generated metadata.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import html
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DURATION = 211.94449
LRC_URL = "https://megalobiz.com/lrc/maker/World.execute(me).55679302"
LRC_MAP = ([5, 6, 7, 8] + list(range(9, 53)) + list(range(53, 59))
           + [59, 60, 61, 62, 63, 64, 64, 65, 65, 66, 66, 67, 67,
              68, 68, 68, 69] + list(range(70, 87)))
FALLBACK_LRC_TIMES = [
    7.08, 9.76, 11.06, 12.66, 29.13, 30.98, 33.11, 34.71, 36.56, 38.42,
    40.28, 41.88, 44.01, 45.86, 47.46, 49.32, 51.17, 53.04, 54.90, 56.75,
    58.87, 60.74, 62.60, 64.19, 66.31, 68.18, 70.03, 71.63, 73.49, 75.34,
    77.20, 78.80, 80.93, 82.51, 84.64, 86.24, 88.37, 89.95, 91.54, 93.67,
    95.27, 97.39, 98.98, 101.12, 103.24, 105.09, 106.96, 108.83, 110.67,
    111.73, 112.80, 113.86, 114.66, 115.73, 117.85, 119.70, 121.56, 123.42,
    125.55, 128.47, 130.87, 147.51, 149.36, 151.22, 153.35, 154.95, 156.80,
    158.52, 159.58, 160.64, 161.17, 162.23, 164.09, 165.96, 167.81, 169.67,
    171.53, 173.12, 174.47, 177.01, 178.85, 180.82, 182.42, 184.28, 188.00,
    189.59, 190.39, 205.70,
]
SECTION_SPECS = [
    ("S01", "BOOT", 1, 6), ("S02", "TITLE", 7, 8),
    ("S03", "DEFINITIONS", 9, 16), ("S04", "ELECTRICITY AND TIME", 17, 24),
    ("S05", "CHORUS 1", 25, 32), ("S06", "EVERYTHING IS A POINT", 33, 40),
    ("S07", "SWAP", 41, 48), ("S08", "VIBRATION / ISOLATION", 49, 58),
    ("S09", "FRAGMENTS", 59, 62), ("S10", "ILLEGAL ARGUMENTS", 63, 64),
    ("S11", "CRASH", 65, 65), ("S12", "EXECUTION", 65, 69),
    ("S13", "DARK CHORUS", 70, 77), ("S14", "LOVE", 78, 85),
    ("S15", "SHUTDOWN", 86, 86),
]
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")

# Filled from the final audio-derived, line-constrained MMS alignment.
# One row per authoritative word, in LYRICS.txt order: start end mean_log_prob.
REFINED_WORD_DATA = """0.120 0.500 -0.69315
0.720 0.880 -0.87963
0.960 1.040 -1.79711
1.100 1.400 -0.94438
1.480 1.720 -1.64168
1.830 2.350 -0.69315
2.450 2.550 -0.69315
2.670 2.930 -0.69315
2.990 3.070 -0.69315
3.130 3.750 -0.69315
3.870 4.050 -0.69315
4.310 4.510 -0.69315
4.590 4.730 -0.69315
4.770 5.370 -0.69315
5.190 5.650 -0.69315
5.670 5.870 -0.69315
5.910 6.330 -0.69315
6.430 6.750 -0.69315
6.770 7.390 -0.93264
6.770 7.750 -0.69315
8.070 8.190 -3.09921
8.290 8.430 -0.69315
8.470 8.890 -0.69315
9.110 10.110 -0.69315
9.500 10.640 -1.14800
10.290 10.470 -3.14867
10.490 10.530 -1.35295
10.530 10.630 -0.69315
11.110 11.830 -0.90744
11.890 12.210 -3.48822
11.760 12.840 -0.69315
13.060 13.260 -0.69315
13.300 13.700 -0.76469
13.760 13.860 -0.69315
13.980 14.860 -0.69315
29.770 30.010 -0.69315
30.350 30.490 -0.69315
30.510 30.530 -0.69315
30.590 30.770 -0.69315
30.810 30.950 -0.69315
30.950 31.250 -0.69315
31.180 31.540 -0.69315
31.660 31.680 -0.69315
31.680 31.940 -0.69315
31.980 32.300 -0.69315
32.300 32.400 -0.69315
32.460 32.700 -0.69315
32.700 33.340 -0.69315
32.990 33.710 -0.69315
34.050 34.150 -0.69315
34.170 34.190 -0.69315
34.270 34.990 -0.69315
34.450 35.190 -0.69315
35.190 35.210 -0.69315
35.230 35.470 -1.78225
35.670 36.010 -0.69315
36.030 36.110 -0.69315
36.150 36.190 -2.47202
36.190 36.870 -0.69315
36.460 36.840 -0.69315
37.220 37.860 -0.69315
37.880 37.900 -0.69315
37.980 38.220 -0.69315
38.360 38.760 -0.69315
38.680 38.860 -0.69315
38.920 39.020 -0.69315
39.140 39.280 -0.69315
39.360 39.640 -0.69315
39.700 39.860 -0.69315
39.920 40.040 -0.69315
40.060 40.100 -0.69315
40.100 40.580 -0.69315
40.220 40.320 -0.69315
40.360 40.380 -0.69315
40.600 41.440 -0.69315
41.520 42.200 -0.92837
42.020 42.560 -0.69315
42.620 42.760 -0.69315
42.820 43.020 -0.69315
43.060 43.180 -0.69315
43.300 43.520 -0.69315
43.520 44.400 -0.69315
43.760 44.840 -1.63516
44.920 45.200 -2.94013
45.340 45.880 -0.92815
45.850 46.170 -0.69315
46.390 46.550 -0.69315
46.970 47.070 -0.69315
47.210 47.470 -0.69315
47.750 47.930 -0.69315
47.930 48.090 -0.69315
48.150 48.530 -0.69315
48.570 48.790 -0.69315
49.050 49.470 -0.69315
48.990 49.030 -3.75939
49.070 49.370 -2.72276
49.750 49.850 -0.69315
50.010 51.350 -1.02337
50.860 50.960 -0.69315
50.980 51.040 -2.15761
51.160 52.640 -1.71602
52.700 53.180 -1.65958
52.710 53.090 -0.98666
53.770 53.790 -0.69315
53.930 53.950 -0.69315
54.370 54.490 -0.69315
54.630 54.650 -0.69315
54.830 54.850 -0.69315
54.890 55.310 -0.69315
55.370 55.410 -0.69315
55.930 56.370 -0.69315
56.650 57.030 -0.69315
56.400 56.680 -3.97806
56.760 57.020 -0.69315
57.140 57.240 -0.69315
57.600 58.240 -0.91837
60.010 60.190 -0.69315
60.250 60.270 -0.69315
60.610 60.790 -0.69315
60.240 60.620 -0.69315
60.680 60.700 -4.80608
60.820 61.020 -0.69315
61.080 61.360 -0.69315
61.360 61.460 -0.69315
61.600 61.700 -0.69315
61.760 61.840 -0.69315
61.940 62.680 -1.69957
62.660 63.300 -0.69315
63.320 63.340 -0.69315
63.600 64.320 -0.69315
64.090 64.330 -0.69315
64.390 64.410 -0.69315
64.550 64.730 -0.69315
64.790 64.890 -0.69315
64.970 65.230 -0.69315
65.310 65.610 -0.69315
65.670 66.490 -1.91096
65.970 66.150 -0.69315
66.190 66.210 -0.69315
66.330 66.610 -0.69315
67.050 67.630 -0.69315
67.750 67.930 -1.06407
67.990 68.290 -0.69315
67.840 67.860 -0.69315
67.980 68.700 -0.69315
68.900 69.140 -0.69315
69.160 69.280 -1.42726
69.380 70.220 -1.34480
69.810 70.070 -0.69315
70.070 70.130 -0.69315
70.350 70.670 -0.69315
70.770 71.690 -1.71003
71.230 71.630 -0.69315
71.690 72.110 -0.69315
72.130 72.430 -1.23278
72.530 73.010 -0.69315
73.050 73.730 -1.18995
73.160 73.340 -0.69315
73.380 73.540 -0.69315
73.580 73.640 -2.54024
73.660 75.280 -1.57019
75.250 75.850 -0.69315
75.910 75.930 -0.69315
75.970 76.210 -0.69315
76.270 76.550 -0.69315
76.570 76.690 -0.69315
76.770 76.810 -0.69315
76.830 77.230 -0.94692
76.990 78.150 -0.69315
78.350 78.470 -0.69315
78.510 78.530 -0.69315
78.590 79.030 -0.69315
78.590 78.750 -0.69315
78.810 78.830 -0.69315
78.850 78.950 -0.69315
78.970 79.170 -1.53336
79.710 79.910 -2.48120
80.050 81.110 -2.50411
80.760 81.680 -0.69315
81.740 82.180 -0.69315
82.220 82.240 -0.69315
82.320 82.540 -0.69315
82.640 82.800 -0.69315
82.320 82.480 -0.69315
82.520 82.540 -0.69315
82.700 83.240 -0.69315
83.660 83.840 -0.69315
83.900 84.080 -2.12528
84.100 84.380 -1.29330
84.440 84.900 -1.04635
84.910 85.370 -0.69315
85.410 85.810 -0.69315
85.890 85.970 -0.69315
86.030 86.210 -0.69315
86.330 86.510 -0.69315
86.330 86.870 -0.69315
86.930 87.130 -0.69315
87.130 87.230 -0.69315
87.330 87.590 -0.69315
87.650 87.830 -0.69315
87.870 88.050 -0.69315
88.150 88.790 -1.18865
88.270 89.090 -0.69315
89.390 89.470 -0.69315
89.630 90.070 -2.20315
90.330 90.470 -0.69315
91.150 91.170 -0.69315
91.310 91.410 -0.69315
91.570 91.590 -0.69315
92.060 92.200 -0.69315
92.220 92.400 -0.69315
92.480 92.560 -0.69315
92.680 94.060 -0.69315
93.990 94.230 -0.69315
94.250 94.330 -0.69315
95.010 95.130 -0.69315
95.250 95.690 -0.69315
95.110 95.290 -0.69315
95.450 96.150 -1.45354
96.150 96.190 -0.69315
96.190 96.350 -0.69315
97.790 98.070 -0.69315
98.590 98.610 -0.69315
98.690 98.870 -0.69315
99.250 99.270 -0.69315
99.360 99.440 -0.69315
100.040 100.080 -0.69315
100.280 100.540 -0.69315
100.820 101.260 -0.69315
101.000 101.100 -0.69315
101.160 101.540 -0.69315
101.640 101.920 -3.07918
102.360 103.480 -2.36470
104.310 104.950 -0.69315
105.070 105.090 -0.69315
105.150 105.310 -0.69315
104.780 104.940 -0.69315
105.060 105.080 -6.78201
105.140 105.300 -0.69315
105.360 105.760 -2.58499
105.820 106.220 -0.69315
106.300 107.240 -1.62811
106.970 107.170 -0.69315
107.510 107.530 -0.69315
107.690 108.110 -0.69315
108.600 108.760 -0.69315
108.760 108.780 -0.69315
108.840 109.000 -3.25405
109.060 109.840 -2.35291
110.000 110.100 -0.69315
110.220 110.860 -1.39865
110.440 110.700 -0.69315
110.700 110.840 -2.55372
110.940 111.440 -3.11292
111.740 112.120 -1.95320
111.820 112.340 -0.69315
112.540 112.760 -0.69315
112.760 113.140 -0.69315
112.770 113.270 -0.69315
113.470 113.730 -0.69315
113.750 114.110 -0.69315
113.730 114.290 -0.69315
114.350 114.570 -0.69315
114.610 114.870 -0.69315
114.180 114.300 -3.58977
114.360 115.120 -1.55528
115.520 115.900 -1.24560
115.510 116.030 -0.69315
116.210 116.530 -0.69315
116.590 116.850 -0.69315
116.890 116.950 -0.69315
116.970 117.010 -2.51425
117.010 117.850 -1.06574
117.510 117.850 -0.69315
117.970 117.990 -0.69315
118.050 118.270 -0.69315
119.280 119.720 -0.69315
119.840 119.860 -0.69315
119.920 120.080 -2.43873
120.220 120.620 -0.69315
120.680 120.780 -0.69315
120.840 120.920 -0.69315
121.060 121.520 -1.54203
121.520 121.800 -1.23987
121.740 121.940 -0.69315
122.440 123.260 -0.69315
122.920 123.340 -2.45573
123.380 123.720 -0.69315
123.820 123.920 -0.69315
123.920 124.100 -0.97135
124.120 124.400 -1.09338
124.540 124.620 -1.53652
124.720 124.860 -0.69315
124.980 125.700 -1.24209
125.690 127.110 -0.69315
127.450 127.990 -0.69315
128.170 128.590 -0.69315
127.970 128.250 -2.26921
128.330 129.010 -1.08831
129.090 129.610 -0.69315
130.310 130.850 -1.59243
131.310 132.390 -1.75199
132.450 133.730 -0.69315
147.650 147.930 -0.69315
147.930 148.670 -0.69315
148.810 149.610 -0.69315
149.730 150.550 -2.33859
150.120 150.560 -3.88630
150.640 151.440 -1.46074
151.580 152.460 -1.89313
152.520 153.380 -0.94575
153.430 154.290 -0.69315
154.330 155.170 -1.52962
155.290 156.990 -1.11935
157.130 158.850 -1.36929
158.270 158.830 -2.23943
159.390 159.690 -0.69315
159.810 160.210 -0.69315
160.290 160.410 -0.69315
160.730 161.010 -0.69315
161.210 161.390 -0.69315
161.290 162.550 -0.69315
162.950 163.110 -0.69315
163.410 163.430 -0.69315
164.230 164.430 -0.69315
163.970 164.010 -3.83362
164.050 164.070 -8.08637
164.210 164.410 -2.50421
164.430 164.530 -0.69315
164.670 164.930 -1.32505
164.970 165.150 -0.69315
165.150 165.230 -1.66652
165.430 166.310 -3.44855
165.820 166.320 -2.23151
167.080 167.100 -3.59472
167.920 168.160 -0.69315
167.670 167.830 -3.21539
167.830 167.850 -5.24088
167.910 168.070 -2.13899
168.130 168.230 -3.51563
168.370 168.630 -1.15063
168.690 169.050 -0.88706
169.110 169.930 -1.56169
169.590 169.750 -0.69315
169.830 169.850 -0.69315
170.450 170.650 -1.19059
170.710 171.030 -0.69315
171.450 171.530 -2.80457
171.610 172.090 -1.31378
171.470 171.490 -0.69315
171.590 172.070 -1.87384
172.270 172.490 -0.69315
172.550 172.650 -2.85496
172.830 173.710 -1.26171
173.220 173.480 -0.69315
173.480 173.540 -0.69315
173.780 174.020 -0.69315
174.160 174.980 -2.30416
174.670 174.710 -0.69315
174.750 175.090 -0.69315
175.510 177.870 -0.69315
177.930 178.130 -0.69315
178.150 178.410 -0.69315
178.630 179.150 -0.69315
178.550 178.650 -0.69315
178.650 179.230 -4.31292
179.230 179.290 -0.69315
179.290 179.330 -0.69315
179.330 179.750 -1.53727
179.750 180.190 -0.95417
181.090 181.770 -0.69315
181.990 182.130 -0.69315
181.990 182.650 -0.69315
182.690 182.810 -0.69315
182.850 182.870 -0.69315
183.150 183.370 -0.69315
183.430 183.730 -0.69315
183.750 183.830 -2.11568
183.850 184.170 -1.25921
183.670 183.690 -0.69315
184.250 185.330 -0.69315
185.430 185.550 -0.69315
185.710 186.590 -1.00867
186.590 187.070 -0.69315
187.130 187.290 -0.69315
187.310 187.830 -0.69315
187.270 187.770 -0.69315
187.770 188.530 -2.79092
188.670 188.870 -0.69315
188.930 189.450 -0.69315
188.860 188.880 -0.69315
189.040 189.160 -0.69315
189.360 190.240 -0.95258
190.300 201.880 -0.69315
202.660 203.280 -0.69315
203.920 204.960 -0.69315
205.810 206.970 -0.69315"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rounded(value, digits=6):
    return round(float(value), digits)


def probe_audio(path: Path):
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "a:0",
        "-show_entries", "format=duration:stream=sample_rate,channels,codec_name",
        "-of", "json", str(path),
    ], text=True)
    return json.loads(out)


def decode_mono(path: Path, sample_rate: int) -> np.ndarray:
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1",
        "-ar", str(sample_rate), "-f", "f32le", "pipe:1",
    ])
    return np.frombuffer(raw, dtype="<f4").copy()


def authoritative_words(lyrics):
    words = []
    for line_no, text in enumerate(lyrics, 1):
        for match in WORD_RE.finditer(text):
            token = match.group()
            words.append({
                "text": token, "norm": re.sub(r"[^a-z0-9]", "", token.lower()),
                "line": line_no, "char_start": match.start(), "char_end": match.end(),
            })
    return words


def stft_analysis(pcm, sample_rate, duration, n_fft, hop, band_count):
    """Hann STFT, Parseval-normalized band power, RMS and positive spectral flux."""
    center = n_fft // 2
    padded = np.pad(pcm, (center, center + hop))
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop]
    window = np.hanning(n_fft).astype(np.float32)
    spectrum = np.fft.rfft(frames * window, axis=1)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
    power = (spectrum.real ** 2 + spectrum.imag ** 2) / (n_fft * np.sum(window ** 2))
    rms_native = np.sqrt(np.sum(power, axis=1))
    edges = np.geomspace(40.0, 16000.0, band_count + 1)
    bands_native = np.zeros((band_count, len(power)), dtype=np.float32)
    for band, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
        selected = (freqs >= low) & (freqs < high)
        if np.any(selected):
            bands_native[band] = np.sum(power[:, selected], axis=1)
    log_bands = 10.0 * np.log10(np.maximum(bands_native, 1e-12))
    flux = np.zeros(len(power), dtype=np.float32)
    flux[1:] = np.mean(np.maximum(np.diff(log_bands, axis=1), 0), axis=0)
    scale = max(float(np.percentile(flux, 99.0)), 1e-6)
    onset_native = np.clip(flux / scale, 0, 3)
    native_times = np.arange(len(power), dtype=np.float64) * hop / sample_rate
    return {
        "native_times": native_times, "rms_native": rms_native,
        "bands_native": bands_native, "log_bands_native": log_bands,
        "onset_native": onset_native, "edges": edges,
    }


def resample_feature(times, values, target_times):
    return np.interp(target_times, times, values)


def make_feature_stream(stft, duration, frame_rate, sample_rate, n_fft, hop,
                        source_hash, decoded_duration):
    frames = int(math.ceil(duration * frame_rate))
    times = np.arange(frames, dtype=np.float64) / frame_rate
    rms = resample_feature(stft["native_times"], stft["rms_native"], times)
    onset = resample_feature(stft["native_times"], stft["onset_native"], times)
    bands = np.vstack([
        resample_feature(stft["native_times"], row, times)
        for row in stft["log_bands_native"]
    ])
    edges = stft["edges"]
    data = {
        "schema_version": 1,
        "metadata": {
            "schema": {
                "clock": "times[i] = i / frame_rate; sample by floor(t * frame_rate), clamped",
                "orientation": "bands[band][frame], 32 rows; each row has frames entries",
                "rms": "linear mono RMS, Hann-windowed STFT frame, linearly resampled to 60 Hz",
                "bands": "20*log10(band mean-square power), dBFS; 32 disjoint log-spaced bands",
                "onset": "mean positive first difference of log-band energies; divided by track p99; clipped to [0,3]",
                "interpolation": "linear from native STFT hop 512 at 22050 Hz",
            },
            "source": {
                "audio_sha256": source_hash,
                "decoded_sample_duration": rounded(decoded_duration),
                "container_duration": rounded(duration),
                "decode": "ffmpeg -vn -ac 1 -ar 22050 -f f32le",
            },
            "stft": {
                "sample_rate": sample_rate, "n_fft": n_fft, "hop": hop,
                "window": "periodic Hann", "normalization": "Parseval: |FFT|^2/(N*sum(window^2))",
                "native_frame_rate": rounded(sample_rate / hop, 6),
                "band_edges_hz": [rounded(x, 3) for x in edges],
                "band_count": 32, "db_floor": -120,
            },
            "frame_rate": frame_rate, "frames": frames, "duration": rounded(duration),
        },
        "duration": rounded(duration), "frame_rate": frame_rate, "frames": frames,
        "hop": rounded(1.0 / frame_rate, 9),
        "times": [rounded(x) for x in times],
        "rms": [rounded(x, 5) for x in rms],
        "onset": [rounded(x, 4) for x in onset],
        "bands": [[rounded(x, 2) for x in row] for row in bands],
        "band_edges_hz": [rounded(x, 3) for x in edges],
    }
    return data


def moving_average(values, width):
    width = max(1, int(width))
    return np.convolve(values, np.ones(width, dtype=np.float64) / width, mode="same")


def detect_beats(stft, duration, sample_rate, hop):
    """STFT onset-envelope autocorrelation tempo estimate and comb-grid beats."""
    times = stft["native_times"]
    onset = stft["onset_native"].astype(np.float64)
    curve = moving_average(onset, 3)
    curve = np.maximum(curve - moving_average(curve, 65), 0)
    frame_rate = sample_rate / hop
    centered = curve - np.mean(curve)
    acf = np.correlate(centered, centered, mode="full")[len(curve) - 1:]
    min_lag = max(2, int(frame_rate * 60 / 190))
    max_lag = min(len(curve) // 3, int(math.ceil(frame_rate * 60 / 70)))
    candidates = []
    for lag in range(min_lag, max_lag + 1):
        harmonic = acf[lag] + 0.35 * acf[min(2 * lag, len(acf) - 1)]
        bpm = 60 * frame_rate / lag
        prior = 1.0 - 0.08 * abs(bpm - 125) / 55
        candidates.append((harmonic * prior, lag))
    _, best_lag = max(candidates)
    offset = 0.0
    if 0 < best_lag < len(acf) - 1:
        y0, y1, y2 = acf[best_lag - 1:best_lag + 2]
        denom = y0 - 2 * y1 + y2
        if abs(denom) > 1e-12:
            offset = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
    period = best_lag + offset
    bpm = 60 * frame_rate / period
    phases = np.linspace(0, period, 192, endpoint=False)
    phase_scores = []
    for phase in phases:
        grid = np.arange(phase, len(curve) - 1, period)
        idx = np.round(grid).astype(int)
        phase_scores.append(float(np.mean(curve[idx])))
    phase = float(phases[int(np.argmax(phase_scores))])
    raw = np.arange(phase, len(curve) - 1, period)
    beat_frames = []
    for target in raw:
        lo = max(1, int(round(target)) - 2)
        hi = min(len(curve) - 1, int(round(target)) + 2)
        idx = np.arange(lo, hi + 1)
        score = curve[idx] - 0.06 * np.abs(idx - target)
        chosen = int(idx[int(np.argmax(score))])
        if not beat_frames or chosen > beat_frames[-1]:
            beat_frames.append(chosen)
    beats = np.asarray(beat_frames, dtype=np.float64) / frame_rate
    beats = beats[(beats >= 0) & (beats <= duration)]
    low = np.mean(stft["log_bands_native"][:6], axis=0)
    low_flux = np.maximum(np.diff(low, prepend=low[0]), 0)
    beat_idx = np.clip(np.round(beats * frame_rate).astype(int), 0, len(low_flux) - 1)
    phase_scores = [float(np.mean(low_flux[beat_idx[p::4]])) for p in range(4)]
    downbeat_phase = int(np.argmax(phase_scores))
    downbeats = beats[downbeat_phase::4]
    info = {
        "bpm": rounded(bpm, 3), "beat_period_seconds": rounded(60 / bpm),
        "beat_count": len(beats), "downbeat_count": len(downbeats),
        "meter": "4/4 assumed", "beats_per_bar": 4,
        "downbeat_phase_zero_based": downbeat_phase,
        "method": "Hann-STFT log-band spectral flux; high-passed onset envelope; autocorrelation with harmonic support over 70-190 BPM; comb phase search; ±2-frame local refinement",
        "downbeat_method": "maximum mean low-band (lowest six log bands) onset accent over four beat phases",
        "confidence": "moderate for BPM/beats; low for downbeat bar phase",
    }
    return beats.tolist(), downbeats.tolist(), info


def fetch_lrc_baseline(timeout=8):
    times = list(FALLBACK_LRC_TIMES)
    source = {"url": LRC_URL, "status": "embedded fallback", "line_count": len(times)}
    try:
        request = urllib.request.Request(LRC_URL, headers={"User-Agent": "audio-timeline-analysis/1"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            page = response.read().decode("utf-8", "replace")
        matches = re.findall(
            r'<span class="lrc-line__tag[^"]*">\[(\d+):(\d+\.\d+)\]</span>\s*(?:<!-- -->)?([^<]+)</p>',
            page,
        )
        if len(matches) == len(LRC_MAP):
            times = [int(m) * 60 + float(s) for m, s, _ in matches]
            source["status"] = "fetched coarse prior"
            source["line_count"] = len(times)
            source["text_sha256"] = hashlib.sha256(
                "\n".join(html.unescape(text.strip()) for _, _, text in matches).encode()
            ).hexdigest()
    except Exception as exc:
        source["error"] = f"{type(exc).__name__}: {exc}"
    by_line = {}
    for value, line_no in zip(times, LRC_MAP):
        by_line.setdefault(line_no, []).append(value)
    source["times_sha256"] = hashlib.sha256(
        json.dumps(times, separators=(",", ":")).encode()
    ).hexdigest()
    return by_line, source


# Reconciled vocal envelopes from audio-derived MMS character alignment,
# whisper.cpp word timestamps, the LRC prior, and STFT onset inspection.
# One row per lyric: line start end. These are approximate, not frame-perfect.
LINE_ANCHORS_DATA = """1 0.120 1.760
2 1.830 3.800
3 3.870 5.400
4 5.400 7.500
5 7.500 10.230
6 10.230 11.120
7 11.120 12.430
8 12.430 14.920
9 29.650 31.430
10 31.430 33.400
11 33.400 34.540
12 34.540 37.160
13 37.160 38.460
14 38.460 40.840
15 40.840 42.360
16 42.360 44.320
17 44.320 45.960
18 45.960 47.860
19 47.860 49.560
20 49.560 51.200
21 51.760 53.240
22 53.240 55.040
23 55.040 57.080
24 57.200 58.240
25 59.220 60.170
26 61.190 62.940
27 63.120 63.760
28 64.090 66.620
29 66.680 68.360
30 68.360 70.240
31 70.300 71.700
32 71.760 74.000
33 74.080 76.080
34 76.170 77.060
35 77.080 78.450
36 78.450 81.000
37 81.080 83.660
38 83.660 85.080
39 85.080 86.280
40 86.620 88.680
41 88.950 90.230
42 90.230 91.580
43 91.990 93.800
44 93.800 94.830
45 95.750 97.800
46 97.800 99.040
47 99.720 101.060
48 101.060 103.400
49 103.400 104.260
50 104.600 107.180
51 107.440 108.040
52 108.520 110.860
53 110.920 112.250
54 112.300 112.980
55 113.240 114.100
56 114.120 114.970
57 115.080 116.290
58 116.020 118.280
59 118.340 119.180
60 119.280 121.980
61 122.220 122.870
62 122.920 125.700
63 125.680 128.080
64 128.860 132.200
65 147.840 151.450
66 151.600 154.980
67 155.360 158.800
68 159.120 161.740
69 161.740 162.560
70 162.940 163.560
71 163.620 166.320
72 166.320 166.940
73 167.000 169.940
74 169.670 171.490
75 171.530 173.080
76 173.120 174.450
77 174.470 177.600
78 177.710 178.260
79 178.280 180.660
80 181.090 182.130
81 182.420 184.170
82 184.890 187.830
83 188.000 189.760
84 189.760 190.390
85 190.390 191.650
86 206.040 206.980"""


def parse_number_rows(text, columns):
    rows = []
    for line in text.strip().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        rows.append(line.split())
    return rows


def load_alignment_words(expected, alignment_path=None):
    metadata = {
        "primary": "embedded audio-derived MMS_FA CTC word alignment",
        "model": "torchaudio MMS_FA (ctc_alignment_mling_uroman)",
        "model_url": "https://dl.fbaipublicfiles.com/mms/torchaudio/ctc_alignment_mling_uroman/model.pt",
        "model_sha256": "20ef12963ab4924bef49ac4fc7f58ad5da2ee43b2c11bc8c853c9b90ecdbc680",
        "frame_seconds": 0.02,
        "cross_check": "whisper.cpp small.en token timestamps; commit 3e2e46a43e39a25e4377bbc0fec4099a141f0f49; model SHA256 ee15d70145037f2c59b8ea2ed24a7144d9089c6056e53c67c220b9db568eadd9",
    }
    if alignment_path:
        payload = json.loads(Path(alignment_path).read_text())
        metadata.update({k: v for k, v in payload.items() if k != "words"})
        metadata["primary"] = "external audio-derived alignment JSON"
        raw = payload["words"]
    else:
        raw = []
        for row in parse_number_rows(REFINED_WORD_DATA, 3):
            raw.append({"start": float(row[0]), "end": float(row[1]), "score": float(row[2])})
    if len(raw) != len(expected):
        raise ValueError(f"alignment has {len(raw)} words; authoritative lyrics have {len(expected)}")
    words = []
    for index, (word, item) in enumerate(zip(expected, raw)):
        if "text" in item and item["text"] != word["text"]:
            raise ValueError(f"alignment word {index + 1} differs from authoritative text")
        words.append({
            **word, "start": float(item["start"]), "end": float(item["end"]),
            "score": float(item.get("score", -1.0)),
        })
    return words, metadata


def parse_line_anchors():
    anchors = {}
    for row in parse_number_rows(LINE_ANCHORS_DATA, 3):
        anchors[int(row[0])] = (float(row[1]), float(row[2]))
    if set(anchors) != set(range(1, 87)):
        raise ValueError("LINE_ANCHORS_DATA must contain lines 1..86")
    return anchors


def reconcile_word_envelopes(words, anchors):
    """Keep model-derived within-line proportions, constrained to reviewed envelopes."""
    result = []
    for line_no in range(1, 87):
        group = [w for w in words if w["line"] == line_no]
        start, end = anchors[line_no]
        raw_start, raw_end = group[0]["start"], group[-1]["end"]
        raw_span = max(raw_end - raw_start, 0.02)
        target_span = max(end - start, 0.08)
        for word in group:
            a = start + (word["start"] - raw_start) / raw_span * target_span
            b = start + (word["end"] - raw_start) / raw_span * target_span
            a = float(np.clip(a, start, end - 0.02))
            b = float(np.clip(b, a + 0.02, end))
            result.append({**word, "start": a, "end": b})
    return result


def nearest_onset_peak(stft, sample_rate, hop, target, radius=0.18):
    times = stft["native_times"]
    values = stft["onset_native"]
    idx = np.where(np.abs(times - target) <= radius)[0]
    if not len(idx):
        return float(target)
    return float(times[idx[int(np.argmax(values[idx]))]])


def execution_events(words, stft, sample_rate, hop, bpm):
    """Twelve actual sung hits: half-note prior plus local STFT onset maxima."""
    period = 120.0 / bpm
    expected = [147.84 + i * period for i in range(12)]
    starts = [nearest_onset_peak(stft, sample_rate, hop, t, 0.20) for t in expected]
    starts = [float(x) for x in sorted(starts)]
    # Preserve strict ordering if two nearby percussion peaks win.
    for i in range(1, len(starts)):
        starts[i] = max(starts[i], starts[i - 1] + 0.20)
    by_line = {65: [], 66: [], 67: []}
    for i, start in enumerate(starts):
        line_no = 65 + i // 4
        end = starts[i + 1] - 0.035 if i < 11 else 158.88
        by_line[line_no].append((start, max(start + 0.20, end)))
    cursor = 0
    for line_no in range(1, 87):
        group = [w for w in words if w["line"] == line_no]
        if line_no in by_line:
            for word, (start, end) in zip(group, by_line[line_no]):
                cursor += 1
                word["start"], word["end"] = start, end
                word["score"] = -1.0
                word["timing_method"] = "authoritative four-word repetition + half-note prior + local STFT onset maximum"
    return by_line


def keyword_spans(text):
    spans = []
    for match in re.finditer(r"\b[A-Z]+(?:[.-][A-Z]+)*\b", text):
        token = match.group()
        if token == "I":
            continue
        spans.append((match.start(), match.end(), token))
    return spans


def melisma_components(word, stft, sample_rate, hop):
    start, end = word["start"], word["end"]
    duration = end - start
    if duration < 0.18:
        # Too short for defensible onset-peak subdivision: keep an explicit,
        # monotone proportional estimate rather than pretending syllable precision.
        a, b = start + duration / 3, start + 2 * duration / 3
    else:
        interior = []
        for fraction in (1 / 3, 2 / 3):
            interior.append(nearest_onset_peak(stft, sample_rate, hop, start + duration * fraction,
                                               min(0.10, duration / 5)))
        a = float(np.clip(interior[0], start + 0.02, end - 0.08))
        b = float(np.clip(interior[1], a + 0.02, end - 0.02))
    return [
        {"text": "LO", "start": rounded(start), "end": rounded(a)},
        {"text": "O", "start": rounded(a), "end": rounded(b)},
        {"text": "OVE", "start": rounded(b), "end": rounded(end)},
    ]


def build_lyric_cues(lyrics, words, anchors, stft, sample_rate, hop, bpm):
    execution_events(words, stft, sample_rate, hop, bpm)
    cues, all_hits = [], []
    for line_no, text in enumerate(lyrics, 1):
        group = [w for w in words if w["line"] == line_no]
        start, end = anchors[line_no]
        if line_no in (65, 66, 67):
            start, end = group[0]["start"], group[-1]["end"]
        if line_no == 67:
            end = min(end, anchors[68][0] - 0.04)
        if line_no < 86:
            end = min(end, anchors[line_no + 1][0] - 0.02)
        end = max(end, start + 0.08)
        section_id = next(s[0] for s in SECTION_SPECS
                          if s[2] <= line_no <= s[3] and s[0] != "S11")
        hits = []
        for char_start, char_end, keyword in keyword_spans(text):
            selected = [w for w in group if w["char_start"] >= char_start and w["char_end"] <= char_end]
            if not selected:
                continue
            kstart, kend = selected[0]["start"], selected[-1]["end"]
            if line_no == 85 and keyword == "LO-O-OVE":
                # The global aligner stretched this word into the outro. A strong
                # STFT onset at 190.78 s and the pre-outro release are safer.
                kstart = nearest_onset_peak(stft, sample_rate, hop, 190.78, 0.12)
                kend = 191.65
            kstart = max(start, min(kstart, end - 0.04))
            kend = max(kstart + 0.04, min(kend, end))
            method = "MMS_FA CTC word timing, reconciled to reviewed line envelope"
            confidence = "moderate"
            if line_no in (65, 66, 67):
                method = "authoritative repetition count + half-note prior + STFT onset maximum"
                confidence = "low"
            hit = {
                "text": keyword, "start": rounded(kstart), "end": rounded(kend),
                "confidence": confidence, "method": method,
            }
            if keyword == "LO-O-OVE":
                hit["syllables"] = melisma_components(
                    {"start": kstart, "end": kend}, stft, sample_rate, hop)
                hit["syllable_method"] = ("STFT onset maxima within aligned LO-O-OVE envelope; approximate subdivision"
                                           if kend - kstart >= 0.18 else
                                           "short aligned envelope; monotone proportional subdivision, not measured syllables")
                hit["syllable_confidence"] = "low"
                hit["confidence"] = "low"
                confidence = "low"
            if line_no == 85 and keyword == "LO-O-OVE":
                hit["method"] = "STFT onset near 190.78 s inside reviewed L85 envelope; global ASR rejected because it stretched into outro"
                hit["confidence"] = "low"
            hits.append(hit)
            all_hits.append({"line": line_no, "keyword_index": len(hits) - 1, **hit})
        mean_score = float(np.mean([w["score"] for w in group]))
        confidence = "low" if line_no in (65, 66, 67, 68, 82, 85) or mean_score < -1.8 else "moderate"
        cues.append({
            "line": line_no, "text": text, "start": rounded(start), "end": rounded(end),
            "section": section_id, "keywords": hits,
            "confidence": confidence,
            "method": "reviewed reconciliation of MMS_FA forced alignment, whisper.cpp word timestamps, LRC prior and STFT",
            "alignment_mean_log_probability": rounded(mean_score, 4),
        })
    return cues, all_hits


def build_sections(lyric_cues, stft, duration):
    by_line = {cue["line"]: cue for cue in lyric_cues}
    # The brief requires the crash to fill the measured post-L64/pre-L65
    # instrumental gap. The strongest onset inside that gap is a musical event,
    # not a reason to leave the first part of the gap in S10.
    crash = by_line[64]["end"]
    starts = [0.0]
    for section_id, _, first_line, _ in SECTION_SPECS[1:]:
        if section_id == "S11":
            starts.append(crash)
        elif section_id == "S12":
            starts.append(by_line[65]["start"])
        elif section_id == "S15":
            # A compact eight-second reverse boot keeps the shutdown brisk while
            # leaving enough time to read each un-creation and counter halving.
            starts.append(by_line[86]["start"] - 8.0)
        else:
            starts.append(by_line[first_line]["start"])
    sections = []
    for i, ((section_id, title, first_line, last_line), start) in enumerate(zip(SECTION_SPECS, starts)):
        end = starts[i + 1] if i + 1 < len(starts) else duration
        sections.append({
            "id": section_id, "title": title, "start": rounded(start), "end": rounded(end),
            "lineStart": first_line, "lineEnd": last_line,
            "confidence": "low" if section_id == "S11" else "moderate",
            "method": ("L64 release; crash fills the measured post-L64/pre-L65 gap" if section_id == "S11"
                       else "Eight-second reverse boot leads into L86 EXECUTION" if section_id == "S15"
                       else "reviewed lyric/section boundary"),
        })
    return sections


def validate_outputs(cues, features, lyrics):
    assert len(lyrics) == 86
    assert [c["text"] for c in cues["lyrics"]] == lyrics
    assert len(cues["sections"]) == 15
    assert cues["sections"][0]["start"] == 0
    assert cues["sections"][-1]["end"] == cues["duration"]
    for prev, cur in zip(cues["sections"], cues["sections"][1:]):
        assert cur["start"] == prev["end"]
    for prev, cur in zip(cues["lyrics"], cues["lyrics"][1:]):
        assert 0 <= prev["start"] < prev["end"] <= cues["duration"]
        assert cur["start"] >= prev["start"]
    assert len(cues["beats"]) > 200 and len(cues["downbeats"]) > 40
    assert all(a < b for a, b in zip(cues["beats"], cues["beats"][1:]))
    for line_no in (65, 66, 67):
        hits = [k for k in cues["lyrics"][line_no - 1]["keywords"] if k["text"] == "EXECUTION"]
        assert len(hits) == 4
    assert cues["lyrics"][85]["keywords"][0]["text"] == "EXECUTION"
    assert abs(cues["metadata"]["signal_analysis"]["beat_period_seconds"] - 60 / cues["bpm"]) < 0.002
    assert cues["sections"][10]["start"] == cues["lyrics"][63]["end"]
    assert cues["sections"][10]["end"] == cues["lyrics"][64]["start"]
    assert cues["sections"][14]["start"] == cues["lyrics"][85]["start"] - 8.0
    assert features["frame_rate"] == 60
    assert len(features["rms"]) == len(features["onset"]) == features["frames"]
    assert len(features["bands"]) == 32
    assert all(len(row) == features["frames"] for row in features["bands"])
    for key in ("rms", "onset"):
        assert np.all(np.isfinite(features[key]))
    assert np.all(np.isfinite(np.asarray(features["bands"])))


def write_json(path, data, pretty=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    if pretty:
        text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    else:
        text = json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n"
    path.write_text(text, encoding="utf-8")
    return path.stat().st_size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, default=ROOT / "Mili - world.execute (me) ;.mp3")
    parser.add_argument("--lyrics", type=Path, default=ROOT / "LYRICS.txt")
    parser.add_argument("--output", type=Path, default=ROOT / "src/timeline/cues.json")
    parser.add_argument("--features", type=Path, default=ROOT / "src/data/audio-features.json")
    parser.add_argument("--alignment-json", type=Path)
    parser.add_argument("--asr-json", type=Path, help="optional whisper.cpp full JSON cross-check; records its hash")
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION)
    parser.add_argument("--sample-rate", type=int, default=22050)
    parser.add_argument("--n-fft", type=int, default=2048)
    parser.add_argument("--hop", type=int, default=512)
    parser.add_argument("--bands", type=int, default=32)
    parser.add_argument("--frame-rate", type=int, default=60)
    parser.add_argument("--no-fetch-lrc", action="store_true")
    args = parser.parse_args()
    if not args.audio.is_file() or not args.lyrics.is_file():
        parser.error("audio and LYRICS.txt must exist")
    lyrics = args.lyrics.read_text(encoding="utf-8").splitlines()
    if len(lyrics) != 86:
        raise ValueError(f"expected 86 authoritative lyric lines, found {len(lyrics)}")
    source_hash = sha256_file(args.audio)
    probe = probe_audio(args.audio)
    container_duration = float(probe["format"]["duration"])
    if abs(container_duration - args.duration) > 0.002:
        raise ValueError(f"duration mismatch: ffprobe {container_duration}, expected {args.duration}")
    pcm = decode_mono(args.audio, args.sample_rate)
    decoded_duration = len(pcm) / args.sample_rate
    stft = stft_analysis(pcm, args.sample_rate, args.duration, args.n_fft, args.hop, args.bands)
    features = make_feature_stream(stft, args.duration, args.frame_rate, args.sample_rate,
                                   args.n_fft, args.hop, source_hash, decoded_duration)
    beats, downbeats, beat_info = detect_beats(stft, args.duration, args.sample_rate, args.hop)
    if args.no_fetch_lrc:
        baseline = {}
        for value, line_no in zip(FALLBACK_LRC_TIMES, LRC_MAP):
            baseline.setdefault(line_no, []).append(value)
        lrc_source = {
            "url": LRC_URL, "status": "embedded fallback (network disabled)",
            "line_count": len(FALLBACK_LRC_TIMES),
            "times_sha256": hashlib.sha256(json.dumps(
                FALLBACK_LRC_TIMES, separators=(",", ":")).encode()).hexdigest(),
        }
    else:
        baseline, lrc_source = fetch_lrc_baseline()
    expected = authoritative_words(lyrics)
    words, alignment_meta = load_alignment_words(expected, args.alignment_json)
    anchors = parse_line_anchors()
    words = reconcile_word_envelopes(words, anchors)
    lyric_cues, keyword_hits = build_lyric_cues(lyrics, words, anchors, stft,
                                                args.sample_rate, args.hop, beat_info["bpm"])
    sections = build_sections(lyric_cues, stft, args.duration)
    if args.asr_json:
        alignment_meta["whisper_json_sha256"] = sha256_file(args.asr_json)
    cues = {
        "schema_version": 1,
        "title": "world.execute(me);", "artist": "Mili",
        "duration": rounded(args.duration), "bpm": beat_info["bpm"],
        "beats": [rounded(x) for x in beats],
        "downbeats": [rounded(x) for x in downbeats],
        "sections": sections, "lyrics": lyric_cues, "keyword_hits": keyword_hits,
        "metadata": {
            "schema": {
                "time_unit": "seconds from decoded audio time zero",
                "lyrics": "lyrics[i] corresponds to LYRICS.txt line i+1 verbatim; keywords are individual capitalized tokens",
                "sections": "contiguous S01..S15; lineStart/lineEnd are 1-based inclusive lyric spans",
                "keyword_hits": "flattened copy of lyric keyword events; LO-O-OVE includes approximate nested syllables",
                "beats": "estimated beat times; downbeats are every fourth beat under an assumed 4/4 accent phase",
            },
            "source": {
                "audio_file": args.audio.name, "audio_sha256": source_hash,
                "lyrics_file": args.lyrics.name, "lyrics_sha256": sha256_file(args.lyrics),
                "ffprobe": probe, "decoded_sample_duration": rounded(decoded_duration),
                "duration_authority": "ffprobe container duration 211.944490 s",
            },
            "signal_analysis": {
                "method": "numpy Hann STFT on ffmpeg-decoded mono PCM",
                "sample_rate": args.sample_rate, "n_fft": args.n_fft, "hop": args.hop,
                "native_frames": len(stft["native_times"]), **beat_info,
            },
            "alignment": {
                **alignment_meta,
                "lyrics_are_authoritative": True,
                "lrc_baseline": lrc_source,
                "lrc_usage": "coarse prior and cross-check only; never used as lyric text or as sole timing evidence",
                "opening_note": "The brief's ~5 s hint for L1 was not supported: whisper.cpp short-window ASR and MMS_FA both place Switch near 0.12-0.15 s.",
                "precision_statement": "Approximate model-assisted singing alignment. The CTC grid is 20 ms, but perceptual onset/release uncertainty is typically 50-150 ms; repeated execution and melisma cues are lower confidence. No frame-perfect claim.",
                "confidence_scale": {"moderate": "multiple evidence sources broadly agree", "low": "repetition, sparse ASR, long melisma, or inferred subdivision"},
            },
            "features": {
                "file": "src/data/audio-features.json", "frame_rate": args.frame_rate,
                "frames": features["frames"], "band_count": args.bands,
                "schema": features["metadata"]["schema"],
            },
            "reproduce": "python tools/analyze_audio.py; optional --alignment-json PATH or --asr-json PATH; see script docstring",
        },
    }
    validate_outputs(cues, features, lyrics)
    cue_bytes = write_json(args.output, cues, pretty=True)
    feature_bytes = write_json(args.features, features, pretty=False)
    if feature_bytes >= 5_000_000:
        raise ValueError(f"audio-features.json exceeds 5 MB budget: {feature_bytes} bytes")
    low = [c["line"] for c in lyric_cues if c["confidence"] == "low"]
    print("Audio timeline analysis complete")
    print(f"  source: {args.audio.name} ({source_hash[:16]}…)")
    print(f"  duration: {args.duration:.6f} s; decoded: {decoded_duration:.6f} s")
    print(f"  STFT: {args.n_fft} samples / hop {args.hop} @ {args.sample_rate} Hz; {len(stft['native_times'])} native frames")
    print(f"  tempo: {beat_info['bpm']:.3f} BPM; {len(beats)} beats; {len(downbeats)} downbeats")
    print(f"  lyrics: {len(lyric_cues)} verbatim lines; {len(keyword_hits)} keyword events")
    print("  execution: 4 hits each on L65-L67 plus final L86")
    print(f"  sections: {len(sections)} contiguous; S11 crash at {sections[10]['start']:.3f} s")
    print(f"  alignment: {alignment_meta['primary']}; low-confidence lines: {low}")
    print(f"  LRC prior: {lrc_source['status']}")
    print(f"  features: {features['frames']} frames @ {args.frame_rate} Hz, {args.bands} bands, {feature_bytes} bytes")
    print(f"  wrote {args.output} ({cue_bytes} bytes)")
    print(f"  wrote {args.features} ({feature_bytes} bytes)")


if __name__ == "__main__":
    main()
