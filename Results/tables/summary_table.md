# Quantitative Evaluation Summary (Experiment 1)

## Overall (All 8 Scenes: 3 Synthetic GT + 5 Real Photographs, Near & Far Focus)

| Method | Guided | Bleeding (↓) | Halo Grad (↓) | Sharp Ratio | Focus PSNR (dB, ↑) | Focus SSIM (↑) | Blur-Depth ρ (↑) | Render (ms) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform Blur | Yes | 0.0525 | 0.0513 | 0.115 | 23.22 | 0.6210 | -0.008 | 7.8 |
| Naive Depth Blur | Yes | 0.0158 | 0.0123 | 0.934 | 68.06 | 0.9893 | 0.680 | 93.6 |
| Occlusion-Aware Layered (Ours) | Yes | 0.0116 | 0.0117 | 0.941 | 59.94 | 0.9840 | 0.631 | 338.2 |
| Gather Bokeh (Fast) | Yes | 0.0144 | 0.0151 | 0.933 | 63.95 | 0.9885 | 0.643 | 139.1 |


## Synthetic Ground-Truth Scenes (3 Scenes × Near/Far, with Full-Reference GT DoF)

| Method | Guided | Bleeding (↓) | Halo Grad (↓) | Sharp Ratio | Focus PSNR (dB, ↑) | Focus SSIM (↑) | Blur-Depth ρ (↑) | Render (ms) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform Blur | Yes | 0.0835 | 0.0769 | 0.014 | 20.37 | 0.5122 | -0.009 | 9.4 |
| Naive Depth Blur | Yes | 0.0301 | 0.0156 | 0.951 | 85.82 | 0.9952 | 0.827 | 99.7 |
| Occlusion-Aware Layered (Ours) | Yes | 0.0107 | 0.0083 | 0.984 | 84.84 | 0.9980 | 0.788 | 265.2 |
| Gather Bokeh (Fast) | Yes | 0.0190 | 0.0177 | 0.954 | 74.65 | 0.9968 | 0.803 | 151.3 |


## Real Photographs (5 Scenes × Near/Far, Depth Anything V2 Base CPU)

| Method | Guided | Bleeding (↓) | Halo Grad (↓) | Sharp Ratio | Focus PSNR (dB, ↑) | Focus SSIM (↑) | Blur-Depth ρ (↑) | Render (ms) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform Blur | Yes | 0.0338 | 0.0359 | 0.175 | 24.93 | 0.6862 | -0.007 | 6.9 |
| Naive Depth Blur | Yes | 0.0072 | 0.0103 | 0.924 | 57.41 | 0.9858 | 0.592 | 90.0 |
| Occlusion-Aware Layered (Ours) | Yes | 0.0121 | 0.0138 | 0.915 | 45.00 | 0.9755 | 0.537 | 381.9 |
| Gather Bokeh (Fast) | Yes | 0.0117 | 0.0135 | 0.920 | 57.53 | 0.9835 | 0.547 | 131.8 |

