# Quantitative Evaluation Summary (Experiment 1)

## Overall (All 8 Scenes: 3 Synthetic GT + 5 Real Photographs, Near & Far Focus)

| Method | Guided | Bleeding (↓) | Halo Grad (↓) | Sharp Ratio | Focus PSNR (dB, ↑) | Focus SSIM (↑) | Blur-Depth ρ (↑) | Render (ms) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform Blur | Yes | 0.0499 | 0.1663 | 0.106 | 22.69 | 0.5979 | -0.011 | 7.9 |
| Naive Depth Blur | Yes | 0.0217 | 0.0565 | 0.873 | 65.71 | 0.9809 | 0.675 | 97.5 |
| Occlusion-Aware Layered (Ours) | Yes | 0.0238 | 0.0453 | 0.880 | 46.09 | 0.9638 | 0.624 | 330.7 |
| Gather Bokeh (Fast) | Yes | 0.0240 | 0.0446 | 0.910 | 47.55 | 0.9800 | 0.641 | 448.0 |


## Synthetic Ground-Truth Scenes (3 Scenes × Near/Far, with Full-Reference GT DoF)

| Method | Guided | Bleeding (↓) | Halo Grad (↓) | Sharp Ratio | Focus PSNR (dB, ↑) | Focus SSIM (↑) | Blur-Depth ρ (↑) | Render (ms) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform Blur | Yes | 0.0814 | 0.1849 | 0.015 | 20.31 | 0.5044 | -0.009 | 10.0 |
| Naive Depth Blur | Yes | 0.0314 | 0.0689 | 0.914 | 85.18 | 0.9902 | 0.827 | 103.3 |
| Occlusion-Aware Layered (Ours) | Yes | 0.0274 | 0.0410 | 0.930 | 63.14 | 0.9826 | 0.779 | 301.4 |
| Gather Bokeh (Fast) | Yes | 0.0254 | 0.0389 | 0.930 | 59.03 | 0.9823 | 0.765 | 504.1 |


## Real Photographs (5 Scenes × Near/Far, Depth Anything V2 Small CPU)

| Method | Guided | Bleeding (↓) | Halo Grad (↓) | Sharp Ratio | Focus PSNR (dB, ↑) | Focus SSIM (↑) | Blur-Depth ρ (↑) | Render (ms) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform Blur | Yes | 0.0310 | 0.1551 | 0.160 | 24.13 | 0.6541 | -0.012 | 6.7 |
| Naive Depth Blur | Yes | 0.0159 | 0.0491 | 0.848 | 54.03 | 0.9753 | 0.585 | 93.9 |
| Occlusion-Aware Layered (Ours) | Yes | 0.0215 | 0.0479 | 0.850 | 35.87 | 0.9526 | 0.531 | 348.2 |
| Gather Bokeh (Fast) | Yes | 0.0232 | 0.0480 | 0.897 | 40.66 | 0.9787 | 0.566 | 414.4 |

