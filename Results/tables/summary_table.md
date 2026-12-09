# Quantitative Evaluation Summary (Experiment 1)

## Overall (All 8 Scenes: 3 Synthetic GT + 5 Real Photographs, Near & Far Focus)

| Method | Guided | Bleeding (↓) | Halo Grad (↓) | Sharp Ratio | Focus PSNR (dB, ↑) | Focus SSIM (↑) | Blur-Depth ρ (↑) | Render (ms) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform Blur | Yes | 0.0496 | 0.1770 | 0.103 | 22.70 | 0.6053 | -0.008 | 8.2 |
| Naive Depth Blur | Yes | 0.0211 | 0.0553 | 0.876 | 65.76 | 0.9832 | 0.680 | 100.2 |
| Occlusion-Aware Layered (Ours) | Yes | 0.0251 | 0.0571 | 0.866 | 45.35 | 0.9668 | 0.631 | 366.5 |
| Gather Bokeh (Fast) | Yes | 0.0207 | 0.0641 | 0.864 | 46.74 | 0.9793 | 0.643 | 151.9 |


## Synthetic Ground-Truth Scenes (3 Scenes × Near/Far, with Full-Reference GT DoF)

| Method | Guided | Bleeding (↓) | Halo Grad (↓) | Sharp Ratio | Focus PSNR (dB, ↑) | Focus SSIM (↑) | Blur-Depth ρ (↑) | Render (ms) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform Blur | Yes | 0.0814 | 0.1849 | 0.015 | 20.31 | 0.5044 | -0.009 | 10.6 |
| Naive Depth Blur | Yes | 0.0314 | 0.0689 | 0.914 | 85.18 | 0.9902 | 0.827 | 112.7 |
| Occlusion-Aware Layered (Ours) | Yes | 0.0258 | 0.0418 | 0.926 | 60.34 | 0.9811 | 0.788 | 291.0 |
| Gather Bokeh (Fast) | Yes | 0.0234 | 0.0740 | 0.901 | 46.93 | 0.9872 | 0.803 | 170.6 |


## Real Photographs (5 Scenes × Near/Far, Depth Anything V2 Base CPU)

| Method | Guided | Bleeding (↓) | Halo Grad (↓) | Sharp Ratio | Focus PSNR (dB, ↑) | Focus SSIM (↑) | Blur-Depth ρ (↑) | Render (ms) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform Blur | Yes | 0.0305 | 0.1723 | 0.155 | 24.14 | 0.6659 | -0.007 | 6.7 |
| Naive Depth Blur | Yes | 0.0149 | 0.0472 | 0.854 | 54.11 | 0.9789 | 0.592 | 92.7 |
| Occlusion-Aware Layered (Ours) | Yes | 0.0246 | 0.0663 | 0.830 | 36.36 | 0.9582 | 0.537 | 411.7 |
| Gather Bokeh (Fast) | Yes | 0.0191 | 0.0582 | 0.842 | 46.62 | 0.9746 | 0.547 | 140.7 |

