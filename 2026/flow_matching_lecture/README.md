# Deep Generative Modeling: Flow Matching & Diffusion (2026)

Student slides for the COMP0188 guest lecture on Deep Generative Modeling.

## View Online

- **GitHub Pages:** [Open interactive slides](https://r-icntay.github.io/COMP0188-Deep-Representations-and-Learning/2026/flow_matching_lecture/)

## Companion Notebook

- [mnist_cfg_flow_matching.ipynb](mnist_cfg_flow_matching.ipynb): step-by-step PyTorch walkthrough of everything the lecture covered by training a compact class-conditioned U-Net with CondOT Flow Matching and Classifier-Free Guidance on 28x28 MNIST.

## View Locally

Because the slides include interactive widgets, local MathJax, and embedded videos, serve this folder over HTTP rather than opening `index.html` directly via `file://`:

```bash
cd 2026/flow_matching_lecture
python3 -m http.server 8000
```

Then open `http://localhost:8000` in your browser.
