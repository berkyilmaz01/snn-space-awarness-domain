# Implementation Statement

## Independent Implementation from Published Research

This document clarifies the originality of the SpikeSEG codebase and its relationship to the academic literature it builds upon.

---

## What We Did

We independently implemented a spiking neural network pipeline for satellite detection and instance segmentation using event camera data. **Every line of code in this repository was written by our team.** We did not copy, fork, or derive code from any existing implementation.

Our implementation was built by following the **published methodologies** described in peer-reviewed academic papers. These papers describe algorithms, equations, and architectures in sufficient detail for independent reproduction — which is the intended purpose of academic publication.

---

## How We Built It

We followed standard scientific practice:

1. **Read the papers** — We studied the published methods, equations, and architectural descriptions
2. **Understood the theory** — We worked through the mathematics (STDP update rules, neuron dynamics, WTA mechanisms)
3. **Wrote our own code** — We implemented everything from scratch in PyTorch, making our own engineering decisions about data structures, class hierarchies, training loops, and tooling
4. **Tested and validated** — We built our own test suite, evaluation framework, and debugging tools

This is how all applied research works. Papers exist to be reproduced and built upon.

---

## Academic Sources We Followed

| Paper | What we implemented from it |
|---|---|
| Kheradpisheh et al., 2018 — *Neural Networks* | STDP learning rule (Equation 3), IF/LIF neuron models, WTA competition mechanism |
| Kirkland et al., 2020 — *IEEE IJCNN* | Encoder-decoder architecture with tied weights, saliency mapping via decoder |
| Kirkland et al., 2022 — *IEEE TNNLS* | HULK algorithm (hierarchical spike unravelling), SMASH scoring (spike hash + spatial IoU) |
| Kirkland et al., 2023 — *IEEE IGARSS* | Layer-wise leak configuration, application to space domain awareness |
| Afshar et al., 2020 — *IEEE Sensors Journal* | EBSSA dataset format and preprocessing approach |

All sources are fully cited in our README and code docstrings.

---

## What Is Ours

- The complete PyTorch codebase (~26,000 lines)
- Training pipeline with checkpointing, convergence monitoring, and signal handling
- Inference pipeline with NMS and bounding box output
- Evaluation framework with threshold sweeps and noise robustness testing
- Data loading and preprocessing for EBSSA and N-MNIST
- Visualization and animation tools
- FPGA quantization tooling for ZCU102 deployment
- Configuration management system
- Unit test suite
- All engineering decisions, parameter tuning, and integration work

---

## What Is Not Ours

The **algorithms and methods** themselves were published by the original authors. We do not claim to have invented:

- The STDP learning rule
- The Winner-Take-All competition mechanism
- The SpikeSEG encoder-decoder architecture
- The HULK-SMASH instance segmentation approach
- The layer-wise leak configuration
- The EBSSA dataset

These are published scientific contributions by their respective authors, and we credit them accordingly.

---

## Analogy

This is equivalent to a team implementing a sorting algorithm from a textbook. The algorithm (e.g., quicksort) is published knowledge. The code that implements it is original work. We use the published algorithm; we wrote the code.

---

## Summary

| Aspect | Status |
|---|---|
| Code copied from another repository | **No** |
| Code generated from scratch by our team | **Yes** |
| Algorithms invented by us | **No** — they come from published papers |
| Implementation, engineering, and integration | **Yes** — entirely our work |
| Academic sources properly cited | **Yes** — in README, docstrings, and this document |

---

*This document is for internal use. Last updated: 2026-02-12.*
