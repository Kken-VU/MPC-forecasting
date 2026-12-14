# Attribution and third-party resources

The training infrastructure, trajectory model, image-backbone wrapper, data loading, sampling and benchmark evaluation are adapted from **MYRIAD / Flow Poke Transformer**, by Stefan Baumann and collaborators at CompVis. The upstream MIT license is retained verbatim in `LICENSE` and source attribution is preserved.

- Official code: https://github.com/CompVis/flow-poke-transformer
- MYRIAD project: https://compvis.github.io/myriad/
- MYRIAD paper: https://arxiv.org/abs/2604.09527
- FPT paper: https://arxiv.org/abs/2510.12777

Upstream credits include model components adapted from Katherine Crowson's k-diffusion (MIT). The DINOv3 model is accessed through Hugging Face Transformers and is not bundled. Model weights, datasets and externally sourced imagery retain their respective terms; the code license does not relicense those assets. The two supplied research figures are included as project illustrations, not as a redistribution of the underlying video datasets.

This package preserves the upstream API/class names where doing so supports reproducibility. This release reorganizes the source into the `mpc` package and includes motion-prior modifications and training, evaluation and prediction entrypoints.
