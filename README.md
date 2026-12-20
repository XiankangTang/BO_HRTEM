Requirements and Usage

To run this code, you need to install drprobe (available at https://www.er-c.org/barthel/drprobe/
) and drprobe_interface (https://github.com/FWin22/drprobe_interface
), as well as PyTorch, GPyTorch, and BoTorch.

The code has been tested with PyTorch 2.0.1, GPyTorch 1.11, and BoTorch 0.10.0.

To execute the workflow:

Run imaging.py to optimize imaging parameters.

Run position.py to fit atomic column positions and obtain an updated structure.

Run 3dbuild.py to construct the 3D structure of a single region. In this step, the initial structures were obtained from the optimization of atomic column positions.

Please note that this is an initial release. We will maintain and upgrade the code for newer versions of PyTorch, BoTorch, and GPyTorch in the future.

If you are using this software, please cite: 

Tang, X., Zhang, Y., Barthel, J., Jia, C.-L., Dunin-Borkowski, R. E., Zhang, H., & Jin, L. (2026). Physics-informed Bayesian optimization for quantitative high-resolution transmission electron microscopy. npj Computational Materials, 12, 369. https://doi.org/10.1038/s41524-026-02364-8

```bibtex
@article{Tang2026BOHRTEM,
  author  = {Tang, Xiankang and Zhang, Yixuan and Barthel, Juri and Jia, Chun-Lin and Dunin-Borkowski, Rafal E. and Zhang, Hongbin and Jin, Lei},
  title   = {Physics-informed Bayesian optimization for quantitative high-resolution transmission electron microscopy},
  journal = {npj Computational Materials},
  volume  = {12},
  pages   = {369},
  year    = {2026},
  doi     = {10.1038/s41524-026-02364-8}
}
```

Preprint: arXiv:2603.19943 (https://arxiv.org/abs/2603.19943)


