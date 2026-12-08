# Models

| file | model | parameters | short / long-range cutoff | elements | validated with |
|---|---|---|---|---|---|
| `so3lr-tauri-s-2606-lr10.so3lr` | SO3LR Tauri-S (2606) | 0.41 M | 4.5 / 10 Å | Z = 1–85 (H–At) | `so3lr/tauri`, `so3lr/native/pme` |
| `so3lr-tauri-m-2606-lr10.so3lr` | SO3LR Tauri-M (2606) | 0.53 M | 4.5 / 10 Å | Z = 1–85 (H–At) | `so3lr/tauri`, `so3lr/native/pme`, `so3lr/current`, `so3lr/turbo`, `so3lr/native/mpi` |
| `so3lr-tauri-l-2606-lr10.so3lr` | SO3LR Tauri-L (2606) | 1.79 M | 4.5 / 10 Å | Z = 1–85 (H–At) | `so3lr/tauri`, `so3lr/native/pme` |
| `so3lr.so3lr` | SO3LR (original, 2025) | — | 4.5 / 12 Å | Z = 1–99 | `so3lr/native/mpi`, `so3lr/turbo` (no C6 head, so no PME) |

The Tauri files load in every style; the last column lists what has been
checked against a reference. Tauri-S and -L follow the same code paths as
Tauri-M.

A `.so3lr` file holds the learned tensors, physical reference tables, an
architecture record, provenance metadata and checksums. The pair styles need
nothing else; no Python runs during MD. Loading a model checks its
architecture against what the build supports and refuses anything else.

## The Tauri files

Exported from the public Tauri 2606 checkpoints of the
[SO3LR package](https://github.com/general-molecular-simulations/so3lr) with
the converter in `tools/checkpoint_conversion`:

```bash
python tools/checkpoint_conversion/export_flax_so3lr.py --model so3lr-tauri-m-2606 \
    --output so3lr-tauri-m-2606-lr10.so3lr --theory-level 5 \
    --lr-cutoff 10.0 --lr-damping 2.0 --physical-constants jax-ase
```

(`-s-` and `-l-` likewise). "LR10" is the 10 Å long-range cutoff of this
export, with electrostatic and dispersion switch-on at 4.5 and 8.0 Å; energy
theory level 5. Each `*.provenance.json` records the checkpoint's SHA-256,
the architecture and the file's SHA-256:

| file | SHA-256 |
|---|---|
| `so3lr-tauri-s-2606-lr10.so3lr` | `44855b8d5f90da7ee63703c7be6cb1473a98e7ce35c92e010ad9107df10f5735` |
| `so3lr-tauri-m-2606-lr10.so3lr` | `fcff151e978c0b5e9cbef2d29d2d9649a4ab31bb8149046df5130113129510f5` |
| `so3lr-tauri-l-2606-lr10.so3lr` | `79e8a4d673a5d9c7f9486349f5d4d32b2803d176ca91b1aea46113a1d5b86415` |

These exact files were used for every validation in [../VALIDATION.md](../VALIDATION.md).

## License and citation

The Tauri weights are licensed by their authors under
[CC BY-NC 4.0](LICENSE.TAURI-WEIGHTS.CC-BY-NC-4.0) (attribution,
non-commercial use), as in the upstream SO3LR repository. `so3lr.so3lr`, the
original SO3LR model, is under the MIT license of that repository.

**If you use these models, cite the SO3LR papers:**

- A. Kabylda et al., *SO3LR Tauri: Generally Applicable Force Fields for
  Reactive (Bio)Molecular Simulations Covering the Periodic Table*,
  arXiv:2611.06237 (2026), <https://doi.org/10.48550/arXiv.2611.06237>
- A. Kabylda et al., *Molecular Simulations with a Pretrained Neural Network
  and Universal Pairwise Force Fields*, J. Am. Chem. Soc. 147, 33723 (2025),
  <https://doi.org/10.1021/jacs.5c09558>
- T. Frank et al., *A Euclidean transformer for fast and stable machine
  learned force fields*, Nat. Commun. 15, 6539 (2024),
  <https://doi.org/10.1038/s41467-024-50620-6>

The Tauri training data: <https://doi.org/10.5281/zenodo.22920714>.

```bibtex
@article{kabylda2026so3lr,
  title = {{SO3LR Tauri: Generally Applicable Force Fields for Reactive (Bio)Molecular Simulations Covering the Periodic Table}},
  author = {Kabylda, Adil and Br{\"{u}}nig, Florian N. and Gallegos, Miguel and Frank, J. Thorben and Moerman, Evgeny and Unke, Oliver T. and Chmiela, Stefan and M{\"{u}}ller, Klaus-Robert and Tkatchenko, Alexandre},
  journal = {arXiv preprint arXiv:2611.06237},
  year = {2026},
  doi = {10.48550/arXiv.2611.06237},
  url = {https://arxiv.org/abs/2611.06237},
}

@article{kabylda2025molecular,
  title={Molecular Simulations with a Pretrained Neural Network and Universal Pairwise Force Fields},
  author={Kabylda, Adil and Frank, J Thorben and Su{\'a}rez-Dou, Sergio and Khabibrakhmanov, Almaz and Medrano Sandonas, Leonardo and Unke, Oliver T and Chmiela, Stefan and M{\"u}ller, Klaus-Robert and Tkatchenko, Alexandre},
  journal={Journal of the American Chemical Society},
  volume={147},
  number={37},
  pages={33723},
  year={2025},
  doi={10.1021/jacs.5c09558}
}

@article{frank2024euclidean,
  title={A Euclidean transformer for fast and stable machine learned force fields},
  author={Frank, Thorben and Unke, Oliver and M{\"u}ller, Klaus-Robert and Chmiela, Stefan},
  journal={Nature Communications},
  volume={15},
  number={1},
  pages={6539},
  year={2024},
  doi={10.1038/s41467-024-50620-6}
}
```

## Other checkpoints

Convert other or retrained checkpoints once with the tools in
[../tools/checkpoint_conversion](../tools/checkpoint_conversion)
([../docs/MODEL_CONVERSION.md](../docs/MODEL_CONVERSION.md)).
`so3lr_capability_probe MODEL` (built with the native library) tells whether
this build supports a model, without LAMMPS.
