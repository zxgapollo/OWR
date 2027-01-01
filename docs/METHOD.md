# From the paper to the code

| Paper | Code |
|---|---|
| Phase quadratic, Eq. 3 and 18 | `owr.phase.phase_normal_equations`, `pool` |
| Fixed-image tensor for the directional analysis, Eq. 4 | `owr.phase.fixed_image_tensor`, `owr.analysis.directional` |
| Damping, Eq. 5 | `owr.phase.damping` |
| LPR, Eq. 6 | `owr.refine.solve_lpr` |
| Schur complement, Eq. 9 | `owr.refine.reduce_system` |
| Joint solution, Eq. 10 | `owr.refine.solve_owr`, `owr.bases.FourierBasis.solve` |
| Directional weights, Eq. 12 | `owr.refine.transfer_weights` |
| Limiters, Eq. 7 and F.2 | `owr.refine.Refiner.velocity` |
| Algorithm 1 | `owr.refine.Refiner.__call__` |
| Gain decomposition, Theorem 1 | `owr.analysis.gain` |
| Scalar and sequential controls, Appendix D | `solve_scalar`, `solve_sequential` |
| Alternative bases and basis size | `owr.bases.SeparableBasis`, `RefineConfig(order=...)` |
| Morphon and its coupled variant, Appendix B and Table D.15 | `owr.baselines.morphon` |
| Instance optimisation | `owr.baselines.instance_opt` |
| Reg-TTR, Appendix C | `owr.baselines.regttr` |
| Directional error model, Appendix D | `owr.analysis.uncertainty` |
| Paired bootstrap | `owr.analysis.stats` |
| Two-site example, Fig. 3 | `examples/two_sites.py` |
| Synthetic gain, Fig. 8a,b | `scripts/synthetic_gain.py` |

## Notes on the implementation

* Six entries of `T_L` and three of `m_L` are transformed once. The reduced matrix
  is then filled by looking up sums and differences of basis frequencies, so its
  cost does not grow with the number of voxels times `K^2`.
* The `3K x 3K` system is assembled and solved in double precision. All other
  steps use single precision.
* The phase difference is undefined where a response vanishes. Rounding there can
  move single voxels of the final field by about `1e-3` voxels between devices or
  between the chunked and the full mode.
* The joint solve is exact for the quadratic of one layer. The limiters, the
  smoothing of the local term and the composition are applied afterwards, so
  Theorem 1 describes the quadratic update and not the complete pipeline.
