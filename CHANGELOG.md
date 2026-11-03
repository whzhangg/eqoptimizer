# Change log

## 2026-11-03

- replaced Adam-based latent chemical-potential initialization with L-BFGS using a
  strong-Wolfe line search and gradient tolerance of `1e-5`. Known-composition Gibbs
  energies and dense sampled phase surfaces are computed once and detached, so closure
  evaluations reuse energies and compositions without repeated internal minimization.

- added `SampledPhaseSurface` and model/system `sample_surface()` interfaces for fixed-pool
  grand-potential evaluation. Grand potentials remain scalar tensors; the experimental
  weighted-composition result and one-step chemical-potential correction were removed.
  Main optimization retains joint model and latent-mu updates.

- unified CEF grand-potential sampling for fixed surfaces and EGD. Sampling combines the
  interior q-grid, equal shares of uniform and boundary-biased Dirichlet samples
  (concentrations 1 and 0.3), the fully mixed point, and exact valid end-members.
  Zero-real-atom states are excluded, and exact zero occupancies are preserved during EGD.

- shared stable/unstable penalty calculation between mu initialization and main training.
  Initialization now uses the configured loss weights and, consistently with training,
  excludes observed stable phases from the unstable penalty. Removed the duplicated
  fixed-Gibbs loss function.

- simplified thermodynamic-system interfaces: `get_gibbs_energy()` and
  `get_grand_potential()` are direct abstract implementation points, removing redundant
  per-phase forwarding methods.

- added `mu_init_sampling_density`, defaulting to 500 samples per active internal degree
  of freedom. Removed obsolete initialization learning-rate, cosine-decay, and
  parameter-change tolerance options; updated the reference and example configurations.
  Initialization reports iterations, evaluations, sampled loss, gradient norm, and mu.

## 2026-11-01

- improved constrained Gibbs-energy EGD to reject uphill proposals using physical Gibbs energy,
  restore accepted coordinates and gradients, and halve the rejected samples' step sizes.
  Final proposals are also checked before pooling, preserving gradients to model parameters.

- retained per-sample Gibbs step sizes during minimization and cached them alongside live
  coordinates, replacing the composition-wide `gibbs_eta_factor`. Both Gibbs-energy and
  grand-potential EGD now limit retained step sizes by the freshly calculated gradient-based
  bound, allowing adaptive reductions without increasing previously reduced steps.

- added `gibbs_energy_initial_steps_factor`, defaulting to 4, to increase the descent budget
  on the first Gibbs-energy evaluation with a fresh runtime cache.

- changed `loss_threshold` to apply only to the weighted stable and unstable data losses,
  excluding regularization. The optimization objective and best-checkpoint selection still
  include regularization; early-stopping messages now explicitly report data loss.

## 2026-10-31

- added `PhaseEquilibrium.active_elements`, inferred from nonzero compositions when all phase
  compositions are known. If any composition is unknown, the full chemical system is retained.
  Chemical-potential calculations now use this active system, supporting unary transitions
  directly within binary or higher-component models.

- restricted CEF grand-potential sampling and minimization to elements present in the
  chemical-potential dictionary, while retaining vacancies. Excluded species remain exactly
  zero in full-coordinate energy evaluations and cached samples. Both EGD and SciPy paths
  support these chemical-system boundaries.

- made competing-phase selection model-aware, including feasible restrictions of multicomponent
  phases while excluding phases whose sublattices require absent elements.

## 2026-10-28

- improved grand-potential EGD to reject uphill proposals jointly across sublattices for each
  sample, restore its accepted state and gradient, and halve its step sizes. Acceptance checks
  reuse existing evaluations rather than introducing a full backtracking loop.

- cached grand-potential step sizes alongside live coordinates so warm starts retain progress
  instead of repeating overshooting updates.

- added `grand_potential_initial_steps_factor`, defaulting to 4, to increase the descent budget
  on the first grand-potential evaluation with a fresh runtime cache.

## 2026-10-27

- added minimized internal coordinate point in the Gibbs energy to the grand potential samples to faciliate accurate calculation.

- changed the parser to allow "*" for sublattices.

- disordered reference phases are excluded from the considered phases that can participate in equilibrium. This is done by adding "excluded_phase_ids" to the system.

- added interior simplex `q`-grid sampling for grand-potential minimization, combined with
  optional Dirichlet samples and cached live points.

- separated Gibbs-energy and grand-potential sampling options. Random sample counts now scale
  with the number of internal degrees of freedom.

- separated composition-specific Gibbs runtime caches from phase-specific grand-potential
  caches, preventing repeated occurrences of the same phase from sharing Gibbs states.

- updated TDB export to write optimized `FUNCTION` definitions with their original temperature
  intervals instead of copying the initial definitions unchanged.

## 2026-10-24

- added order-disorder model (split-CEF) documented in '/docs/calphad.md'.

- improved parser to support different ways to specify the thermodynamic model parameters. This is now also documented in '/docs/calphad.md'.

## 2026-10-25

- recursive parsing of the TDB file supporting FUNCTIONs as individual Module with parameter and reuse of FUNCTION in other expressions. Temperature segment is also supported

## 2026-10-21

### Code changes

- refactored CEF energy evaluation into additive contributions. `CEFSurface` now represents a
  reusable collection of CEF terms, while `CEF` can combine multiple contributions without
  embedding their implementation details.

- added the Inden-Hillert-Jarl magnetic Gibbs-energy contribution. Curie temperature and magnetic
  moment are represented as CEF surfaces, allowing their parameters to vary with the internal
  coordinates and participate in gradient-based optimization.

- extended CEF TDB parsing to read ordinary Gibbs-energy, Curie-temperature, and magnetic-moment
  parameters and assemble the corresponding nonmagnetic and magnetic contributions.

- introduced the `TemperatureExpression` interface and the differentiable
  `ParameterizedExpression`. Symbolic expressions use `T` as temperature and treat their other
  symbols as trainable PyTorch parameters; compiled expressions are rebuilt automatically after
  serialization.

- added `SymbolicCEFParser` as an alternative path for constructing complete CEF models directly
  from parameterized TDB expressions while retaining the existing polynomial parser.

- added DataFrame and CSV conversion functions for phase-equilibrium training data. Rows are
  grouped by integer `eq_index`, phases are resolved through a supplied `ThermodynamicSystem`, and
  blank composition rows represent unknown phase compositions.

### command-line workflow

- added the `eqopt-calphad` command-line workflow, which constructs an `EnsembleSystem` from a
  parameterized TDB, loads phase equilibria from CSV, applies optional YAML configuration, and
  writes optimization checkpoints and an optimized TDB.

- added a fully commented reference configuration at `config/calphad-default.yaml` containing all
  current CEF solver, optimization, and runtime defaults.

- renamed the installed distribution and command-line entry point to `eqopt` and
  `eqopt-calphad`, respectively, and updated the package version to 0.2.

## 2026-07-29

- added `prepare_for_loss()` method to thermodynamic models, which can trigger some actions before loss functions are calculated, such as doing some internal minimization.

- added example of `AuCu` in which a semi-empirical EAM potential is optimized based on a simplified binary phase diagram of the system.
