# Minimization in the loss function

To calculate the loss function, the minimized Gibbs energy or grand potential must be calculated with respect to a set of internal coordinates $\mathbf{y}$. We consider the case when the internal coordinates correspond to the occupancies of species in the structure which allow us to take into account substitutional disorder and defects. The minimization problem then has the following constraints on $\mathbf{y}$: $0 \le \mathbf{y} \le 1$ and $\sum_i y_i^{(s)} = 1$. For Gibbs energy, composition constraints $\mathbb{X}_i = N_i/ \sum_i N_i$ also have to be imposed. Explicitly, we have $(N-1)$ composition constraints for $N$ chemical species:
$$
\begin{align*}
\sum_s N_s y_{i}^{(s)} &= \mathbb{X}_i \left(\sum_{j\neq \mathrm{Va}}\sum_t N^{(t)} y_{j}^{(t)}\right) \\
&= \mathbb{X}_i \left(\sum_s N^{(s)}-\sum_t N^{(t)} y_{\mathrm{Va}}^{(t)} \right)
\end{align*}
$$
which is linear. 

## Sampling

The calculation has three stages: prepare feasible initial points, refine them by EGD, and pool
their energies. Sampling is different for grand potential and fixed-composition Gibbs energy.
Both energies are evaluated per mole of real atoms; vacancies contribute no real atoms.

### Active species

For Gibbs energy, elements below `active_composition_tol` in the target composition are removed
from the optimization coordinates. For grand potential, the allowed elements are the keys of
the chemical-potential dictionary. Vacancies remain allowed wherever they occur in a sublattice.
The values of the chemical potentials do not determine activity: a zero-valued chemical potential
still permits its element.

The optimizer works in reduced coordinates, but energy contributions are evaluated after
expanding to the full model ordering, with excluded species exactly zero. A sublattice with one
remaining species has occupancy one and no freedom. A phase is infeasible if a sublattice has no
allowed species, or if it cannot contain any real atoms in the requested chemical system.

### Grand-potential samples

The base sample set combines a deterministic interior grid and joint Dirichlet samples.
Let $k_s$ be the number of active species on sublattice $s$, including vacancy when present.

**Interior grid.** For each sublattice, `grand_potential_grid_q` defines the points
$$
y_i^{(s)}=\frac{m_i}{q+k_s-1},\qquad
m_i\in\mathbb{N}_{>0},\qquad \sum_i m_i=q+k_s-1.
$$
There are $\binom{q+k_s-2}{k_s-1}$ points on this sublattice. The joint grid is their Cartesian
product across sublattices. For a binary sublattice, these are $1/(q+1),\ldots,q/(q+1)$ for its
first occupancy. With the default $q=2$, a binary sublattice has the points $(1/3,2/3)$ and
$(2/3,1/3)$; a ternary sublattice has the three permutations of $(1/2,1/4,1/4)$.
A single-species sublattice contributes just $(1)$.

Setting `grand_potential_grid_q` to `None` disables this grid. The grid is strictly interior
within each active simplex: the current sampling path does not append a separate set of exact
endmembers.

**Dirichlet samples.** Each sublattice is sampled independently from
$\operatorname{Dirichlet}(1,\ldots,1)$, and corresponding rows are concatenated to make joint
states. Coordinates are floored at $10^{-8}$ and renormalized. The number of joint random states
is
$$
D_\Phi=\sum_s(k_s-1),\qquad
n_{\mathrm{Dir}}=\max(1,p_\Phi D_\Phi),
$$
where $p_\Phi$ is `grand_potential_n_dirichlet_samples_per_dof`. This is a linear sample-count
scaling with degrees of freedom; only the deterministic grid grows as a Cartesian product.

### Fixed-composition Gibbs samples

The sublattice sums and composition equations are assembled into
$\mathbf{C}\mathbf{y}=\mathbf{d}$, with $\mathbf{y}\geq0$. Sublattice normalization then also
implies $y_i^{(s)}\leq1$. Sampling proceeds as follows:

1. SciPy's `linprog` finds an initial feasible point. This step runs on the CPU.
2. A PyTorch SVD of $\mathbf{C}$ supplies a null-space basis $\mathbf{Z}$.
3. Each hit-and-run step draws a Gaussian vector $\mathbf{u}$ and normalizes
   $\mathbf{v}=\mathbf{Z}\mathbf{u}$. The feasible interval of
   $\mathbf{y}+t\mathbf{v}$ is determined by nonnegativity, and $t$ is drawn uniformly along it.
4. A chain of $10n_G$ points is generated. PyTorch farthest-point sampling retains $n_G$ points,
   starting from a random point and repeatedly selecting the point farthest from its nearest
   selected neighbor in Euclidean site-fraction distance.

The target number is
$$
D_G=n_{\mathrm{active}\ y}-\operatorname{rank}(\mathbf{C}_{\mathrm{active}}),\qquad
n_G=\max(1,p_G D_G),
$$
where $p_G$ is `gibbs_energy_n_samples_per_dof`, and $\mathbf{C}_{\mathrm{active}}$ contains the
active coordinate columns. The sampler returns points in the full coordinate ordering; active
coordinate reduction is applied in the subsequent constrained EGD. If the feasible space has
zero dimension, the feasible point is repeated as needed rather than running a random walk.
The chain points are correlated, and farthest-point selection is for coverage, not for producing
independent uniform samples.

For a fixed-stoichiometry phase, Gibbs energy is evaluated directly. A single-sublattice solid
solution without vacancies also uses the imposed composition directly and skips sampling and
internal minimization.

### Reuse between loss evaluations

When runtime data are supplied, the initial base samples are generated once and reused. Each
subsequent calculation starts from both these base samples and the best cached live states from
the previous calculation. Live states are selected by energy, without a diversity criterion.
Thus, the fixed base set preserves exploration from several starting points while live states
provide warm starts; new random base samples are not generated on every call.

The loss workflow keeps a separate Gibbs cache for each observed phase occurrence and
composition, and a grand-potential cache for each unique competing phase in an equilibrium.
All cached coordinates are detached tensors in the full model ordering. Runtime caches are
excluded when saving equilibrium optimization states, so restarting reconstructs them.

Both solvers also cache the actual step sizes alongside their live coordinates: one value per
sample for Gibbs energy, and one per sample and sublattice for grand potential. The same energy
ranking selects coordinates and step sizes, preserving their row alignment. Fresh base
trajectories initialize step sizes again on each call; they do not inherit a shared reduction
factor from previous calculations.

The grand-potential solver can additionally use `gibbs_live_y` if it is explicitly present in
the same cache: those states enter EGD, and their unchanged versions are also included in final
pooling. The ordinary loss workflow uses separate caches and does not automatically transfer
Gibbs states into the grand-potential cache.

## Exponential gradient descent

Second, all sampled points are refined in parallel using tensor operations. EGD, also called
exponentiated-gradient descent, conveniently preserves each sublattice simplex. The gradient is
computed from the sum of the independent sample objectives; this does not couple their updates.
The Python loop over sublattices constructs proposals from the same old full state and gradient,
rather than recomputing the gradient after changing each sublattice.

### Simplex update

Gradient descent problem can be expressed as the solution to the following minimization problem:
$$
\begin{align*}
\mathbf{x}^{t+1} &= \arg\min_{\mathbf{x}} \left\{ \underbrace{f(\mathbf{x}^{(t)}) + \langle \mathbf{g}, \mathbf{x}-\mathbf{x}^{(t)}\rangle}_{\text{linearized estimate at $\mathbf{x}$}} + \underbrace{\frac{\lambda}{2}||\mathbf{x}-\mathbf{x}^{(t)}||^2}_{\text{penalty}}\right\} \\
&= \arg\min_{\mathbf{x}} \left\{ \eta \langle \mathbf{g}, \mathbf{x}\rangle + \frac{1}{2}||\mathbf{x}-\mathbf{x}^{(t)}||^2\right\}
\end{align*}
$$
The penalty term ensures that the linear approximation remains valid. The second line is obtained by removing the part that does not depend on $\mathbf{x}$ and scaling by $\eta=1/\lambda$. $\langle a,b\rangle$ is the inner product between vectors $a$ and $b$. Denoting the bracketed term by $L$, minimizing $L$ leads to:
$$
\frac{\partial L}{\partial x_i^{(t+1)}} = \eta g_i^{(t)} + x_i^{(t+1)} - x_i^{(t)}= 0
$$
which gives the ordinary gradient descent. Similarly, we can change the penalty term from the Euclidean norm to a divergence measure to reflect the property of the underlying geometry. In the simplex, a vector can be interpreted as a probability distribution, and based on this, the Kullback-Leibler (KL) divergence measure can be introduced:
$$
\mathbf{x}^{t+1} = \arg\min_{\mathbf{x}\in\mathcal{X}} \left\{ \eta \langle \mathbf{g}^{(t)}, \mathbf{x}\rangle + D_{\mathrm{KL}}(\mathbf{x}|\mathbf{x}^{(t)})\right\}
$$
and we have to constrain $\mathbf{x}$ to be in the simplex: $\mathcal{X} = \{\mathbf{x}\mid \mathbf{x} \ge 0, \sum_i x_i = 1\}$. The constrained minimization can be performed using the Lagrangian:
$$
L = \eta \sum_i g_i^{(t)} x_i + \sum_i x_i \log\left(\frac{x_i}{x_i^{(t)}}\right) + \lambda \left(\sum_ix_i - 1\right)
$$
and the solution is given by:
$$
\begin{gather*}
x_i^{(t+1)} = x_i^{(t)} e^{-\eta g_i^{(t)} - 1 - \lambda} \\
e^{-1-\lambda} \sum_i x_i^{(t)} e^{-\eta g_i^{(t)}} = 1  
\end{gather*}
$$
so that we see $e^{-1-\lambda}$ is just a normalization factor, leading to:
$$
\boxed{
x_i^{(t+1)} = \frac{x_i^{(t)} e^{-\eta g_i^{(t)}}}{\sum_i x_i^{(t)} e^{-\eta g_i^{(t)}}}
}
$$
This form of gradient descent naturally satisfies the constraints that the internal coordinates should be confined in a simplex and can be extended to multiple sublattices. This formula is used to optimize the internal coordinates to obtain the grand potential.

### Grand-potential step sizes and acceptance

For sample $n$ and sublattice $s$, define the centered gradient
$$
\bar g_{ns}=\sum_i y_{nsi}g_{nsi},\qquad
\widetilde g_{nsi}=g_{nsi}-\bar g_{ns}.
$$
Centering leaves the normalized exponential update unchanged. At every iteration, a
gradient-based step-size limit is calculated as
$$
\eta_{ns}^{\mathrm{calc}}=\frac{\delta_\Phi}
{\max\left(\max_i y_{nsi}|\widetilde g_{nsi}|,\epsilon\right)},
$$
where $\delta_\Phi$ is `grand_potential_delta`. For small steps this estimates a maximum
site-fraction change of order $\delta_\Phi$. Each sample and sublattice has its own step size.
Fresh trajectories initialize it from this limit. For a previously initialized trajectory,
$$
\eta_{ns}=\min\left(\eta_{ns}^{\mathrm{stored}},\eta_{ns}^{\mathrm{calc}}\right).
$$
The actual step size, including subsequent reductions, replaces the stored value. Thus, a
larger gradient can reduce the step size, but a smaller gradient cannot increase it. This
retains the natural shrinking of the proposed displacement near a minimum rather than always
trying to move a distance of order $\delta_\Phi$.

The implementation subtracts the largest exponent before exponentiation, floors updated active
weights at $10^{-12}$, and renormalizes each sublattice.

There are two safeguards:

- **Geometric step check:** if a sublattice proposal has
  $d_{ns}=\max_i|y^{\mathrm{trial}}_{nsi}-y_{nsi}|$
  larger than `max_step_factor` times $\delta_\Phi$, its step size is multiplied by
  $\delta_\Phi/d_{ns}$ and the proposal is recomputed once.
- **Energy acceptance:** after combining all sublattice proposals, the complete state is accepted
  only if its grand potential is finite and no greater than that of its previous accepted state.
  A rejected sample restores its previous coordinates and gradient, halves all its sublattice
  step sizes, and constructs a smaller proposal. Other samples are unaffected.

Each proposed state's energy is compared with its previous accepted value, normally during the
next iteration's already-required evaluation. A rejected sample restores its accepted
coordinates and gradient, retaining the halved step size for the next proposal. The last
proposal is also checked before pooling. If rejected, its coordinates are restored and its
physical energy is reevaluated with the outer gradient graph when needed. Consequently, each
trajectory retains its best accepted state rather than discarding an earlier improvement in
favor of an uphill point. Equality is accepted; an energy decrease need not be strict.

`grand_potential_steps` sets the normal iteration budget. On a fresh runtime cache, it is
multiplied by `grand_potential_initial_steps_factor` (default 4). With defaults, the first call
uses 24 iterations and later calls use 6. Without runtime caching, every call starts fresh.
Zero steps gives sampling and pooling without descent.

The best `grand_potential_n_cached_samples` states and their corresponding per-sublattice step
sizes are retained for the next call. Fresh base trajectories initialize their step sizes again;
cached live trajectories start from theirs and apply the same minimum with the newly calculated
limit. Stored step sizes can shrink but do not grow automatically.

### Composition-constrained update

For Gibbs energy calculation, we additionally enforce the target composition. The equations
below use $\boldsymbol{\nu}$ for numerical composition multipliers, distinct from the
thermodynamic chemical potentials in the grand potential.
Denoting the linear constraints as $\mathbf{A} \mathbf{y} - \mathbf{B} = 0$, the $t+1$ step of $\mathbf{y}^{(t+1)}$ in EGD can be determined by finding the stationary point of the Lagrangian:
$$
\begin{align*}
L = & \eta \sum_{is} g_{is}^{(t)} y_{is}^{(t+1)} + \sum_{is} y_{is}^{(t+1)} \log\left(\frac{y_{is}^{(t+1)}}{y_{is}^{(t)}}\right) \\
&+ \sum_s \lambda_s \left(\sum_{i} y_{is}^{(t+1)} - 1\right) + \boldsymbol{\nu}^{\mathsf T} (\mathbf{A} \mathbf{y}^{(t+1)} - \mathbf{B})
\end{align*}
$$
where $\mathbf{g}^{(t)}$ and $\mathbf{y}^{(t)}$ are the gradient and coordinate vector at step $t$, and $\boldsymbol{\nu}$ is a vector of $N-1$ multipliers. $\lambda_s$ is the multiplier for each sublattice. The stationary point is given by:
$$
y_{is}^{(t+1)} = \frac{y_{is}^{(t)} e^{-\eta g_{is}^{(t)} - \sum_a\nu_a A_{a,is}}}{e^{1+\lambda_s}}
$$
The term $e^{1+\lambda_s}$ is the normalizer for each sublattice, and thus $\lambda_s$ can be eliminated to give:
$$
y_{is}^{(t+1)} = \frac{y_{is}^{(t)} e^{-\eta g_{is}^{(t)} - \sum_a\nu_a A_{a,{is}}}}{\sum_{j} y_{js}^{(t)} e^{-\eta g_{js}^{(t)} - \sum_a\nu_a A_{a,js}}}
$$
In the following, we describe the solution to the $N-1$ multipliers $\boldsymbol{\nu}$ that appear due to the composition constraints $\mathbf{A} \mathbf{y}^{(t+1)} - \mathbf{B}=0$. For a constraint indexed by $b$, we write
$$
F_b(\boldsymbol{\nu}) = \sum_{is} A_{b,is} y_{is}^{(t+1)} - B_b = 0
$$
Newton's method can be used to iteratively solve the nonlinear equations. Using $\boldsymbol{\nu}'$ to denote the current value of $\boldsymbol{\nu}$, we find:
$$
F_b(\boldsymbol{\nu}') + \sum_{a} \frac{\partial F_b(\boldsymbol{\nu}')}{\partial \nu_{a}} \Delta \nu_{a} = 0
$$
leading to
$$
\mathbf{F}(\boldsymbol{\nu}') + \mathbf{J} (\boldsymbol{\nu}') \Delta \boldsymbol{\nu} = 0
$$
where $\mathbf{J}$ is the Jacobian with matrix elements $\mathbf{J}_{ab} = \partial F_a / \partial \nu_b$. The Newton update is obtained by solving $\mathbf{J}\Delta\boldsymbol{\nu}=-\mathbf{F}$, without explicitly forming an inverse.
The Jacobian matrix elements are given by:
$$
\begin{aligned}
\frac{\partial F_b}{\partial \nu_a} &= \sum_{is} A_{b,is} \frac{\partial y_{is}^{(t+1)}}{\partial \nu_a}, \\
\frac{\partial y_{is}^{(t+1)}}{\partial \nu_a} &= y_{is}^{(t+1)} \left( \sum_j A_{a,js} y^{(t+1)}_{js} - A_{a,is}\right).
\end{aligned}
$$
Here $\mathbf{y}^{(t+1)}$ is a function of the current $\boldsymbol{\nu}'$. Equivalently, the
Jacobian is a sum of negative covariance matrices over sublattices:
$$
J_{ab}=\sum_s\left[
\left(\sum_i y_{is}A_{a,is}\right)\left(\sum_i y_{is}A_{b,is}\right)
-\sum_i y_{is}A_{a,is}A_{b,is}\right].
$$

### Gibbs step sizes, feasibility, and energy acceptance

The constrained solver differentiates an auxiliary objective where the first term is the Gibbs energy to be optimized and the second term is the penalty of composition deviation.
$$
f_G(\mathbf{y})=G_m(\mathbf{y})
+\kappa\sum_i\left[x_i(\mathbf{y})-\mathbb{X}_i\right]^2.
$$
The composition penalty is included when composition multipliers are needed.
With `composition_penalty_weight=None`, $\kappa=100\max(|RT|,1\,\mathrm{J/mol})$; an explicit value
overrides it. This helps control drift but does not replace the linear constraints. Final Gibbs
energies are evaluated without this auxiliary penalty.

Like grand-potential EGD, Gibbs EGD recalculates a gradient-based limit on every iteration.
However, each Gibbs sample uses one step size shared by all its sublattices, consistent with
the coupled composition-constrained KL update above. The limit uses the largest
centered-gradient scale across those sublattices:
$$
\eta_n^{\mathrm{calc}}=\frac{\delta_G}
{\max\left(\max_{s,i}y_{nsi}|g_{nsi}-\bar g_{ns}|,\epsilon\right)}.
$$
Here $\delta_G$ is `gibbs_energy_delta`, and $\mathbf g=\nabla_{\mathbf y}f_G$ includes the
auxiliary penalty gradient. Fresh trajectories initialize from $\eta_n^{\mathrm{calc}}$;
previously initialized trajectories use
$$
\eta_n=\min\left(\eta_n^{\mathrm{stored}},\eta_n^{\mathrm{calc}}\right).
$$
The old composition-level `gibbs_eta_factor` is no longer used. Each trajectory instead retains
its actual reduced step size. The step size is further reduced so that
$\max_{s,i}|\eta_ng_{nsi}|$ does not exceed `gibbs_energy_max_logit_step` (default 3).
This cap limits the gradient-driven change in proposal logits, not the later dual correction.

For each proposed primal step, the implementation solves for the composition multipliers using
the logits
$$
b_{nsi}=\log\max(y_{nsi},\epsilon)-\eta_ng_{nsi},\qquad
y_{nsi}(\boldsymbol{\nu}_n)
=\operatorname{softmax}_s\left(b_{nsi}-\sum_a\nu_{na}A_{a,is}\right).
$$
The safeguards are:

1. **Dual Newton solve.** Start from zero multipliers on the first EGD step, then warm-start
   from the multipliers of the previous accepted step within this calculation. Solve
   $(\mathbf{J}-\lambda_{\mathrm{damp}}\mathbf{I})\Delta\boldsymbol{\nu}=-\mathbf{F}$,
   with a least-squares fallback if the linear solve fails. Clamp each multiplier increment to
   `max_dual_step` (default 2). Stop when all sample residual norms satisfy `constraint_tol`
   (default $10^{-6}$), or after `newton_steps` iterations (default 20).
2. **Dual backtracking.** Halve each sample's Newton step until its residual norm decreases or
   already meets the tolerance, up to `dual_backtracking_steps` trials (default 10). If no trial
   is accepted, retain its old multipliers.
3. **Primal backtracking.** If a proposed state still violates the composition tolerance, retry
   from the previous state with a halved primal step. Freeze samples already accepted while
   retrying the others. There are at most `primal_backtracking_steps` halvings (default 6).
   Each sample retains the step size of its first feasible trial. Samples that never satisfy
   the tolerance keep their previous coordinates and multipliers, but retain half the last
   failed trial's step size so the next iteration does not repeat that trial.
4. **Energy acceptance.** A feasible proposal is accepted only if its physical Gibbs energy is
   finite and no greater than its previous accepted energy. The auxiliary composition penalty
   is not part of this comparison. If rejected, restore the accepted coordinates, gradient,
   and dual warm-start state, and halve the actual step size used for that proposal.

The feasibility tests use the Euclidean norm of the linear residual
$\mathbf{A}\mathbf{y}-\mathbf{B}$. Energy acceptance is a separate test, so an update must be
both feasible and non-increasing in physical energy. As for grand potential, the energy test
normally reuses the next iteration's evaluation rather than introducing an additional energy
line-search loop. The final proposal is checked too, with any restored states reevaluated for
the outer loss. The private solver returns these final energy values so pooling does not
evaluate them again unnecessarily.

For an active unary system there are no composition multipliers, but any remaining
vacancy-related or other internal freedom is still optimized under sublattice normalization
and the same energy-acceptance rule. Dual Newton backtracking reduces multiplier increments;
primal feasibility backtracking and energy rejection reduce `eta`. The existing Newton damping,
multiplier-increment cap, and primal logit cap remain separate safeguards.

`gibbs_energy_steps` sets the normal iteration budget. On the first call with a fresh Gibbs base
cache, `gibbs_energy_initial_steps_factor` multiplies this budget (default 4). Defaults therefore
give 24 iterations initially and 6 subsequently. Without runtime caching, each call starts
fresh; zero steps returns the sampled states and their energies without descent. The direct
Gibbs evaluations for fixed compounds and single-sublattice solutions without vacancies are
unaffected by this multiplier.

The best `gibbs_energy_n_cached_samples` accepted states and their corresponding step sizes are
retained. Gibbs step sizes, like grand-potential step sizes, can only decrease along a retained
trajectory. Fresh base trajectories initialize their own limits on each call; there is no
shared safety factor or automatic step-size recovery. Composition multipliers remain warm
starts within a calculation only and are not cached between separate energy evaluations.

### Gradients for the outer optimization

Sampling and the EGD trajectories are detached from the thermodynamic-parameter optimization
graph. PyTorch autograd is enabled locally to obtain gradients with respect to the sampled
coordinates, including when a caller uses `torch.no_grad()`. The final energies are recomputed
at the detached optimized coordinates, allowing gradients to flow to thermodynamic parameters
and, for grand potential, the supplied chemical potentials, but not through the solver path.
This is an envelope-theorem approximation whose accuracy depends on the quality of the inner
minimization; finite iteration budgets do not guarantee the global minimum.

## Loss function

Finally, both solvers pool the physical energies of their best accepted candidate states;
Gibbs candidates also satisfy the imposed composition constraints. With `use_softmin=True`,
the candidate values are pooled using
$$
F_{\mathrm{pooled}}(\mathbb{W}) = -\tau \log \sum_j \exp \left[-\frac{F (\mathbf{y}_j, \mathbb{W})}{\tau}\right]
$$
where $F$ is either $G_m(\mathbf{y}, \mathbb{W})$ or $\Phi_m(\mathbf{y}, \boldsymbol{\mu}, \mathbb{W})$.
For a fixed set of candidate coordinates, softmin includes all degenerate states rather than
selecting one arbitrarily. Setting `use_softmin=False` instead uses the hard minimum. When
`softmin_tau=None`, the implementation selects $\tau=(1\,\mathrm{J/mol})/\log n$ for $n>1$,
and uses $\tau=1\,\mathrm{J/mol}$ when $n=1$. For candidate energies $F_j$,
$$
\min_j F_j-\tau\log n\leq-\tau\log\sum_j e^{-F_j/\tau}\leq\min_j F_j.
$$
Thus, the automatic temperature bounds the pooling error by $1\,\mathrm{J/mol}$ relative to
the minimum of the candidate set. It does not bound the error relative to the true continuous
global minimum, which can still be missed by sampling or incomplete descent. The pooled values
are then inserted into the phase-equilibrium loss.
