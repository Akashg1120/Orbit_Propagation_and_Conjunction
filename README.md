# Orbit Conjunction Demonstration

This project is a simplified astrodynamics demonstration for:

1. propagating two Low Earth Orbit objects over seven days;
2. finding their time and distance of closest approach;
3. estimating collision probability using fixed position covariance;
4. optimizing an impulsive collision-avoidance maneuver in the RTN frame;
5. comparing maneuver cost, collision probability, and miss distance.

It uses:

- **poliastro** for orbit construction and Cowell propagation;
- **SciPy** for TCA refinement, maneuver optimization, interpolation, and collision-probability integration;
- **Astropy** for time, units, and physical constants;
- **Matplotlib** for plots.

## Scope

The project intentionally demonstrates the workflow without implementing an operational high-fidelity system.

Included:

- two-body propagation;
- optional Earth J2 perturbation;
- classical-element initialization;
- common inertial propagation with poliastro;
- numerical TCA search;
- fixed 3 x 3 position covariance;
- encounter-plane collision probability;
- continuous three-component RTN impulse optimization;
- nonlinear repropagation of each optimized maneuver.

Not included:

- atmospheric drag;
- solar-radiation pressure;
- third-body gravity;
- high-order gravity harmonics;
- explicit frame validation or ECI-to-ECEF transformations;
- covariance propagation;
- maneuver execution uncertainty;
- operational constraints;
- full-catalogue rescreening.

## Installation

Poliastro 0.17 is intended for Python 3.8 to 3.10. Use the existing Python 3.10 environment.

```powershell
conda activate py3.10
cd C:\orbit-conjunction
python -m pip install -r requirements.txt
```

Run:

```powershell
python main.py
```

No package installation, command-line arguments, YAML, or JSON input file is required.

Edit:

- `config.py` for analysis and optimization settings;
- `data/initial_conditions.py` for the two sets of orbital elements.

## Workflow

1. Convert both classical-element sets into poliastro `Orbit` objects.
2. Propagate both objects over the seven-day interval.
3. Build continuous Hermite ephemerides from sampled positions and velocities.
4. Search for the baseline conjunction around the expected conjunction epoch.
5. Refine TCA by minimizing squared relative distance.
6. Estimate baseline collision probability using fixed position covariance.
7. For each configured maneuver lead time:
   - compute finite-difference sensitivity to radial, transverse, and normal impulse components;
   - optimize the RTN impulse using SciPy;
   - apply the optimized impulse;
   - repropagate the protected object;
   - recompute TCA, miss distance, and collision probability.
8. Rank the nonlinear validated maneuvers using the weighted objective.
9. Write CSV and JSON outputs and generate plots.

`main.py` prints `[START]` and `[DONE]` messages as each section runs. Maneuver optimization also prints progress for each lead time.

## Propagation model

The state is numerically propagated as

$$
\frac{d}{dt}
\begin{bmatrix}
\mathbf r \\
\mathbf v
\end{bmatrix}
=
\begin{bmatrix}
\mathbf v \\
\mathbf a(\mathbf r,\mathbf v,t)
\end{bmatrix}.
$$

The demonstration supports:

- central two-body gravity;
- central gravity plus J2.

Select the model in `config.py`:

```python
PROPAGATION = PropagationSettings(include_j2=False)
```

Set `include_j2=True` to add J2.

## Closest approach

The relative state is

$$
\delta\mathbf r(t)=\mathbf r_2(t)-\mathbf r_1(t),
\qquad
\delta\mathbf v(t)=\mathbf v_2(t)-\mathbf v_1(t).
$$

The code minimizes

$$
D^2(t)=\delta\mathbf r(t)^T\delta\mathbf r(t)
$$

inside each coarse-screened local-minimum interval using `scipy.optimize.minimize_scalar`.

The optimized event contains:

- TCA;
- miss distance;
- relative position;
- relative velocity;
- relative speed.

## Covariance and collision probability

### What is considered

The project uses one fixed 3 x 3 inertial position covariance for each object. At every baseline or post-maneuver encounter, it combines them as

$$
P_{rel}=P_1+P_2,
$$

assuming independent orbit-estimation errors.

The relative mean and covariance are projected into the encounter plane normal to relative velocity:

$$
\mathbf z=H\delta\mathbf r,
\qquad
C=HP_{rel}H^T.
$$

Collision probability is the integral of the two-dimensional Gaussian over the combined hard-body circle. The code evaluates the integral deterministically with `scipy.integrate.quad`.

### What is not considered

Covariance is **not propagated** from the initial epoch. The same configured covariance matrices are reused at every evaluated encounter.

The configured matrices must therefore be interpreted as demonstration covariance values that are:

- applicable at the evaluated conjunction;
- expressed in `km²`;
- expressed in the same inertial frame as the states;
- symmetric and positive definite.

The calculation does not include:

- 6 x 6 position-velocity covariance;
- state-transition matrices;
- process noise;
- object cross-correlation;
- maneuver execution uncertainty.

Post-maneuver collision probability is calculated using the new encounter geometry but the same fixed covariance matrices.

## Maneuver optimization

### Decision variables

For each burn lead time, the optimizer chooses a continuous RTN impulse:

$$
\Delta\mathbf v_{RTN}
=
\begin{bmatrix}
\Delta v_R & \Delta v_T & \Delta v_N
\end{bmatrix}^T.
$$

The impulse magnitude is limited by `maximum_delta_v`.

### Objective

The scalar objective is

$$
J =
w_{Pc}\frac{P_c}{P_{c,0}}
+
w_{dv}\frac{\lVert\Delta\mathbf v\rVert}{\Delta v_{max}}
+
w_d\frac{d_{target}}{d_{target}+d_{miss}}.
$$

Minimizing this objective:

- reduces post-maneuver collision probability;
- reduces delta-v;
- increases miss distance.

The weights are configured in `ManeuverSettings`:

```python
collision_probability_weight = 0.65
delta_v_weight = 0.15
miss_distance_weight = 0.20
```

The terms are normalized, so the weights express their relative importance.

### Runtime reduction

Directly repropagating every optimizer trial is slow. The project uses a two-stage demonstration method:

1. At each lead time, apply small positive R, T, and N test impulses.
2. Repropagate those three cases to baseline TCA.
3. Construct finite-difference sensitivity matrices for relative position and velocity.
4. Use `scipy.optimize.differential_evolution` on this cheap local surrogate.
5. Fully repropagate only the optimized result.
6. Recompute the actual post-maneuver TCA, miss distance, and collision probability.

The surrogate result and nonlinear validated result are both written to the maneuver CSV. Their difference indicates the quality of the local approximation.

## Project structure and scripts

### `main.py`

Coordinates the complete workflow. It propagates both objects, computes the baseline event, estimates baseline collision probability, runs maneuver optimization, writes outputs, creates plots, and reports section runtimes.

### `config.py`

Contains all editable settings:

- seven-day analysis interval;
- propagation model and step size;
- conjunction search window;
- maneuver lead times and maximum delta-v;
- optimizer weights and controls;
- fixed covariance and hard-body radius;
- output paths and plot switches.

### `data/initial_conditions.py`

Defines the primary and secondary classical orbital elements and their epochs. It validates elliptic elements and creates poliastro `Orbit` objects.

### `propagation/propagator.py`

Uses poliastro `CowellPropagator` and `EpochsArray` to propagate an orbit over a sampled interval. It returns sampled epochs, inertial positions, and inertial velocities.

### `propagation/dynamics.py`

Creates the selected Cowell force model:

- two-body only; or
- two-body plus J2.

### `propagation/frames.py`

Constructs the local RTN frame and transforms RTN vectors into the inertial frame.

### `conjunction/interpolation.py`

Builds a continuous ephemeris using `scipy.interpolate.CubicHermiteSpline`. Position is the spline value and velocity is its first derivative.

### `conjunction/closest_approach.py`

Screens coarse relative-distance samples, brackets local minima, and refines TCA with bounded scalar minimization.

### `conjunction/collision_metrics.py`

Builds the encounter-plane basis, projects the fixed relative covariance, and integrates the two-dimensional Gaussian over the hard-body circle.

### `maneuvers/impulsive.py`

Transforms a three-component RTN delta-v into inertial coordinates, creates the post-burn poliastro orbit, computes delta-v magnitude, and estimates propellant use with the Tsiolkovsky equation.

### `maneuvers/optimizer.py`

Defines the weighted objective and uses `scipy.optimize.differential_evolution` to optimize the three RTN impulse components on the finite-difference surrogate.

### `maneuvers/evaluate.py`

For each lead time, it:

- builds R/T/N encounter sensitivity matrices;
- runs the continuous optimizer;
- nonlinearly propagates the optimized maneuver;
- finds the new TCA;
- computes post-maneuver miss distance and collision probability;
- calculates the final objective;
- ranks all lead-time candidates.

### `visualization/orbit_plots.py`

Creates the seven-day inertial trajectory plot.

### `visualization/distance_plot.py`

Samples relative distance over seven days and creates the relative-distance plot.

### `visualization/maneuver_plot.py`

Creates the optimized maneuver trade-space figure showing:

- delta-v versus post-maneuver collision probability;
- delta-v versus post-maneuver miss distance.

Each point is labelled by maneuver lead time.

### `report/summary.py`

Writes the CSV and JSON outputs and prints the baseline and recommended maneuver summary.

### `requirements.txt`

Pins package versions compatible with poliastro 0.17 and Python 3.10.

## Generated files

### `output/distance_history.csv`

Contains sampled seven-day relative distance.

| Column | Meaning |
|---|---|
| `epoch_utc` | UTC sample epoch. |
| `relative_distance_km` | Euclidean separation between the objects in kilometres. |

This sampled history is for visualization. Use `summary.json` for the refined TCA and miss distance.

### `output/maneuver_candidates.csv`

Contains one optimized and nonlinearly validated candidate per valid lead time.

| Column | Meaning |
|---|---|
| `burn_epoch_utc` | Maneuver execution epoch. |
| `lead_time_hours` | Time between the burn and baseline TCA. |
| `delta_v_r_m_s` | Optimized radial impulse component. |
| `delta_v_t_m_s` | Optimized transverse/along-track component. |
| `delta_v_n_m_s` | Optimized normal/cross-track component. |
| `delta_v_magnitude_m_s` | Total impulse magnitude. |
| `tca_epoch_utc` | Recomputed post-maneuver TCA. |
| `miss_distance_km` | Nonlinear validated post-maneuver miss distance. |
| `improvement_km` | Increase relative to baseline miss distance. |
| `relative_speed_km_s` | Relative speed at post-maneuver TCA. |
| `collision_probability` | Post-maneuver fixed-covariance collision probability. |
| `objective_value` | Final normalized weighted objective. Lower is better. |
| `propellant_kg` | Estimated propellant used. |
| `meets_target` | Whether the configured miss-distance target is met. |
| `optimizer_success` | SciPy optimizer success flag. |
| `optimizer_function_evaluations` | Number of surrogate objective evaluations. |
| `surrogate_miss_distance_km` | Miss distance predicted by the linearized model. |
| `surrogate_collision_probability` | Collision probability predicted by the surrogate. |
| `optimizer_message` | SciPy termination message. |

The CSV is sorted by final nonlinear objective value, so the first row is the recommended candidate.

### `output/summary.json`

Contains:

- analysis interval;
- model-scope statement;
- baseline TCA, miss distance, relative state, and collision probability;
- candidate count;
- full recommended maneuver details;
- software methods used.

### `output/orbits.png`

Shows both propagated inertial trajectories over seven days.

Axes:

- inertial x in kilometres;
- inertial y in kilometres;
- inertial z in kilometres.

Use it to inspect orbital-plane and trajectory geometry. Apparent line intersections do not indicate simultaneous conjunction because time is not represented by the intersection alone.

### `output/distance_history.png`

Shows sampled relative distance versus UTC time over seven days.

Valleys indicate close approaches. The plot is sampled at `distance_history_step`, so the exact optimized TCA and miss distance must be taken from `summary.json`.

### `output/maneuver_trade.png`

Contains two panels:

1. **Risk versus maneuver cost**: total delta-v on the horizontal axis and post-maneuver collision probability on a logarithmic vertical axis.
2. **Separation versus maneuver cost**: total delta-v on the horizontal axis and post-maneuver miss distance on the vertical axis.

Each point represents the optimized candidate for one burn lead time. The recommended point is determined by the weighted objective, not by any single axis alone.

## Main settings affecting runtime

The dominant runtime is maneuver sensitivity propagation and nonlinear validation.

Reduce runtime by:

- using fewer `burn_lead_times`;
- increasing `maneuver_ephemeris_step`;
- increasing maneuver `coarse_step`;
- reducing `optimizer_max_iterations`;
- reducing `optimizer_population_multiplier`.

Increasing those step sizes or reducing optimizer effort also reduces numerical fidelity.
