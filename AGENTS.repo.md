<!-- sciml-agents-repo v0.2.1 sha256:573c98fdf2d6 generated, do not edit; see AGENTS.md -->
_Rules for this repository alone, generated from what maintainers said in reviews of agent work here and from this repository's earlier `AGENTS.md`. The whole file is replaced at each update, so do not edit it: to change it, open an issue in this repository._

# ModelOrderReduction development

- High-level `deim` and `pod` must preserve array-valued reduced dynamics and array-valued
  field reconstruction. Keep full-grid reconstruction coefficients in array parameters;
  scalar reconstruction equations make the generated graph grow with the grid.
- `pod` prefers Galerkin projection of source field/array equations
  (`V' * f(V*ŷ)` with `V` and `V'` as array parameters) so the generated residual stays
  grid-independent. The scalarized fallback projects every nonlinear residual row and
  therefore scales online with the full-order dimension; use `deim` when hyper-reduction
  is required.
- Compilation complexity claims apply at fixed reduced dimensions, field count, count of
  distinct symbolic forcing expressions, and nonlinear stencil size. Offline reduction, problem construction, reconstruction
  storage, and field evaluation can still scale with the full-order dimension.
- Validate changes with `GROUP=Core julia --project -e 'using Pkg; Pkg.test()'` and
  `GROUP=QA julia --project -e 'using Pkg; Pkg.test()'`. Build documentation with
  `julia --project=docs docs/make.jl` when changing public behavior or examples.
- Array-form regression coverage must check both generated graph size across grids
  and numerical dynamics/reconstruction. Equation counts alone do not establish
  numerical correctness or constant compilation cost.
- Term separation goes through `Symbolics.semilinear_form`. Only linear terms with numeric
  coefficients are projected exactly; every other state-dependent term, including linear
  terms with parameter or time-dependent coefficients, is DEIM-sampled. Keep it that way
  unless an affine parameter decomposition is implemented, because symbolic coefficients in
  the projected matrix make the reduced graph grow with the grid.
- Source systems must list scalar unknowns (scalarized array elements or `mtkcompile`
  output). A `System` built without explicit unknowns collects both an array variable and
  its indexed elements, which no problem constructor accepts either.
- Both `DAEProblem(rom, nothing; build_initializeprob = false)` and
  `ODEProblem(mtkcompile(rom), nothing; build_initializeprob = false)` are supported
  and tested. Reconstruct fields with `SymbolicIndexingInterface.observed`; the `sol[field]`
  convenience path hits https://github.com/SciML/ModelingToolkit.jl/issues/5072.
- The reduced equation is array linear algebra: projected matrices, the stencil rows of the
  state basis, and the reconstruction coefficients are array parameters, and only the
  DEIM-sampled nonlinear terms are scalar expressions. Numeric matrices embedded as literals
  in a sum of array terms break `mtkcompile` (SymbolicUtils sorts them with `isless`), so
  keep them as parameters.
- Generated symbol names must stay deterministic. `gensym` gives every reduced model fresh
  names, so equivalent models never share generated code and each one recompiles. Names are
  built from a fixed base plus `ModelOrderReduction.GENERATED_SUFFIX`, which contains `ˍ`
  (U+02CD, the modifier letter ModelingToolkit uses for names like `xˍt`) so it cannot
  collide with a name a user typed. Collisions with names inherited from the source system,
  which happens when reducing an already-reduced model, are resolved by appending a counter.
  Closes https://github.com/SciML/ModelOrderReduction.jl/issues/28.
- The reduced system inherits a time span, for both `deim` and `pod`: from `prob.tspan` for
  the problem method, and from `get_tspan(sys)` for the system method. A source without a
  time span must yield a reduced system without one rather than a fabricated interval, and a
  new reduction entry point has to thread `tspan` into `_assemble_reduced_system` the same
  way. This needs the `tspan` field on `ModelingToolkit.System`, added in
  ModelingToolkitBase 1.69.0 and guaranteed only from ModelingToolkit 11.42.0.
  Closes https://github.com/SciML/ModelOrderReduction.jl/issues/29.
