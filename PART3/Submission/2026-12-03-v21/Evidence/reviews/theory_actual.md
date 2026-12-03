# Independent audit of the actual v21 mathematical claims

**Model ID:** unknown

Date: 2026-12-03. Review type: independent delegated proof audit, with a limited computation-contract audit. The reviewer did not edit canonical TeX or code. The only authored project artifact is this report.

## Scoped verdict

**Passed for the mathematical statements in the twelve source files pinned below, under their stated hypotheses.** No major mathematical error was found. This includes the new gap-dependent explicit step, its stopping bound, the Poisson scalar inequality and parameters, the warm-restart accounting, and the exact/inexact stopping engines. English and Russian mathematical statements agree in the reviewed sections.

One local omission identified during review was corrected by the author before the final pin: the value-dependent reduction now explicitly requires known nonnegative `H_0,H_1`. That sign condition is necessary for substituting the gap upper bound.

This verdict covers the actual mathematical arguments, not a whole-manuscript referee report, novelty assessment, bibliography verification, rendered-page inspection, or the attribution of the displayed comparison rule to an external paper. External papers were not opened for this audit. The normal-gradient separation is verified for the rule explicitly displayed in the manuscript; its bibliographic identification remains outside this scope.

## Claim card and dependency graph

The principal objects are a nonempty compact convex Euclidean set `Q`, diameter at most `D>0`, a function `f` that is `C^2` on a neighborhood of `Q`, and exact objective/LMO queries. Convexity, or the stated fixed-global-minimizer quasar inequality with known `0<gamma<=1`, supplies the certificate. No minimizer or minimum value is an algorithm input. A valid retained historical lower bound is permitted.

The dependencies are:

1. Gradient-dependent spectral Hessian bound -> uniform positive analysis bound `K_Q` by segment integration and Gronwall.
2. Convexity/quasar inequality -> `f-G/gamma <= min_Q f` -> retained lower bound and certified error.
3. Uniform `K_Q` -> termination of quadratic backtracking -> objective decrease and a uniform accepted-curvature threshold after the initial halving period.
4. Monotonic objective/retained lower bound -> phase budgets -> finite update bound. Multiplicative curvature changes telescope to the objective-query bound.
5. Certified gradient error plus exact LMO -> upper gap `B` and directional decrease `a`. Stopping before refinement plus a carried error envelope gives the refinement bound and preserves the phase proof.
6. RSI plus spectral Taylor bound -> quasar certificate. Positive known clipping scale -> exact oracle recovery.
7. Epigraph geometry -> exact bounded penalized equivalence and LMO. Poisson scalar inequality -> the displayed gradient-dependent and gap-dependent curvature parameters.
8. Additional gap-dependent Hessian hypothesis -> a segment-gap Gronwall bound -> logarithmic explicit step and descent -> phase bound.
9. Normal-direction invariance -> identical backtracking executions; the explicitly displayed fixed-parameter rule has a separately derived displacement bound.

The mathematical leaves above were checked directly. Gronwall and elementary Taylor/integral inequalities are the only general analytic tools required. No numerical experiment is load-bearing for the universal conclusions.

## Obligation matrix

| Obligation | Result | Decisive check |
|---|---|---|
| Uniform Hessian conversion | Passed | Integrate along a feasible segment of length at most `D`; zero bound is explicitly enlarged for the subsequent analysis. |
| Exact certificate and terminal accuracy | Passed | Every retained term, including a valid historical bound, is at most the constrained minimum. |
| Backtracking termination and update bound | Passed | Every trial `M>=K_Q` passes; accepted `M>2K_Q` must be the first trial and halves its predecessor. |
| Objective, gradient and LMO counts | Passed | Cached accepted values avoid duplicate objective calls; trial counts telescope exactly. |
| Warm-restart accounting | Passed | It uses observed retained bounds and inherited curvature; prior paid work is added explicitly. No gap monotonicity from objective reduction is claimed. |
| Inexact-gradient oracle and refinement order | Passed | Requested `delta=eta/D` is well typed; stopping precedes refinement; scheduled envelopes are carried rather than replaced by actual error. |
| Inexact update/refinement/query counts | Passed | `a>=kappa B>=kappa gamma(f-ell)` after accuracy acceptance; every halving requires `eta>theta gamma epsilon/(1+theta)`. |
| RSI and strong-quasar implications | Passed | Spectral Taylor expansion gives the displayed factor; `mu>0` and `mu>=0`, respectively, are explicit. |
| Clipping conclusions | Passed | Known positive scale can be undone; the manuscript's affine counterexample verifies unsafe uncorrected stopping. |
| Lift equivalence, diameter and LMO | Passed | Positive penalty minimizes `t` at `||x||_1`; vertex geometry gives diameter `2R`; nonconvex certificate non-transfer is stated and witnessed. |
| Poisson scalar inequality and constants | Passed | Verified for all real scalar predictors and all nonnegative responses; details below. |
| Value-dependent-to-gap-dependent reduction | Passed | Correct after explicit nonnegative parameter condition; constrained/unconstrained minimum offset is distinguished. |
| Gap-dependent descent and count | Passed | Segment-gap Gronwall, integrated exponential remainder, logarithmic-step bound, and phase constants all check. |
| Normal-gradient invariance and separation | Passed | Tangential objective evaluations are independent of the normal coefficient; fixed-rule displacement is at most `e^a/(e A)` per update. |
| Numerical checker claims | Passed within tested scope | Seven unit-test methods pass; saved checker hash matches current source; fourteen declared cases match the iterator. |
| External source claims and originality | Not addressed | Requires the separate source/literature audit. |

## Decisive mathematical calculations

### Main engines and counts

For `E=f-ell`, every nonterminal exact point has `G>=gamma E>0`. Once accepted curvature is at most `2K_Q`, a phase `b/2<E<=b` decreases the objective per update by at least

`min{gamma b/4, gamma^2 b^2/(16 K_Q D^2)}`.

All objective decreases beginning in that phase sum to at most the true error on phase entry, hence to at most `b`. This remains valid for the last update leaving the phase. Summing phase budgets gives exactly the manuscript's constants `4` and `32`. The argument does not use convexity beyond the certificate.

For inexact queries, maximizing the error inner product over `x-v`, whose norm is at most `D`, gives `G<=h+eta`; using the returned `s` gives true directional decrease at least `h-eta`. At an accepted nonterminal accuracy check, `a>=kappa B>=kappa gamma E`. Thus the phase constants acquire the stated powers of `kappa`. At every halving, failed stopping and relative accuracy imply

`gamma epsilon < h+eta < (1+theta)eta/theta`.

The carried envelope therefore bounds the total number of halvings, including terminal-point refinements.

If update `k` rejects `q_k` trials, `M_k=2^(q_k-1)M_(k-1)`. Hence total trial evaluations equal `2N+log_2(M_(N-1)/M_init)`. The accepted-curvature recurrence gives the stated objective bound after adding the initial query. Same-point accuracy refinements do not evaluate the objective. Initial stopping, zero true gap, and terminal-point refinement cases are consistent with all counts.

### New gap-dependent explicit step

Along `z_t=x+t(s-x)`, the LMO property gives

`G(z_t) <= (1-t)G(x)+Dr integral_0^t(A_0+A_1G(z_u))du`.

Dropping the nonpositive `-tG(x)` term permits Gronwall and proves the displayed exponential Hessian bound. For `A_1>0`, write `c=A_0+A_1G`, `beta=A_1Dr`, `v=beta alpha`, and `z=A_1DG/(cr)`. The Taylor remainder is at most

`c/(A_1^2 D^2) (exp(v)-1-v)`.

The chosen step ensures `v<=log(1+z)`. The elementary inequality

`exp(v)-1-v <= v(exp(v)-1)/2 <= vz/2`

holds for all `v>=0`: for `Phi(v)=v(exp(v)-1)-2(exp(v)-1-v)`, one has `Phi(0)=Phi'(0)=0` and `Phi''(v)=v exp(v)>=0`. Substitution reduces the remainder to at most `alpha G/2`, with the manuscript's factors of `D` and `r` cancelling correctly.

For the step lower bound, `w=r/D<=1` and `v_0=A_1G/c<=1` give

`log(1+v_0/w)>=log(1+v_0)>=v_0 log(2)>=w v_0 log(2)`.

Thus `alpha>=min{1,(log 2)G/(cD^2)}`. The phase budget consequently has the stated constant term and `A_0/b` term; summation gives the displayed update bound. The `A_1=0<A_0` quadratic case and the affine full-step case are correct. The manuscript explicitly avoids transferring the affine one-step assertion to positive-curvature backtracking.

With nonnegative `H_0,H_1`, the new value-dependent reduction follows from `f-f*_Q<=G/gamma`. If the available minimum is instead a smaller value `f*_un`, the required intercept becomes `H_0+H_1(f*_Q-f*_un)`, so the text's offset warning is correct.

### Poisson scalar inequality

Let `psi(u)=1+(u-1)exp(u)`. For `u>=0`, `psi(0)=0` and `psi'(u)=u exp(u)>=u`, so `psi(u)>=u^2/2`. For `u<0`, `psi(u)>=0`: it decreases to zero as `u` increases to zero. Therefore

`psi(u)+y^2/2-uy>=0` for every real `u` and every `y>=0`,

because minimizing the last two terms over nonnegative `y` gives `-u^2/2` when `u>=0` and zero otherwise. Rearrangement is precisely the claimed scalar inequality.

Summing it gives `||H_f||<=C+B_A^2<grad f,x>`, with no cancellation problem: this entire right-hand side is at least the preceding positive exponential sum. The Euclidean bound `||x||<=||x||_1<=R` yields `L_1=R B_A^2`. PSD Hessian ordering gives the sharper uniform `exp(B_A R)||A||_2^2/m`. For the lift, `G_F>=<grad F,(x,t)>=<grad f,x>` because the origin is feasible and `tau t>=0`; this proves `A_0=C,A_1=B_A^2` for the separate gap model.

### Regularity, lift, and normal-gradient endpoints

RSI and spectral Taylor expansion give `f-f* <= <g,x-x*>+K_Q||x-x*||^2/2 <= (1+K_Q/(2mu))<g,x-x*>`. The nonconvex integral example satisfies RSI since `x exp(-2x^2)>=exp(-2)x^2` on `[0,1]`; its Hessian magnitude is at most four. The local/directional regularity caveat does not claim that a cited local condition automatically gives the global hypothesis. An invariant-region interpretation must still contain every point where the certificate is used and retain the same fixed global minimizer.

The lift's penalty equivalence is restricted correctly to the bounded problem, and unrestricted equivalence requires a minimizer of the penalized problem inside the radius. The explicit nonconvex counterexample is valid: the original quasar ratio is `2u/(exp(u)-1)`, decreasing on `[0,9]`, whereas the lifted origin has zero FW gap and is not globally optimal.

For normal-gradient separation, the displayed fixed rule moves the first coordinate by `min{x+1, exp(x)/(e(1+sqrt(exp(2x)+A^2)))}`, hence by at most `exp(a)/(eA)`. Every point with first coordinate nonnegative has true error at least `1-exp(-1)>epsilon`; moving at least distance `a` therefore implies the stated ceiling lower bound. Backtracking independence uses common tie-breaking and the ordinary initial retained bound. A warm-start version would also require common retained information across the compared executions.

## Computation contract, execution, and limits

`assertion_tested`: finite binary64 runs of a one-dimensional implementation satisfy certificate invariants, monotone objective/lower-bound traces, returned accuracy, the theorem's conservative count bounds, and the exact identity `gradient=LMO=N+R+1`. The declared case iterator contains twelve exponential settings (`start` in `{-1,.7}`, `eta0` in `{None,.3,1}`, initial curvature in `{1,100000}`) plus two RSI settings (`eta0` in `{None,1}`). All use tolerance `1e-6` and the default `theta=.25`. Additional unit-test methods check warm-restart accounting, clipping, lift non-transfer, the zero-intercept distinction, and affine partial backtracking.

Read-only command executed from the v21 release directory:

```text
python -B -m unittest discover -s Code -p check_extensions.py -v
```

Observed result: exit zero, seven tests passed, reported test runtime 0.001 seconds, Python 3.13.5. `-B` prevented bytecode artifacts. The standalone script entry point was not rerun and the existing JSON was not overwritten. The release tree was untracked at review time (`git status --short` reported the v21 directory as untracked). No new full v2 computation manifest was created, since this audit owns only this Markdown report; this limits archival execution metadata, not the direct proof checks.

The existing `Evidence/extensions_checks.json` records seven passed tests and fourteen cases, and its `source_sha256` matches the reviewed checker. Its statement that the minimum is not supplied to `solve()` is correct; optimal values are supplied only to the posthoc auditor. Approximate queries are simulated by computing an exact derivative and adding a deterministic error equal to the requested tolerance. Counts measure abstract query calls, not the computational cost of obtaining a genuinely approximate backend response.

Implementation scope caveats:

- `solve()` exposes `theta`, but `audit()` hardcodes `kappa=.6` and the refinement constants for `theta=.25`. The present test calls are consistent; the auditor must be generalized before it is used for other values of `theta`.
- The tests cover one-dimensional oracles and a single deterministic positive error orientation; they do not exhaust arbitrary certified errors or higher-dimensional LMOs.
- The posthoc certificate comparisons allow absolute slack `1e-12`. They are binary64 checks, not interval-arithmetic certificates or guarantees of arbitrary-precision stopping.
- `updates_cap=100000` limits accepted updates. It is not a machine-arithmetic proof against underflow, overflow, or indefinite refinement for arbitrary user data.
- This checker does not exercise the new logarithmic gap step or the Poisson inequality. Those claims were checked analytically above; no finite numerical result is represented as their proof.

Execution verdict: passed for the narrow command. Implementation confidence: good for the stated finite contract and default parameters. Mathematical conclusion: the tested examples support consistency, while the universal results rely on the direct arguments audited above.

## Remaining obligations and cheapest next check

There is no unresolved mathematical gap in the reviewed claims requiring a theorem repair. Before release, retain the explicit hypotheses and scope restrictions already present. The separate source audit should confirm the displayed fixed-rule attribution and all descriptions of external work. If the checker is extended to additional `theta` values, parameterize its posthoc constants first. Neither a larger experiment sweep nor a new test is needed to establish the scalar or step inequalities already proved analytically.

## Revision pins

All paths below are relative to `PART3/Submission/2026-12-03-v21`. Hashes are SHA-256. The final hashes were checked after the author's local addition of the nonnegative value-smoothness parameters and the source-scope caveat. This report does not apply automatically to later edits.

| File | SHA-256 |
|---|---|
| `Paper/model.tex` | `858335b36419ff048620a7f36ad277332d0138515db371419162982a643832d4` |
| `Paper/stopping.tex` | `7b9889358d40304b2725f66f06ee05e99f39c2ef1ceed3113f42ebd8caa84c88` |
| `Paper/extensions.tex` | `7af687e0de0255b05d297957d6d86a7c3b10b5a410625b348a2e0d2892990426` |
| `Paper/l1.tex` | `2c2ba092f2ad0d17a40307eb59966fed5bd3b360566f029d1e56c5d4ed3f7e45` |
| `Paper/gap_extension.tex` | `fb943dad28df49062c11d4753551484ff2e56f63c9f0d1797725395c84198c67` |
| `Paper/normal_gradient.tex` | `9d0c1683ce281a88cfa61734d504e66732d3eba8bf69e001c04eb87a538805a8` |
| `Paper/ru/model.tex` | `51c77b2362360ac54b946209a987e1cccbd87d219fd66dab21230780512f5c3d` |
| `Paper/ru/stopping.tex` | `80a1342b3cab062a18af8133c7b9b70be4963be73362bcdbd1bd07d0bd5a674e` |
| `Paper/ru/extensions.tex` | `3f70d52c0616924e50f69eeea4c7e03706ae0851079f38787efe11bd159b6616` |
| `Paper/ru/l1.tex` | `6d0173fe970d8b4dc143e3f6bd662226aa3e4c2e442b7d742aea2c79fd2200d1` |
| `Paper/ru/gap_extension.tex` | `2e1e598ba84d88f9b3717b2de9920df985a7d88c932629292b051e57cb3c266d` |
| `Paper/ru/normal_gradient.tex` | `5460a9f7e2962067cfa0e2c5e1772e7a68d6b80be05339b860c1b3046f849a62` |
| `Code/check_extensions.py` | `a0d89843e1a07c7b0a433a72aec35f26abfca8a7c4e34caa9476a34c54ded6d4` |
| `Evidence/extensions_checks.json` | `69b74af16dc49245c8c8f1486a37438a68ea5f1f9a1c60e555ba68ab5d52486c` |

## Final integration addendum, 2026-12-03

**Model ID:** unknown

**Final status: passed within the original mathematical scope.** The original table above is retained as a historical pin of the first review; the final pins in this addendum supersede it where files changed. No theorem repair is required after the final editorial and layout integration.

The reviewer directly reinspected the English and Russian stopping/lift sections and the changed Russian model/normal-gradient prose. The new `gathered` environment only separates the existing accepted-curvature recurrence and descent estimate into two lines. The `texorpdfstring` wrapper only changes the section heading's PDF-string representation. The Russian changes to the description of the accumulated bound, LMO solution, and assertion references preserve the hypotheses, algorithms, quantifiers, and conclusions. The unchanged hashes of the remaining theorem files preserve the original audit coverage.

The final `Evidence/editorial/checks.json` was read as supporting evidence rather than a proof. Its recorded final hashes match all twelve Russian files it lists; every listed entry reports unchanged mathematical content after layout normalization and unchanged references. The directly inspected final theorem surfaces are consistent with that record. No new mathematical conclusion is inferred from a scanner score or a successful PDF build. The reported two twelve-page, warning-free PDF builds were supplied by the integrator and were not independently rerun in this addendum.

The new reporting code was inspected statically. Its `main()` was not executed because it writes manuscript and figure files. A separate read-only Python check recomputed the relevant aggregation and formatting from the saved inputs, with these results:

- The saved summary contains exactly the complete `24 problems x 2 starts x 8 methods` Cartesian product, with 384 unique method records.
- There are 320 converged records and 64 budget-limited records. All eight methods retain 48 records each.
- Exactly six distinct `(problem,start)` configurations are initially solved; every one appears for all eight methods, giving 48 initially solved method records. These remain in the medians.
- Every reported median of updates, objective calls, gradient calls, LMO calls, and seconds equals the independent median of the corresponding 48 saved summary rows. Reconstructing the table formatting gives a byte-equivalent text table in both languages.
- Per-method convergence counts agree with the prose: Gap-log 38, Global-L 37, Open-loop 48, Armijo 45, Backtracking 45, Norm-based 23, Line bisection 48, and AC-FW 36. They sum to 320.
- The 384 saved audit records all report passing and checked actual invocations. Their recorded point counts sum to 1,972,624. This addendum recounts those records; it does not independently replay or reread every state of the large trace.
- The reporting record's generator hash matches `Code/report_results.py`, and all four recorded input hashes match the final saved aggregate, summary, references, and audit files. It reports zero scientific solver calls. The maximum reference width is approximately `2.1255635e-7`, and nine of the 24 reference records have the recorded active-boundary flag, agreeing with the generated prose.

The empirical text limits its conclusions to the finite collection and explicitly includes failures, initially solved cases, machine-dependent timing, and diagnostic reference intervals. That scope is satisfactory. As before, floating-point reference gaps are diagnostics rather than rigorous interval enclosures, and saved audit success does not replace the analytical global smoothness proof.

Only this Markdown audit file was modified during the final check. No scientific solver, report generator, experiment file, or proof file was changed or rerun. The earlier checker hash is unchanged, so the existing seven-test execution result remains attached to the same checker source.

Final SHA-256 pins, relative to `PART3/Submission/2026-12-03-v21`:

| File | Final SHA-256 |
|---|---|
| `Paper/model.tex` | `858335b36419ff048620a7f36ad277332d0138515db371419162982a643832d4` |
| `Paper/stopping.tex` | `d83f1b082b1263192661ef63f8501b9084c5e09c0bcfdf82970df2c9f81af590` |
| `Paper/extensions.tex` | `7af687e0de0255b05d297957d6d86a7c3b10b5a410625b348a2e0d2892990426` |
| `Paper/l1.tex` | `39e68752995be45d34f1c03227e276e2c66f65f64fca7f18eec413d3c81a60bb` |
| `Paper/gap_extension.tex` | `fb943dad28df49062c11d4753551484ff2e56f63c9f0d1797725395c84198c67` |
| `Paper/normal_gradient.tex` | `9d0c1683ce281a88cfa61734d504e66732d3eba8bf69e001c04eb87a538805a8` |
| `Paper/ru/model.tex` | `f96a780e5bc48d5d7c53bdcf59227280a8d9c4ccc348db50a95e0eb1cca9ba93` |
| `Paper/ru/stopping.tex` | `ed92f15294b7f7c72136b9b380f737f09c4ed60b1cc681e95719e398a33c4866` |
| `Paper/ru/extensions.tex` | `3f70d52c0616924e50f69eeea4c7e03706ae0851079f38787efe11bd159b6616` |
| `Paper/ru/l1.tex` | `89326e6a6992fdce8d71ae92f5200e5e08f4451fcff79ea0f3a27d7ab9c7cb25` |
| `Paper/ru/gap_extension.tex` | `2e1e598ba84d88f9b3717b2de9920df985a7d88c932629292b051e57cb3c266d` |
| `Paper/ru/normal_gradient.tex` | `ad601ec969fdd6a489ae2885be009c1fcc05a8247a3f747bda65559a21d55a6f` |
| `Code/check_extensions.py` | `a0d89843e1a07c7b0a433a72aec35f26abfca8a7c4e34caa9476a34c54ded6d4` |
| `Code/report_results.py` | `f719c559921b4baf363111e7b64f5326972631f7ce7bdb83b120ea3426aa9993` |
| `Evidence/editorial/checks.json` | `692c9d42205decfbf2383397cfd8bddb96bf05a17c239b2d63a7c582b3f3f094` |
| `Evidence/report_generation.json` | `229eb7ff482d10e48fda0298260543760a29d8057a3f37052a5f63d93d46613f` |
| `Paper/l1_results.tex` | `489aa39645c2e76df4bed4dddac042ca9c06b2c947500fd2254128c8507de72c` |
| `Paper/ru/l1_results.tex` | `8aeef3923f060fd92a52a5f68cc92d8671b2d060295d6e317a3f16c5a2617441` |
| `Paper/l1_table.tex` | `4b396ebc26581e2675091131d529fbdf26f2c4af4e7ad78b3bf3c1ca4641151e` |
| `Paper/ru/l1_table.tex` | `4b396ebc26581e2675091131d529fbdf26f2c4af4e7ad78b3bf3c1ca4641151e` |
| `Paper/experiments.tex` | `43bbbd628015a7deb8cdf549a77d61b3ce8925d261730d61dd5c1c986accc12a` |
| `Paper/ru/experiments.tex` | `d6450482e6103b9b413f3568025220ac05be6bcfdde3c41ee89642a17a24deb7` |
