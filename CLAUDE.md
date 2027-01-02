# LeetGPU Challenge Creation Guide

## Directory Structure

```
challenges/<difficulty>/<number>_<name>/
├── challenge.html        # Problem description
├── challenge.py          # Reference impl, test cases, metadata
└── starter/              # One per framework
    ├── starter.cu
    ├── starter.cute.py
    ├── starter.jax.py
    ├── starter.mojo
    ├── starter.pytorch.py
    └── starter.triton.py
```

- **Naming**: `<number>_<challenge_name>` — sequential integer, lowercase with underscores
- **Linting & contribution process**: See [CONTRIBUTING.md](CONTRIBUTING.md)

## Difficulty Levels

| Level | Parameters | Concepts | Examples |
|-------|-----------|----------|----------|
| Easy | 1-2 in + output | Single concept, basic parallelization | Vector add, transpose, element-wise ops |
| Medium | 2-4 in/out | Memory hierarchies, reductions, tiling | Tiled matmul, 2D convolution |
| Hard | Multiple with complex relationships | Warp ops, cooperative groups, heavy perf | GPU sorting, graph algorithms |

## challenge.py

Must inherit from `ChallengeBase` and follow Black formatting (line length 100).

**Reference files to read for patterns:**
- Base class: `challenges/core/challenge_base.py`
- Simple example: `challenges/easy/1_vector_add/challenge.py`
- Matrix example: `challenges/easy/3_matrix_transpose/challenge.py`
- Medium example: `challenges/medium/22_gemm/challenge.py`

### Required Methods

#### Class attributes (no `__init__`)
```python
class Challenge(ChallengeBase):
    name = "Challenge Display Name"  # Used to generate URLs — URL-friendly characters only (no parentheses or special symbols)
    atol = 1e-05           # Absolute tolerance (float32 default)
    rtol = 1e-05           # Relative tolerance (float32 default)
    num_gpus = 1
    access_tier = "free"   # "free" or "premium"
```

No `__init__` — `ChallengeBase` provides one that accepts `device` (default `"cuda"`). All tensor allocations in `generate_*_test` methods must use `device=self.device`, never hardcoded `device="cuda"`.

#### `reference_impl(self, ...)`
- Same parameters as user's `solve` function
- Must include assertions on shape and dtype (no device assertions — the runner targets multiple accelerators)
- Use PyTorch operations (not Python loops) for performance
- **Must work on both CUDA and XLA (TPU) devices.** Stick to standard PyTorch ops that have XLA lowerings. No CUDA-only kernels (`flash_attn`, `sdp_kernel`, manual cuDNN flag flips), no `.is_cuda` / `.device.type == "cuda"` checks, no `torch.cuda.*` API.

#### `get_solve_signature(self) -> Dict[str, tuple]`
Maps parameter names to `(ctype, direction)` tuples.

| ctypes | Use for |
|--------|---------|
| `ctypes.POINTER(ctypes.c_float)` | Tensor data |
| `ctypes.c_size_t` | Sizes/dimensions |
| `ctypes.c_int` | Integer parameters |

| Direction | Meaning |
|-----------|---------|
| `"in"` | Read-only input |
| `"out"` | Write-only output |
| `"inout"` | Read and write |

#### `generate_example_test(self) -> Dict[str, Any]`
One small, human-readable test case for display. Use literal tensor values.

#### `generate_functional_test(self) -> List[Dict[str, Any]]`
Use 7-10 test cases as a baseline with this coverage; add cases when needed to cover distinct correctness failures:

| Category | Sizes | Count |
|----------|-------|-------|
| Edge cases | 1, 2, 3, 4 | 2-3 |
| Power-of-2 | 16, 32, 64, 128, 256, 512, 1024 | 2-3 |
| Non-power-of-2 | 30, 100, 255 | 2-3 |
| Realistic | 1K-10K | 1-2 |

Must also include: zero inputs, negative numbers, mixed values.

Design additional coverage around the operation's semantics, not just input sizes:

- Identify plausible incorrect implementations and include targeted, deterministic cases that distinguish them from the correct result. Explain in test comments which mistake each targeted case catches.
- Cover applicable boundaries within the documented input domain: minimum dimensions, singleton axes, parameter endpoints, tile/block tails, and uneven or non-square dimensions that expose indexing errors.
- Include operation-specific edge cases where applicable, such as repeated values and ties in selection, winners concentrated in one partition, mask boundaries in attention, or extreme valid values and cancellation in numerical operations. Specify tie and boundary behavior in the problem description.
- Check at least one small case against independently calculated expected values so the reference implementation is also checked for correctness.
- Choose and justify tolerances for the operation and input range; they must allow expected floating-point error without accepting incorrect selections, indexing, or missing terms.

#### `generate_performance_test(self) -> Dict[str, Any]`
One large test case. Size must fit 5x within 16GB (Tesla T4 VRAM).

| Operation type | Size |
|---------------|------|
| 1D | 10M-100M elements |
| 2D | 4K×4K to 8K×8K |
| Complex | 1M-10M |

## challenge.html

HTML fragment with four required sections:

1. **Problem description** — 2-3 sentences: what the function does, data types, constraints
2. **Implementation requirements** — Signature unchanged, no external libs, output location
3. **Examples** — 1-3 examples with Input/Output. The first example must match `generate_example_test()`. Format depends on data shape:
   - 1D data (vectors, sequences): use `<pre>` blocks
   - 2D/3D data (matrices, grids): use LaTeX `\begin{bmatrix}` inside `<p>` blocks
   - Be consistent within a single challenge
4. **Constraints** — Size bounds, data types, value ranges, **and performance test size**


**Formatting rules:**
- `<code>` for variables/functions; `<pre>` for 1D examples, LaTeX `\begin{bmatrix}` for matrices
- `&le;`, `&ge;`, `&times;` for math symbols
- **LaTeX underscores**: Inside `\text{}`, use plain `_` (not `\_`). The backslash-escaped form renders literally as `\_` in MathJax/KaTeX.
- **Performance test size bullet**: Must include a bullet documenting the exact parameters used in `generate_performance_test()`, formatted as:
  - `<li>Performance is measured with <code>param</code> = value</li>`
  - Use commas for numbers ≥ 1,000 (e.g., `25,000,000`)
  - Multiple parameters: `<code>M</code> = 8,192, <code>N</code> = 6,144, <code>K</code> = 4,096`

**Reference**: `challenges/easy/2_matrix_multiplication/challenge.html`

## Starter Code

Must compile/run without errors but not solve the problem. No comments except the Pallas comment for JAX starters that support TPU v5e and the parameter description comment (e.g., `// A, B, C are device pointers`).

**Rules:**
- Easy problems: provide kernel scaffold with grid/block setup
- Medium/Hard problems: empty `solve` function only
- Match the exact style of existing starters in each framework
- Mojo: use Mojo 1.1 style — `max.gpu` imports, `MutAnyOrigin`, single-arg `ctx.compile_function[kernel]()`

**Reference files** (read these for exact format):
- CUDA: `challenges/easy/1_vector_add/starter/starter.cu`
- PyTorch: `challenges/easy/1_vector_add/starter/starter.pytorch.py`
- Triton: `challenges/easy/1_vector_add/starter/starter.triton.py`
- JAX: `challenges/easy/1_vector_add/starter/starter.jax.py`
- CuTe: `challenges/easy/1_vector_add/starter/starter.cute.py`
- Mojo: `challenges/easy/1_vector_add/starter/starter.mojo`

### Pallas on TPU v5e

For challenges that support JAX on TPU v5e, add the following comment to `starter/starter.jax.py`, near the top, after any shebang, encoding line, or module docstring:

```python
# On TPU v5e, you can write kernels with Pallas:
# from jax.experimental import pallas as pl
# from jax.experimental.pallas import tpu as pltpu
```

This is the only exception to the rule about additional starter comments.

### Parameter Description Comment

Each starter file must have exactly one comment describing the parameters, placed directly before the `solve` function. Use these exact templates:

| Framework | Comment template |
|-----------|-----------------|
| CUDA | `// <params> are device pointers` |
| Mojo | `# <params> are device pointers` |
| PyTorch, Triton, CuTe | `# <params> are tensors on the GPU` |
| JAX | `# <params> are tensors on device` (+ `# return output tensor directly` inside body) |

**Rules:**
- Easy challenges: include the parenthetical `(i.e. pointers to memory on the GPU)` for CUDA/Mojo (matches vector_add reference)
- Medium/Hard challenges: omit the parenthetical — just `are device pointers`
- No other comments anywhere in the starter file, except the Pallas comment in JAX starters that support TPU v5e
- List only input/output tensor parameter names, not size parameters

## Creation Workflow

1. Create directory: `mkdir -p challenges/<difficulty>/<number>_<name>/starter`
2. Write `challenge.py` — inherit ChallengeBase, implement all 5 methods
3. Write `challenge.html` — all 4 sections
4. Write starter code for all 6 frameworks
5. Lint: `pre-commit run --all-files`

## Testing with `run_challenge.py`

Use `scripts/run_challenge.py` to submit solutions against the live platform when creating or reviewing challenges. This reads `challenge.py` from the challenge directory and sends it along with the solution.

```bash
python scripts/run_challenge.py path/to/challenge_dir --language cuda --action run
```

**Rules:**
- **GPU**: Always use `--accelerator T4` (the default). Do not use any other GPU.
- **Submission limit**: You may only run this script **5 times per session**. Use submissions carefully — verify your challenge locally (imports, assertions, lint) before submitting.
- **Workflow**: Write a CUDA solution in `solution/solution.cu`, run the script with `--action run` to validate, and only use `--action submit` when confident. Do not commit the solution file to the PR.

## Checklist

Verify every item before submitting. This is the single source of truth — workflow prompts reference this section.

### challenge.html
- [ ] Starts with `<p>` (problem description) — never `<h1>`
- [ ] Has `<h2>` sections for: Implementation Requirements, Example(s), Constraints (not `<h1>` or `<h3>`)
- [ ] First example matches `generate_example_test()` values
- [ ] Examples use `<pre>` for 1D data, LaTeX `\begin{bmatrix}` for matrices — consistent, never mixed
- [ ] Constraints includes `Performance is measured with <code>param</code> = value` bullet matching `generate_performance_test()`
- [ ] If the concept is spatial/structural, includes an SVG visualization after the problem description (dark theme, `#222` background)

### challenge.py
- [ ] `class Challenge` inherits `ChallengeBase`
- [ ] Five class attributes set: `name`, `atol`, `rtol`, `num_gpus`, `access_tier` (no `__init__`)
- [ ] `reference_impl` has assertions on shape and dtype only (no device-specific checks)
- [ ] `reference_impl` works on both CUDA and XLA — standard PyTorch ops only, no CUDA-only kernels or `torch.cuda.*` API
- [ ] All tensor allocations use `device=self.device`, never hardcoded `"cuda"`
- [ ] All 5 required methods present: `reference_impl`, `get_solve_signature`, `generate_example_test`, `generate_functional_test`, `generate_performance_test`
- [ ] `generate_functional_test` covers the 7-10 case baseline: edge cases (1-4 elements), powers-of-2, non-powers-of-2, realistic sizes, zeros, negatives; additional cases cover distinct correctness failures as needed
- [ ] Targeted deterministic tests catch plausible implementation mistakes and applicable semantic boundaries; test comments explain what each catches
- [ ] At least one small case has independently calculated expected values checked against the reference implementation
- [ ] Numerical tolerances are justified for the operation and input range and do not hide incorrect results
- [ ] `generate_performance_test` fits 5x in 16GB VRAM (Tesla T4)

### Starter files
- [ ] All 6 files present: `.cu`, `.pytorch.py`, `.triton.py`, `.jax.py`, `.cute.py`, `.mojo`
- [ ] Exactly 1 parameter description comment per file, plus the Pallas comment at the top of JAX starters that support TPU v5e; no other comments
- [ ] CUDA/Mojo use "device pointers"; easy challenges include `(i.e. pointers to memory on the GPU)`, medium/hard omit it
- [ ] PyTorch/Triton/CuTe use "tensors on the GPU"; JAX uses "tensors on device" and also has `# return output tensor directly`
- [ ] Starters compile/run but do NOT produce correct output

### General
- [ ] Directory follows `<number>_<name>` convention
- [ ] Linting passes: `pre-commit run --all-files`
