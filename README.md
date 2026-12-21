# Measurement data and code for the dissertation

Student 24SF03451, VOLKOV ANATOLII. Companion archive to
*Research on High-performance Fourier Transform for NPU*.

This archive holds the code as it stood when the reported measurements were
taken, the measurement files themselves, and the run logs. It exists so that
any figure in the dissertation can be traced to the file that produced it and,
where the hardware is available, re-measured.

Nothing here is regenerated or reformatted. The only changes made to the
working trees are that build output, Python caches, compiled test binaries and
generated `.bin` data have been removed; the last of these are reproduced byte
for byte by `scripts/gen_data.py`, which seeds NumPy's generator explicitly.

**Platform for every measurement:** Ascend 910B4, core type `dav_c220`,
CANN 8.0.RC3, MindSpore 2.4.0, host Kunpeng-920.

---

## Layout

```
FFTBench/      power-of-two kernels (31 variants)
  kernels/     AscendC kernel sources
  host/        the measurement binary
  common/      shared headers and the cmake for the two library targets
  scripts/     generation, verification, benchmarking and analysis
  output/      measurement files (see below)
  logs/        vendor-baseline run logs
  INSIGHTS.md  the platform mechanisms of Chapter 2, with their experiments

OddFFT/        odd-radix, arbitrary-length and combined transform (32 variants)
  (same layout; additionally tests/ and docs/)

AlignProbe/    the isolated probe for the vector-offset alignment fault

sweep_baselines.sh        collects both baselines across a list of lengths
install_npu_baseline.sh   installs the vendor-baseline scripts into a tree
```

### The measurement files

| File | What it holds |
|---|---|
| `FFTBench/output/matrix_final.csv` | the complete power-of-two matrix, 292 cells |
| `OddFFT/output/matrix.csv` | the complete odd and mixed matrix, 1265 rows |
| `*/output/numpy_baseline.csv` | every recorded host-reference run |
| `*/output/mindspore_baseline.csv` | every recorded vendor run |
| `*/output/mindspore_split_all_runs.csv` | per-run h2d / compute / d2h split |
| `FFTBench/output/vendor_probe.csv` | the three control experiments of §6.5 |
| `*/output/cross_implementation.csv` | the three pairwise ratios, per length |
| `*/output/baseline_spread.csv` | mean, sd, min, max and run count per baseline |
| `*/output/time_split.csv` | where the vendor transform spends its time |
| `*/output/roofline.csv` | achieved GFLOP/s, bandwidth and arithmetic intensity |
| `*/output/validation.csv` | the verification outcome of every cell |

A note on `FFTBench/output/matrix.csv`: the matrix runner appends to that file
and rotates it to a timestamped backup when a run restarts. The last run
restarted after one cell, so the live file holds a single row and the complete
matrix was in the backup. `matrix_final.csv` is that backup under a name that
says what it is. The other rotated backups have been removed from this archive
as duplicates; they add nothing the final file does not contain.

---

## Where each figure in the dissertation comes from

### Chapter 6, the vendor comparison (§6.4 – §6.7)

| Figure in the text | File | How to check it |
|---|---|---|
| 22 of 25 lengths faster than MindSpore, geometric mean 4.76 | `*/output/cross_implementation.csv` | column `kernel_vs_mindspore`; 25 rows across the two projects, 22 above 1.0 |
| 8 of 25 faster than NumPy, geometric mean 0.55 | same | column `kernel_vs_numpy` |
| MindSpore vs NumPy, 3 of 25, geometric mean 0.116 | same | column `mindspore_vs_numpy`; also summarised in `vendor_vs_host.md` |
| Maximum ratio 30.21× at N = 125 | `OddFFT/output/cross_implementation.csv` | row N = 125 |
| Losses at N = 1331, 10007, 32768 | `OddFFT/output/cross_implementation.csv` | the three rows with `kernel_vs_mindspore` below 1 |
| Plateau: 192× work, 11% time, N = 8 to 512 | `FFTBench/output/vendor_probe.csv` | rows with `experiment=plateau` |
| Fixed term 300.7 µs (device-resident) | same | regression over those nine rows |
| Elementwise op 123.1 µs at N = 256, 128.9 at N = 4096 | same | rows with `experiment=trivial`, `detail=neg` |
| Transfers 522 µs at N = 4096 | `FFTBench/output/vendor_probe.csv` and `mindspore_baseline.csv` | 975.86 end-to-end minus 453.84 device-resident |
| Three layers summing to ≈845 µs | derived from the three rows above | |
| Independent regression giving 814.7 µs | `OddFFT/output/mindspore_baseline.csv` | fit `t = a + b·N·log₂N` over the 17 lengths |
| PyNative 479.98 µs vs graph 700.14 µs at N = 4096 | `FFTBench/output/vendor_probe.csv` | rows with `experiment=mode` and `experiment=single_mode` |
| Transfer share: 51.1% at N = 125, 9.4% at N = 262144 | `*/output/time_split.csv` | column `transfer_pct` |
| Arithmetic intensity 1.88 to 5.63 | `*/output/roofline.csv` | column `arithmetic_intensity_flop_per_byte`; also derivable as 5·log₂N / 16 |
| Peak achieved 8.379 GFLOP/s at N = 100800 | `OddFFT/output/roofline.csv` | column `gflops_end_to_end` |

### Chapters 4 to 6, the kernel matrices

| Figure in the text | File | How to check it |
|---|---|---|
| 1260 cells, 1188 verified | `OddFFT/output/matrix.csv` | 1265 rows, of which 1260 are distinct configurations: the headline cell was re-run five times and all six draws kept. 1193 rows pass, minus the 5 extra draws, gives 1188 |
| 72 cells that produced no output | `OddFFT/output/matrix.csv` | rows with `status=NO_OUTPUT` |
| Combined transform at N = 100800: 1739.31 ± 132.64 µs over five repeats | `OddFFT/output/matrix.csv` | the six rows with `variant=frank_hi_psm_xs, N=100800, tile=352, min_t=8, cores=40` |
| Power-of-two best, 6884.78 µs at N = 262144 | `FFTBench/output/matrix_final.csv` | row `r4 / dit_fsm_xs`, tile 8, 40 cores |
| Butterfly verdicts, 162 paired cells | `OddFFT/output/matrix.csv` | `python3 OddFFT/scripts/analyze_matrix.py` |
| The Cube path failing on fp32 | `FFTBench/output/matrix_final.csv` | the 72 rows with `status=FAIL` are all `impl=r8` cube variants |

### A figure that an earlier draft carried and this archive does not support

An earlier version of the dissertation gave the NumPy reference at
N = 262144 as 22718.53 µs and the MindSpore figure as 19945.99 µs. Neither
value appears in any file here, and neither is used in the current text. They
have been replaced by measurements taken in a single session and recorded in
`FFTBench/output/numpy_baseline.csv` and `mindspore_baseline.csv`, which are
reported as means with their spread rather than as single draws. The
discrepancy is recorded here rather than quietly corrected, because a reader
comparing drafts would otherwise find two different numbers for the same
quantity and no explanation.

---

## Reproducing

### Requirements

An Ascend 910B4 with CANN 8.0.RC3 and the AscendC toolchain, Python 3.9 with
NumPy, and — for the vendor baseline only — MindSpore 2.4.0 built for Ascend.
Everything except the vendor baseline runs without MindSpore.

### A single cell

```bash
cd FFTBench
python3 scripts/gen_data.py -N 4096          # input and golden reference
bash run.sh r4/dit_fsm_xs 8                  # variant, tile threshold
```

### The whole matrix

```bash
cd FFTBench && bash run_matrix.sh            # 3 lengths × 3 tiles × 3 batches
cd OddFFT   && bash run_matrix.sh
```

Both runners append to `output/matrix.csv`, write per-cell logs into `logs/`,
and finish by invoking `scripts/analyze_matrix.py`.

### The baselines

Both baselines at a list of lengths, in one session so that they are
comparable with each other:

```bash
bash sweep_baselines.sh ./FFTBench "64 4096 262144"
bash sweep_baselines.sh ./OddFFT "125 243 256 343 720 2187 2401 3125 3600 4096 15625 16807 19683 30240 32768 65536 100800"
```

`OddFFT/scripts/gen_data.py` rejects an N that does not factor over
{2, 3, 5, 7}, which is a guard against mistyped lengths in the odd-radix
cells. The prime and 11-smooth lengths need it switched off explicitly:

```bash
cd OddFFT
for N in 101 211 1009 1331 10007; do
    python3 scripts/gen_data.py -N $N --any
    python3 scripts/bench_numpy.py --input ./input/input_x.bin --csv ./output/numpy_baseline.csv
    python3 scripts/bench_mindspore.py --input ./input/input_x.bin --csv ./output/mindspore_baseline.csv -b 10
done
```

### The control experiments of §6.5

```bash
cd FFTBench
python3 scripts/vendor_probe.py --all
python3 scripts/vendor_probe.py --single-mode pynative -n 4096
python3 scripts/vendor_probe.py --single-mode graph    -n 4096
```

The two `--single-mode` runs are separate processes deliberately: the
execution mode is a context setting that takes effect before the first
operator runs, so comparing the modes inside one process is unreliable.

### The analysis

```bash
cd FFTBench
python3 scripts/cross_impl.py      --matrix output/matrix_final.csv --figure
python3 scripts/make_comparison.py --matrix output/matrix_final.csv --figure
python3 scripts/roofline.py        --matrix output/matrix_final.csv \
        --baselines output/numpy_baseline.csv output/mindspore_baseline.csv
```

For `OddFFT` the matrix is `output/matrix.csv` and the flag can be omitted.

### Correctness

Every cell verifies its output against a reference transform computed by
NumPy in float64 and narrowed at the end, under a relative and absolute
tolerance of 1e-3. A failing cell is recorded as failing and contributes to no
verdict in the dissertation.

A tolerance check cannot detect a synchronisation race, which is why
determinism is tested separately: each variant is run twice on identical input
and the outputs compared byte for byte.

```bash
bash FFTBench/scripts/check_determinism.sh
```

This is the only test in the project that can fail for a reason the matrix
cannot see; §2.2 of the dissertation describes the bug that motivated it.

---

## What this archive does not establish

**Peak device figures.** `scripts/roofline.py` reports achieved GFLOP/s and
achieved bandwidth, and will report them as a fraction of peak when
`--peak-gflops` and `--peak-bw-gbs` are supplied with `--peak-source`. Those
values are not built in, because the measurements here do not establish them
and a specification figure should not be made to look like a measurement.

**Five vendor lengths.** `OddFFT` has no vendor baseline at N = 101, 211,
1009, 1331 and 10007; those rows read "not measured" in the comparison tables.
The command above fills them in.

**Repeats of the vendor baseline.** Each row of `mindspore_baseline.csv` is
itself the mean of ten runs, but most lengths have a single such row, so the
standard deviation column in `baseline_spread.csv` reads zero for them. The
per-run figures are in `mindspore_split_all_runs.csv`.

**A second machine.** Everything was measured on one device. The runner does
not pin frequencies, reserve the host or exclude other users, because the
machine was shared for part of the measurement period; §6.1 of the
dissertation reports what that looks like in the data rather than smoothing
it.

---

## Working notes (not part of the submission)

`docs-ru/` holds the author's own working notes in Russian: the measured
figures with their provenance, an analysis of what in this work constitutes
novelty, a plain-language guide to the results, and the work plan to the
December pre-review. `24SF03451-Volkov_Anatolii-Thesis.docx` is the thesis
text itself as submitted on 3 November 2026.

Both are kept here so that code, data and text travel together. **Remove
`docs-ru/` before sharing this archive publicly** -- it is scratch material,
not part of the evidence.
