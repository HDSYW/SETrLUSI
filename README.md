# SETrLUSI

**Stochastic Ensemble Multi-Source Transfer Learning Using Statistical Invariant**

This MATLAB demo reproduces the SETrLUSI results for five transfer tasks in Table II.
It fits each task with seeds 1–10 using the saved validation-selected parameters.
The repository includes the prepared data, Windows solvers and an example run.

## Run the demo

1. [Download the repository](https://github.com/HDSYW/SETrLUSI/archive/refs/heads/main.zip) and extract it, or clone it with Git.
2. Open the repository root in MATLAB. Keep the subfolders together.
3. Open [RUN_DEMO.m](RUN_DEMO.m) and click **Run**, or enter the following command.

```matlab
[summary, perSeed] = RUN_DEMO();
```

The verified environment was **64-bit Windows, MATLAB R2021b**, with Statistics and Machine Learning Toolbox and the default JVM. The four MEX files in [private/](private/) are Windows binaries.

MATLAB prints the task, seed, test accuracy and elapsed time as each fit finishes.
The reference run took about an hour. SV2C accounted for most of that time.

## Expected test accuracy

Each entry is the arithmetic mean and sample standard deviation of ten test accuracies, in percent.
The reference run matched the test and validation correct counts for all 50 fits.

| Task | Dataset | Test samples per seed | Test accuracy (%) |
| --- | --- | ---: | ---: |
| Rice123 | Rice | 243 | 81.23 ± 2.19 |
| CS2R | 20 Newsgroups | 397 | 95.37 ± 1.39 |
| CSR2T | 20 Newsgroups | 379 | 96.70 ± 0.60 |
| SV2C | VLSC | 50 | 100.00 ± 0.00 |
| B62B9 | Gas Sensor | 99 | 95.76 ± 2.73 |

[Reference workbook](reference/Table_II_SETrLUSI.xlsx) · [Predictions and split indices for all 50 runs](reference/checkpoints.zip)

## Check the results

The demo writes `results/Table_II_SETrLUSI.xlsx` after all 50 fits finish.

- **Summary** reports accuracy, sample standard deviation, mean fitting and prediction time, and the number of seeds with matching test correct counts.
- **PerSeed** reports split sizes, correct counts, accuracies and runtime. Check `SameTestCount` and `SameValidationCount` against the reference run. Runtime varies with the machine.

To resume, run the same command again. The demo reuses matching files in `results/checkpoints/`.
To refit all seeds, close the workbook and rename the generated `results/` folder before running.
Files in `reference/` are kept separate and never loaded by the demo.

## Experiment protocol

For each seed, the demo shuffles target samples within each class. It assigns 10% to training and 70% to validation, rounding each count down, and uses the remainder for testing. Input files and split indices are checked against the SHA-256 values in [settings/parameters.json](settings/parameters.json).

The model fits on source data and labeled target training samples with the stored parameters. The four binary tasks use 100 rounds. B62B9 uses the stored round count for each of six one-vs-rest classifiers. The demo performs no parameter search. It reads [settings/reference.csv](settings/reference.csv) after fitting to compare correct counts.

Each MAT file in [inputs/](inputs/) contains source features and labels in `X_train_A` and `Y_train_A`. The target domain is stored in `X_test` and `Y_test` before splitting. Each saved checkpoint contains the indices `run.train`, `run.validation`, and `run.test`. Entries in `run.prediction` follow validation order first and test order second.

## Data and software credits

- **Rice123** uses three domains prepared from [Rice (Cammeo and Osmancik)](https://doi.org/10.24432/C5MW4Z), UCI Machine Learning Repository, 2019.
- **CS2R and CSR2T** use 500-dimensional features derived from [20 Newsgroups](https://archive.ics.uci.edu/dataset/113/twenty+newsgroups).
- **SV2C** uses the car and chair classes from [VLSC](https://github.com/HDSYW/transferlearning/blob/master/data/dataset.md#vlsc), with SUN09 and VOC2007 as sources and Caltech as the target.
- **B62B9** uses batch 6 as the source and batch 9 as the target from A. Vergara, [Gas Sensor Array Drift at Different Concentrations](https://doi.org/10.24432/C5MK6M), UCI Machine Learning Repository, 2012.

UCI distributes the Rice and Gas Sensor datasets under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The copies here are arranged as MATLAB transfer tasks. The bundled solvers retain their [LIBSVM](licenses/LIBSVM.txt) and [LIBLINEAR](licenses/LIBLINEAR.txt) notices.

The [previous repository version](https://github.com/HDSYW/SETrLUSI/tree/8010e0ecec198f6950dd22441b777ef8bf60bd3a) contains the earlier synthetic/UCI and signal-processing demos.
