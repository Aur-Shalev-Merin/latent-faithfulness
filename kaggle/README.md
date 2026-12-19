# Kaggle

`round10/` reruns round 10 (`PREREG_R10.md`) as a Kaggle notebook on CPU. It is an independent rerun,
not the preregistered run: that one ran on the author's machine, and its records are in `results_r10/`.
Bit-for-bit equality across machines and library versions is not guaranteed, so the two should agree in
their counts up to a few seeds, not exactly.

The kernel clones this repository at the commit that preregistered round 10, runs the round-10 tests,
retrains the 36 R4 no-thought models that arms CD and ID start from (trained models are not in the
repository), runs the 188 jobs on 4 CPUs (about 8 hours, inside Kaggle's 12-hour limit; the grid is stopped after
11.25 hours if it is not done, so the outputs are kept) and prints the analysis. The bit-for-bit hash
tests are skipped there, because they pin this repository's torch version and machine. No GPU is used; the models are small enough that a GPU would not speed them up much.

To push it (needs the Kaggle CLI and an API token in `~/.kaggle/kaggle.json`):

```bash
pip install kaggle
```

```bash
sed -i "s/KAGGLE_USERNAME/<your Kaggle username>/" kaggle/round10/kernel-metadata.json
```

```bash
kaggle kernels push -p kaggle/round10
```

The kernel is private by default (`"is_private": true`); internet must stay on, because it clones the
repository.
