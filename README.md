# sideslip_bench

<p align="center"><img src="docs/birdseye.gif" width="720" alt="The test car seen from above on a ReV-StED test drive, with the measured sideslip angle and an estimate"></p>
<p align="center"><sub>The ReV-StED Smart in a slow corner: reference sideslip angle (black) and the GRU with built-in
mirror symmetry (orange). All angles are drawn to scale.</sub></p>

The sideslip angle β is the angle between where a car points and where it actually moves.
Stability control and automated driving rely on it, but series cars cannot measure it, so they
estimate it from onboard signals. sideslip_bench scores such estimators on the public ReV-StED
driving data under one fixed protocol, next to five tuned neural networks and two model-based
observers. It is the code release of the paper *An Open-Source Benchmark for Vehicle Sideslip
Angle Estimation*.

## How it works

You bring an estimator. The benchmark brings the data, the split and the comparison methods, and
returns a report.

<p align="center"><img src="docs/overview.png" width="720" alt="One call scores an estimator on ReV-StED under a fixed split, compares it with five tuned networks and two observers, and returns a standard report"></p>

## Install

```bash
git clone https://github.com/hschaefke/sideslip_bench && cd sideslip_bench
uv sync                  # core: data, evaluation, report, observers (no torch)
uv sync --extra train    # + PyTorch and tsfast, to run and train the networks
uv sync --extra anim     # + contextily, for the map behind the animation
```

`uv sync` removes extras you do not name, so ask for several at once: `uv sync --extra train --extra anim`.

Python 3.11 to 3.13. Run everything from the root of the clone: configs, weights and predictions
are files in it.

## Quick start

An estimator is a function that gets one test recording and returns β in degrees for every sample.

```python
import sideslip_bench as ssb

train = ssb.load("train")   # {recording: DataFrame} at 50 Hz; downloads ReV-StED on first use

def my_estimator(rec):      # rec: the nine CAN channels of one test recording
    return 0.0 * rec["speedo_obd"].to_numpy()   # beta in deg for every sample, causal

ssb.evaluate(my_estimator, name="zero", split="valid")   # while developing: the validation split

rep = ssb.evaluate(my_estimator, name="zero")   # final result, test split: reports/zero/
print(rep["metrics"]["RMSE_g5"], rep["rank"])   # RMSE in deg, place among the shipped methods

gru = ssb.load_baseline("gru")  # shipped methods are estimators too (networks: --extra train)
```

`ssb.evaluate` also takes a dict `{recording: array}` or a folder of prediction files. From the
shell: `uv run python scripts/evaluate.py --preds my_estimator/test --name my_ukf`.
`scripts/animate.py` makes the animation at the top for any prediction folder:
`uv run --extra anim python scripts/animate.py --preds my_estimator/test --label "my UKF" --out runs/my_ukf.gif`.

<details>
<summary>Example report: the GRU with built-in mirror symmetry</summary>

Made with `ssb.evaluate("results/symmetric_preds/gru", name="gru_sym")`.

![Standard report of the GRU with built-in mirror symmetry](docs/report_gru_sym.png)

![Second page: error exceedance, and the error over speed and sideslip angle](docs/report_gru_sym_errors.png)

</details>

## Results

Test split, v_x ≥ 5 km/h, errors in deg. Each method ships as one model: the training seed with
the lowest validation RMSE. The last column is the median RMSE over all seeds (ten per network, three
per observer), the number the paper reports ([why both](docs/DETAILS.md#comparison-methods)). β = 0 is
the estimator that always answers zero, a yardstick outside the ranking. Test predictions of the networks with built-in
mirror symmetry are bundled too ([more](docs/DETAILS.md#networks-with-built-in-mirror-symmetry)).

| method | RMSE | MAE | P95 | MaxE | RMSE, median over seeds |
|---|---|---|---|---|---|
| TCN | 0.268 | 0.200 | 0.529 | 2.34 | 0.270 |
| RNN | 0.273 | 0.199 | 0.523 | 3.59 | 0.276 |
| GRU | 0.274 | 0.200 | 0.533 | 4.07 | 0.271 |
| TDNN | 0.278 | 0.207 | 0.543 | 2.46 | 0.278 |
| LSTM | 0.301 | 0.202 | 0.527 | 7.56 | 0.273 |
| EKF | 0.355 | 0.258 | 0.661 | 5.49 | 0.361 |
| linear KF | 0.370 | 0.251 | 0.650 | 4.69 | 0.370 |
| β = 0 | 2.788 | 1.592 | 6.806 | 14.63 | – |

## Rules

Five rules keep results comparable. `ssb.evaluate` applies rules 4 and 5 for you.

1. The test split never enters a decision: training, tuning, model and seed selection use the
   training and validation splits only.
2. The estimator runs causally, every test recording as one sequence from its first sample.
3. It uses only the CAN channels of its input set (default `u=1`, nine signals), never the
   Correvit or ADMA references.
4. The first 20 samples of every test recording are not scored (warm-up).
5. Only samples with v_x ≥ 5 km/h on the speedometer count.

## Citation

If you use this benchmark, please cite the paper (submitted to IFAC SYSID 2027) and the dataset.
GitHub's "Cite this repository" button reads the same entries from `CITATION.cff`.

```bibtex
@unpublished{Schaefke2027SideslipBench,
  author = {Sch{\"a}fke, Hendrik and Weber, Daniel O. M. and Seel, Thomas and Muhmann, Christian and Bank, Dennis and Ehlers, Simon F. G.},
  title  = {An Open-Source Benchmark for Vehicle Sideslip Angle Estimation},
  note   = {Submitted to the 21st IFAC Symposium on System Identification (SYSID 2027)},
  year   = {2026},
}

@misc{ReVStED2025,
  author       = {Kalyanasundaram, A. and Chandra Sekaran, K. and Lange, M. and St{\"a}uber, P. and Utschick, W. and Botsch, M.},
  title        = {Real-world Vehicle State Estimation Dataset ({ReV-StED})},
  howpublished = {Zenodo, dataset, version 1},
  year         = {2025},
  doi          = {10.5281/zenodo.15270060},
}
```

---

Everything else (data, protocol, comparison methods, mirror symmetry, tuning, configs, repository
layout) is in [docs/DETAILS.md](docs/DETAILS.md).
