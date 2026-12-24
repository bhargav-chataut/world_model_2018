# World Models · CarRacing

**Does learning to predict the road ahead help a car steer?**

On 12 held-out tracks, a controller with learned memory averaged **406.1 points**, compared with **226.2** from the current image alone. The memory controller won 8 of 12 comparisons. Its worst drive scored just 55.6.

[Open the experiment in Colab](https://colab.research.google.com/github/bhargav-chataut/world_model_2018/blob/main/notebooks/Drive_and_predict.ipynb) · [Run locally](#run-locally) · [Read the protocol](EXPERIMENT.md) · [Inspect every drive](results/driving_test.csv)

> [!NOTE]
> **CarRacing experiment complete.** The trained models, forecast replays and driving results are included. This independent adaptation [changes the prediction target and controller training](#what-changed-from-the-2018-paper). The scores apply to this setup and are not directly comparable with the paper’s results.

![A 1, 5 and 10 step comparison of the real road, the VAE reconstruction, the baseline LSTM and the MDN-RNN on track 8008](assets/forecast_90.png)

On track 8008 the road straightens. The baseline LSTM keeps predicting a bend. The mixture model follows the change. The [second example](assets/forecast_50.png) shows a failure where simply keeping the last encoded state works better than either model.

## Results

![Forecast error by horizon and controller return on the same twelve tracks](assets/benchmark.png)

### Predicting the road

Each model gets 32 frames of history and the next ten recorded actions. After the last observation, each prediction feeds the next step. The table shows mean squared error in the 32-dimensional VAE representation on **360 moving windows** from 12 tracks. Lower is better.

| Forecast | +1 step | +5 steps | +10 steps |
|---|---:|---:|---:|
| Keep the last encoded state | 0.000922 | 0.020103 | 0.060511 |
| Baseline LSTM | 0.001023 | 0.020654 | 0.061772 |
| **MDN-RNN, mixture mean** | **0.000610** | **0.012439** | **0.036317** |

At ten steps the MDN-RNN reduced latent error by **40.0%** relative to keeping the last state. Two results limit that conclusion.

- **Pixels tell a different story.** Copying the latest camera frame gave 0.004422 RGB error. Decoding the mixture forecast gave 0.006370. Even encoding and decoding the true future frame gave 0.005537. The VAE loses visible detail.
- **Correct controls did little on moving drives.** Replacing each ten-action sequence with one from another time on the same drive gave 0.036158 latent error. The model can exploit recent motion. These rollouts give weak evidence that it can predict the consequences of a different steering decision.

The baseline LSTM and the MDN-RNN had different training data and objectives. This comparison cannot isolate the effect of the mixture head.

[All 2,160 window and horizon measurements](results/windows.csv) · [Errors and paired intervals](results/prediction_summary.json) · [Training history](results/training.csv)

### Driving the car

All policies drove the same 12 track seeds for 1,000 steps each in Gymnasium CarRacing-v3. Higher return is better. The three learned controllers received camera images and, when applicable, their own recurrent memory.

| Driver | Mean return | Sample SD |
|---|---:|---:|
| Random controls | −31.7 | 3.9 |
| Vision alone | 226.2 | 218.9 |
| Vision + untrained recurrent memory | 246.7 | 122.6 |
| **Vision + learned recurrent memory** | **406.1** | **224.9** |
| Demonstrator with access to track geometry | 636.7 | 61.2 |

The mean paired advantage over vision alone was **179.9 points** with a 95% track bootstrap interval of **40.6 to 330.6**. Against equal-sized untrained memory, the advantage was **159.4 points** with an interval of **8.1 to 317.5**. These estimates describe one training run and a small set of tracks.

[Per-track returns](results/driving_test.csv) · [Paired comparisons](results/driving_summary.json) · [Actions and rewards](results/control_traces.npz)

## Run locally

Use Python 3.12. The trained weights and two short test windows are included. The loader reads the two VAE parts automatically.

```bash
git clone https://github.com/bhargav-chataut/world_model_2018.git
cd world_model_2018
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m src.wm2018
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. The first run verifies the weights, checks predictions against the published measurements and writes both figures under `run/`.

```bash
# Drive one track from pixels, with no display required
python -m src.wm2018 --drive 8008

# Check the model, data alignment, controller history and published results
python -m unittest discover -s tests -v

# Regenerate the full evaluation in a fresh directory
python -m src.wm2018 --benchmark --workers 3 --out run/reproduction
```

## How the system works

1. A [convolutional VAE](src/models/vae.py) compresses a 64 × 64 RGB observation into 32 latent means.
2. The [baseline LSTM](src/models/rnn.py) predicts a single next state. The [MDN-RNN](src/wm2018/mixture.py) predicts five Gaussian components for each latent change.
3. A [linear controller](src/wm2018/controller.py) maps the current 32 values and 256 memory values into steering, gas and brake. Its 867 parameters were fitted by imitation. It uses the memory before processing the current action.

## What changed from the 2018 paper

This project follows the vision, memory and controller design from [*World Models* by David Ha and Jürgen Schmidhuber](https://worldmodels.github.io/). Both systems use a 256-unit recurrent network, five Gaussian components per latent coordinate and a linear controller with 867 parameters.

| Component | Original CarRacing experiment | This implementation |
|---|---|---|
| Prediction target | Distribution of the next latent state | Distribution of the change in each VAE mean, scaled using training data |
| Dynamics training data | Random drives | 90 archived episodes and 20 perturbed demonstration drives |
| Controller training | CMA-ES evolves weights to maximize driving reward | Behavioral cloning fits the controller to a demonstrator’s actions using ridge regression |
| Evaluation | CarRacing-v0 | CarRacing-v3 on 12 held-out tracks, with vision-only and untrained-memory comparisons |

**What the driver sees.** The demonstrator can read track geometry and speed to produce training labels. At test time the learned driver gets the camera image and its own memory. It chooses an action directly, without model predictive control (MPC).

The [deterministic LSTM](src/models/rnn.py) remains a separate forecasting baseline. The learned-memory driver uses the [MDN-RNN](src/wm2018/mixture.py).

[Training and evaluation details](EXPERIMENT.md) · [VAE notebook](notebooks/VAE_final.ipynb) · [Reconstructions](assets/vae_reconstructions.png) · [VAE training](assets/vae_training_history.png) · [Latent space](assets/vae_latent_space.jpg) · [MIT license](LICENSE)
