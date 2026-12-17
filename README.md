# PPE Recognition System

This project implements PPE (personal protective equipment) recognition for construction-worker images using TensorFlow/Keras. It includes CNN training and evaluation scripts, a trained Keras model, command-line and Flask-based inference, outputs and reports, and Jupyter/Google Colab notebooks for image-processing and PPE-recognition experiments.

The included trained model detects:

- Hardhat
- Safety Vest

The notebooks and the default training scripts may also contain/produce configurations for other datasets or class layouts. Always check the accompanying `model_config.json` and use the model/configuration pair together.

> Predictions are decision-support outputs, not a substitute for a trained safety officer or required on-site PPE checks.

## Repository layout

- `main.py` - train and evaluate the local Section B CNN.
- `predict.py` - run command-line inference on one image.
- `inference.py` - shared model loading and image-prediction logic.
- `web_app.py` - Flask upload application.
- `templates/` - Flask HTML template.
- `test_web_app.py` - Flask and inference unit tests.
- `requirements.txt` - Python dependencies.
- `data/` - local YOLO-format images and labels.
- `outputs/models/` - trained `.keras` models and `model_config.json`.
- `outputs/graphs/` - training curves and prediction visualizations.
- `outputs/results/` - histories, classifications, summaries, and predictions.
- `colab-file/` - notebooks for Sections A and B.
- `documentation/RUN_LOCALLY.txt` - a short Windows run guide.

## Requirements

- Windows, Linux, or macOS
- 64-bit Python 3.13 (the project documentation was tested with Python 3.13.5)
- Internet access for the Kaggle dataset and for initial Colab notebook setup
- Optional: NVIDIA GPU and compatible TensorFlow GPU setup for faster training

Create and run the project from its own virtual environment rather than installing the dependencies globally.

## Run locally on Windows

The following commands use PowerShell and a project located at `C:\PPE_Recognition`. Adjust the path if the project is elsewhere.

### 1. Create the environment

```powershell
Set-Location C:\PPE_Recognition
py -3.13 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
```

If `py -3.13` is unavailable, use `python --version` to confirm Python 3.13, then:

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
```

Activation is optional. These commands explicitly call the virtual environment interpreter.

### 2. Run one-image prediction

Use an image containing a clearly visible worker, preferably with the head and torso visible:

```powershell
& .\.venv\Scripts\python.exe .\predict.py "C:\path\to\worker.jpg"
```

This loads `outputs/models/PPE_Final_Model.keras` and `outputs/models/model_config.json`, prints the scores/statuses, and opens a Matplotlib chart. Keep the model and configuration in the same project and do not mix one model with another model's config.

The included image `sample_worker.jpg` can be used as a starting point if it is suitable for the installed model:

```powershell
& .\.venv\Scripts\python.exe .\predict.py .\sample_worker.jpg
```

### 3. Run the Flask web app

Start the app through Flask:

```powershell
Set-Location C:\PPE_Recognition
& .\.venv\Scripts\python.exe -m flask --app web_app run --port 5050
```

Open `http://127.0.0.1:5050/`, then upload a JPG, JPEG, PNG, or WebP image smaller than 10 MB. Leave the terminal open while using the app and press `Ctrl+C` to stop it.

Running `web_app.py` directly uses port 5000:

```powershell
& .\.venv\Scripts\python.exe .\web_app.py
```

The page reports that the trained model is unavailable if either the `.keras` file or `model_config.json` is missing.

### 4. Train and evaluate locally

The local dataset layout must contain matching YOLO image and label splits:

```text
data/
  images/
    train/
    val/
    test/
  labels/
    train/
    val/
    test/
```

Run:

```powershell
& .\.venv\Scripts\python.exe .\main.py
```

The script supports dataset/model overrides used by notebooks and automation:

```powershell
$env:PPE_DATASET_ROOT = "C:\path\to\dataset"
$env:PPE_OUTPUT_DIR = "C:\PPE_Recognition\outputs"
$env:PPE_EPOCHS = "30"
& .\.venv\Scripts\python.exe .\main.py
```

Training normally writes:

- new experiment models under `outputs/models/`
- learning curves and prediction plots under `outputs/graphs/`
- histories and evaluation data under `outputs/results/`

Back up an existing model/config pair before retraining if you need to preserve it. Training can download the Kaggle dataset if a local layout is not found and `PPE_DATASET_ROOT` is not set.

### 5. Run tests

From the project root:

```powershell
& .\.venv\Scripts\python.exe -m unittest test_web_app.py
```

## Run locally on Linux/macOS

```bash
cd /path/to/PPE_Recognition
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python predict.py /path/to/worker.jpg
python -m flask --app web_app run --port 5050
python main.py
python -m unittest test_web_app.py
```

Open `http://127.0.0.1:5050/` for the Flask app.

## Run the notebooks in Google Colab

1. Open [Google Colab](https://colab.research.google.com/).
2. Choose **Upload** and upload the desired `.ipynb` file from `colab-file/`.
3. Select **Runtime > Change runtime type**. A GPU runtime is optional but can speed up training.
4. Run cells in order with **Runtime > Run all**, or use the play button for each cell.

Notebook runtime files are temporary. Download important checkpoints, CSV files, graphs, or zipped outputs before ending or deleting the Colab runtime.

### Notebook guide

| Notebook | Purpose | Colab inputs |
| --- | --- | --- |

| `Section_A_and_B_Merged.ipynb` | Combined Section A and Section B workflow | Upload the three Section A images if needed; Section B data is downloaded/prepared by the notebook. |
| `Section_B_PPE_Recognition_Kaggle.ipynb` | Section B PPE training/evaluation using Kaggle data | Kaggle dataset access/download and enough runtime time/disk for training. |


Notebook names and contained experiments can differ. Read the markdown immediately above a cell before running it.

### Section A input images

The Section A notebooks attempt to upload `imgA.jpg`, `imgB.jpg`, and `imgC.jpg` when those files are not already present in the Colab working directory. The upload dialog will appear as a notebook output. If a notebook's setup is skipped or the files are not found, upload all three again and rerun the setup/load cell.

You can also place/rename the images before running:

```python
from google.colab import files

uploaded = files.upload()  # select imgA.jpg, imgB.jpg, and imgC.jpg
```

### Section B: Kaggle dataset

The Section B notebooks use KaggleHub and the Construction Site Safety dataset. In Colab:

1. Run the setup/import cells.
2. Accept or complete Kaggle authentication if KaggleHub prompts for it.
3. If required, provide a Kaggle API token or configure Kaggle credentials securely; do not put credentials directly in notebook source or commit them to GitHub.
4. Run the numbered dataset and training cells.
5. Download or mount/save desired outputs after the run.

For private/Gated Kaggle datasets or environments requiring explicit credentials, configure Kaggle authentication in Colab according to Kaggle's current instructions. KaggleHub behavior and dataset access requirements can change.

### Colab run-all behavior

- Start from a fresh runtime to avoid stale variables or paths.
- Run all cells from top to bottom; do not skip setup cells.
- If a download or Kaggle authentication step fails, rerun that setup cell after resolving the error.
- Training notebooks can take substantial time. With `Runtime > Change runtime type > T4 GPU` (where available), GPU-backed training is typically faster than CPU, but free-runtime limits and TensorFlow compatibility still apply.
- A runtime restart clears uploaded files, downloaded data, and `/content` outputs unless saved to mounted Google Drive or downloaded locally.
- If a notebook uses a hard-coded local Windows cache path, update that path to the Colab `/content/...` or mounted Drive path shown by the notebook.

## Output and model files

The `PPE_Final_Model.keras`/`model_config.json` pair in `outputs/models/` is used by inference and the Flask app. Replacing only one file or combining files from different experiments can cause a class-count mismatch or incorrect threshold behavior.

The repository's current model configuration is designed for Hardhat and Safety Vest. If you retrain a dataset that includes a different class set, update downstream assumptions and verify the config/classes together.

## Troubleshooting

### TensorFlow or package installation fails

- Confirm 64-bit Python 3.13 is used.
- Upgrade pip and use the project virtual environment.
- On Apple silicon or some Linux distributions, the pinned/current package availability may require a supported Python/TensorFlow combination.
- GPU support requires compatible NVIDIA drivers and TensorFlow/GPU packages; CPU TensorFlow is sufficient for basic local use.

### Model/configuration not found

- Confirm both `outputs/models/PPE_Final_Model.keras` and `outputs/models/model_config.json` exist.
- Run `main.py` to create retrained artifacts, or restore a matching pair from backup.

### OpenCV cannot read an image

- Try JPG/PNG format.
- Confirm the path is correct and contains no unsupported/corrupt encoding.
- In PowerShell, quote paths containing spaces.

### Flask page says 50% or Mask is used

The running app may be loading old or different model artifacts. Stop it, confirm the model/config pair in `outputs/models/`, and restart Flask. Do not combine `PPE_Final_Model.keras` with a config from another experiment.

### Kaggle dataset download fails

- Check Kaggle authentication and internet access.
- Confirm the dataset is available to your account.
- Check for KaggleHub or dataset-layout changes and update the notebook's download/path cells accordingly.
- For a Colab runtime, `/root/.cache/kagglehub` and paths shown in local notebooks are not guaranteed to exist in the Colab environment.

## Safety and responsible use

Do not interpret missing detections as proof that PPE is absent or present. Camera angle, crop, lighting, occlusion, dataset bias, and model error affect results. Human verification and the organization's existing safety procedures remain necessary.
