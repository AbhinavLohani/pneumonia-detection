# Pneumonia Detection from Chest X-Rays

Capstone project: an automated decision-support tool that classifies chest
X-ray images as **Pneumonia** or **Normal** using a CNN trained from scratch
and transfer learning (MobileNetV2, EfficientNetB0), deployed as a Streamlit
app. The best model (MobileNetV2 with a simple classification head) reached
0.59 F1-score and 0.86 ROC-AUC on the held-out test set.

## Repository layout

```
notebooks/   Jupyter notebook with the full EDA -> preprocessing -> modeling pipeline
app/         Streamlit front-end (app.py) + requirements.txt + serialized model
Dockerfile   Container definition used by GitHub Codespaces
.devcontainer/  Codespaces configuration (builds the Dockerfile above)
reports/     Final project report (PDF) and supporting figures
```

## Running the app locally

```bash
cd app
pip install -r requirements.txt
streamlit run app.py
```

## Running in GitHub Codespaces

1. Push this repository to your own GitHub account.
2. On GitHub, click **Code -> Codespaces -> Create codespace on main**.
3. Wait for the container (defined in `Dockerfile` / `.devcontainer`) to build.
4. In the terminal, the app starts automatically (container entrypoint runs
   `streamlit run app.py`). If it does not start automatically, run:
   ```bash
   streamlit run app.py --server.port=8501 --server.address=0.0.0.0
   ```
5. In the **Ports** tab, set port `8501` visibility to **Public**, then click
   the forwarded address to open the app in your browser.

## Data source

Chest X-ray images and labels are from the RSNA Pneumonia Detection
Challenge (stage 2) dataset, provided as part of this capstone project.
