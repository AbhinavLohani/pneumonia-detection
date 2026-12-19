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

Requires **Python 3.10 or 3.11** (TensorFlow 2.13 supports 3.8-3.11; the
pinned package versions in `requirements.txt` were verified conflict-free
together on 3.11).

```bash
cd app
pip install -r requirements.txt
streamlit run app.py
```

## Running in GitHub Codespaces

1. Push this repository to your own GitHub account.
2. On GitHub, click **Code -> Codespaces -> Create codespace on main**.
3. Wait for the container (defined in `Dockerfile` / `.devcontainer`) to build.
4. In the terminal, start the app (Codespaces keeps the container alive for
   interactive use rather than auto-running the image's `ENTRYPOINT`, so
   this is a manual step, same as in the reference deployment guide):
   ```bash
   streamlit run app.py --server.port=8501 --server.address=0.0.0.0
   ```
5. In the **Ports** tab, set port `8501` visibility to **Public**, then click
   the forwarded address to open the app in your browser.

A live demo instance was deployed and verified during development at
`https://literate-palm-tree-77jpwjxgw97hrr47-8501.app.github.dev` (stopped
after submission to conserve free-tier Codespaces hours).

## Running on Streamlit Community Cloud (alternative deployment)

1. On [share.streamlit.io](https://share.streamlit.io), create a new app
   from this repository, with main file path `app/app.py`.
2. In the advanced settings, select **Python 3.11** (3.10 is no longer
   offered by Streamlit Cloud as of this writing; 3.12+ is not supported by
   `tensorflow-cpu==2.13.0`).
3. Streamlit Cloud installs `app/requirements.txt` automatically — no extra
   steps are needed; the pinned versions were chosen specifically to avoid
   the TensorFlow/Streamlit protobuf conflict that affects newer, unpinned
   version combinations.

## Data source

Chest X-ray images and labels are from the RSNA Pneumonia Detection
Challenge (stage 2) dataset, provided as part of this capstone project.
