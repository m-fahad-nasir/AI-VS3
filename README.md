<h1 align="center">
  AI-VS3
</h1>

<h3 align="center">
  AI-Assisted Vertical Stem Stratified Scouting:<br>
  A Temporal Multimodal Framework for Greenhouse Tomato Plant Health Assessment
</h3>

<div align="center">
  <a href="https://scholar.google.com/citations?user=g9gcbl0AAAAJ&hl=en&oi=ao">Muhammad Fahad Nasir</a> &nbsp;•&nbsp;
  <a href="https://scholar.google.com/citations?hl=en&user=fZkn9poAAAAJ">Mobeen Ur Rehman</a> &nbsp;•&nbsp;
  <a href="https://scholar.google.com/citations?hl=en&user=4Y2nHcsAAAAJ">Muhammad Shafay</a> &nbsp;•&nbsp;
  <a href="https://scholar.google.com/citations?user=bCC3kdUAAAAJ&hl=en">Irfan Hussain</a> &nbsp;•&nbsp;
  <a href="https://scholar.google.com/citations?hl=en&user=1EUcNecAAAAJ">Yusra Abdulrahman
</div>

<p align="center">
  <sub>Khalifa University of Science and Technology &nbsp;·&nbsp; United Arab Emirates University</sub>
</p>

<h4 align="center">
  <!-- replace # with the paper URL -->
  <a href="#"><b>Paper</b></a> &nbsp;•&nbsp;
  <a href="#-dataset-tomato-vs3"><b>Dataset</b></a> &nbsp;•&nbsp;
  <a href="#-quick-start"><b>Quick Start</b></a> &nbsp;•&nbsp;
  <a href="#-citation"><b>Citation</b></a>
</h4>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/Detector-YOLOv11-111F68" alt="YOLOv11">
  <img src="https://img.shields.io/badge/VLMs-GPT%20%C2%B7%20Claude%20%C2%B7%20Gemini-6E40C9" alt="VLMs">
  <img src="https://img.shields.io/badge/Dataset-Tomato--VS3-2E7D32" alt="Tomato-VS3">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="MIT License"></a>
</p>

<div align="center">

<img height="65" alt="Khalifa University" src="https://github.com/user-attachments/assets/f9af6b5d-b8f3-4ca9-9398-d1d01cea6262" />&nbsp;&nbsp;
<!-- add a third logo here if needed -->

</div>

---

## 📌 Overview

Plant disease systems usually classify single images. AI-VS3 instead treats the **plant** as the unit of
assessment and follows it **over time**. Each tomato stem is photographed at three canopy levels in every
scouting session, each leaf image is assessed by a Vision-Language Model (VLM), and the image-level outputs
are aggregated into an interpretable, plant-level **Health Index (HI)** that can be tracked week by week.

- **Tomato-VS3 dataset**: a temporal greenhouse tomato dataset of 50 stems over four weekly sessions,
  annotated by expert agronomists with health status, disease, severity, confidence, symptoms and reasoning.
- **VS3 scouting protocol**: nine images per stem per session (High, Mid and Low canopy × three leaves).
- **VLM benchmark**: ten commercial models from OpenAI, Anthropic and Google, evaluated zero-shot with one
  structured prompt.
- **Hierarchical Health Index**: disease-specific threat, spread potential, multi-image agreement and
  vertical canopy weighting, aggregated from image to canopy level to plant.
  

<p align="center">
  <img width="1118" height="642" alt="image" src="https://github.com/user-attachments/assets/27885a60-e413-482b-a346-82e16fb9ebb0" />
  <br>
  <sub><b>Vertical Stem-Stratified Scouting (VS3).</b> Three leaves are imaged at each of the High, Mid and
  Low canopy levels, giving nine structured observations per plant per session.</sub>
</p>

---

## 🧠 Framework

**1. Leaf detection → 2. Zero-shot VLM assessment.** A YOLOv11 detector isolates the primary leaf in each
image. The crop is sent to a VLM together with a structured prompt, and the model returns a JSON record:
health status, disease category, disease, severity, confidence, visible symptoms and reasoning.

<p align="center">
  <img width="1250" height="620" alt="image" src="https://github.com/user-attachments/assets/abddaa93-2357-43e4-8154-2ded87650491" />
  <br>
  <sub><b>Multimodal reasoning pipeline:</b> leaf detection, structured agronomic prompting and VLM inference.</sub>
</p>

**3. Hierarchical Health Index.** Image-level outputs are converted into threat scores and aggregated across
the three images of each canopy level and then across the three levels of the plant.

<p align="center">
  <img width="1031" height="998" alt="image" src="https://github.com/user-attachments/assets/70c7dc76-f8de-4f0c-94a7-c141c1110356" />
  <br>
  <sub><b>Health Index aggregation:</b> disease threat, severity, spread, agreement and vertical canopy weighting.</sub>
</p>

| Level | Computation |
|:--|:--|
| Image | R = E · S &nbsp; (disease threat × severity) |
| Canopy level | T = min{1, V · M · G · [α · max R + (1 − α) · mean R]} |
| Agreement | G = 0.8 + 0.3 A, &nbsp; A = 0.7 D + 0.3 K |
| Plant | T<sub>P</sub> = min{1, B · (0.75 · max T + 0.25 · Σ W T)}, &nbsp; **HI = 1 − T<sub>P</sub>** |
| Indicators | Q = mean stated confidence, &nbsp; U = max (1 − A) |

All coefficients are defined in [`aivs3/tomato_threat_scoring.py`](aivs3/tomato_threat_scoring.py) and
written to the `Scoring_Config` sheet of every output workbook.

---

## 🌱 Dataset: Tomato-VS3

<!-- replace # with the Google Drive link -->
<p align="center">
  <a href="#"><img src="https://img.shields.io/badge/Download-Google%20Drive-4285F4?logo=googledrive&logoColor=white&style=for-the-badge" alt="Download from Google Drive"></a>
</p>
<img width="772" height="386" alt="image" src="https://github.com/user-attachments/assets/f38aa1d0-54f7-44ad-b493-5e63408bd787" />

| | |
|:--|:--|
| **Plants** | 50 tomato stems (C1-001 to C1-050), commercial greenhouse, UAE |
| **Sessions** | 4 (03, 13, 17 and 26 February 2026) |
| **Protocol** | 9 images per stem per session: High / Mid / Low canopy × views A, B, C |
| **Images** | 2,145 in total; 1,773 in the four-session temporal set |
| **Annotations** | health status, disease category, disease, severity, confidence, visible symptoms, reasoning (expert agronomists) |
| **Detection labels** | leaf bounding boxes, 70 / 30 train / validation split |

<p align="center">
  <img width="1634" height="797" alt="image" src="https://github.com/user-attachments/assets/4f55e462-dcba-4022-89bc-5a189e1904a4" />
  <br>
  <sub><b>One plant across four sessions.</b> Each session contributes nine canopy-stratified leaf images.</sub>
</p>

Download the dataset and place it in `data/`. The folder layout, file naming convention and annotation
columns are described in [`data/README.md`](data/README.md).

---

## 📊 Results

### VLM benchmark (2,145 images)

<div align="center">

| Model | Health | Category | Disease | Severity | Confidence | ROUGE-L | Cosine | Rank |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| **GPT-5.2** | **87.43** | **76.54** | **66.25** | 77.84 | 66.06 | **0.330** | **0.308** | **1** |
| Gemini Flash Lite 3.1 | 84.68 | 68.16 | 57.77 | **78.07** | **69.51** | 0.243 | 0.193 | 2 |
| GPT-5.1 | 77.19 | 64.39 | 59.54 | 70.02 | 61.41 | 0.307 | 0.273 | 3 |
| Gemini Flash Lite 2.5 | 86.55 | 53.40 | 47.02 | 74.30 | 60.52 | 0.210 | 0.171 | 4 |
| GPT-4.1 | 79.61 | 57.68 | 52.56 | 71.88 | 53.58 | 0.253 | 0.234 | 5 |
| Gemini Flash 2.5 | 85.66 | 57.36 | 45.20 | 70.67 | 56.01 | 0.234 | 0.195 | 6 |
| GPT-4o | 77.93 | 60.66 | 49.67 | 71.37 | 56.33 | 0.155 | 0.162 | 7 |
| Claude Sonnet 4.6 | 80.40 | 36.03 | 27.42 | 52.00 | 59.78 | 0.219 | 0.219 | 8 |
| Claude Sonnet 4.0 | 77.09 | 55.91 | 40.08 | 66.15 | 53.82 | 0.226 | 0.200 | 9 |
| Claude Haiku 4.5 | 71.93 | 43.16 | 38.31 | 63.73 | 53.77 | 0.206 | 0.175 | 10 |

</div>

<sub>Accuracy (%) against the agronomist annotation. ROUGE-L and cosine similarity compare the model's visible
symptoms with the agronomist's. Leaf detection: YOLOv11-L reaches mAP@50 = 0.993 and mAP@50-95 = 0.932.</sub>

<details>
<summary><b>Qualitative comparison: one leaf, ten models</b></summary>
<br>
<p align="center">
  <img src="assets/fig6_qualitative.jpg" width="95%" alt="Agronomist vs VLM outputs">
</p>
</details>

### Health Index over time

<p align="center">
  <img width="1804" height="492" alt="image" src="https://github.com/user-attachments/assets/e9fc603d-0a62-4010-86bd-f6a89fcfd2fd" />

  <br>
  <sub>Mean Health Index fell from <b>0.789</b> (Week 1) to <b>0.685</b> (Week 4). The heatmap shows the
  trajectory of every plant, separating stable, declining, recovering and volatile stems.</sub>
</p>

---

## ⚙️ Installation

```bash
git clone https://github.com/<user>/AIVS3.git
cd AIVS3
conda env create -f environment.yml
conda activate aivs3
```

With pip only: `pip install -r requirements.txt && pip install -e .`
For GPU training of the detector, install the PyTorch build that matches your CUDA version
([pytorch.org](https://pytorch.org/get-started/locally/)) first.

**API keys** are needed only for VLM inference (step 3): copy `.env.example` to `.env` and add your keys.
`.env` is git-ignored.

---

## 🚀 Quick Start

Compute the Health Index and the temporal trajectories from the agronomist annotations. No API keys or GPU
are needed.

```bash
python scripts/06_score_health_index.py --input data/Autonomous_Scouting_Dataset.xlsx \
       --sheets Week_01 Week_02 Week_03 Week_04 --source annotation --name Agronomist
python scripts/07_temporal_analysis.py --input outputs/health_index/Agronomist_Health_Index.csv
```

The same steps, with figures, are in
[`notebooks/01_health_index_quickstart.ipynb`](notebooks/01_health_index_quickstart.ipynb).

---

## 🔁 Full Pipeline

| Step | Script | Output |
|:-:|:--|:--|
| 1 | `01_prepare_images.py rename / collect / resize` | VS3-named images in `data/images` |
| 2a | `02a_train_yolo.py --config configs/yolo.yaml` | leaf detector weights and validation metrics |
| 2b | `02b_detect_and_crop.py --weights <best.pt>` | primary-leaf crops in `data/crops` |
| 3 | `03_run_vlm_benchmark.py --input crop` | `outputs/vlm_raw/crop/<model>.jsonl` |
| 4 | `04_build_results_workbook.py --jsonl outputs/vlm_raw/crop` | `outputs/VLM_Results.xlsx` |
| 5 | `05_evaluate_vlms.py` | benchmark metrics in `outputs/evaluation/` |
| 6 | `06_score_health_index.py` | Health Index workbooks in `outputs/health_index/` |
| 7 | `07_temporal_analysis.py` | trajectories and figures in `outputs/temporal/` |

All scripts are in [`scripts/`](scripts) and document their options with `--help`.

<details>
<summary><b>Example commands</b></summary>

```bash
# 2. leaf detection
python scripts/02a_train_yolo.py --config configs/yolo.yaml
python scripts/02b_detect_and_crop.py --images data/images --out data/crops \
       --weights outputs/detection/yolo11l_leaf/weights/best.pt

# 3. VLM inference (all ten models, or a subset; runs resume automatically)
python scripts/03_run_vlm_benchmark.py --input crop
python scripts/03_run_vlm_benchmark.py --input full --models GPT_5.2 Sonnet_4.6
python scripts/03_run_vlm_benchmark.py --input crop --limit 5          # smoke test

# 4-5. benchmark evaluation
python scripts/04_build_results_workbook.py --jsonl outputs/vlm_raw/crop
python scripts/05_evaluate_vlms.py

# 6. Health Index from every model's predictions
python scripts/06_score_health_index.py --input outputs/VLM_Results.xlsx --source predicted --all-sheets
```

All models receive the same prompt ([`configs/prompts`](configs/prompts)) and image. Temperature is 0 for
models that accept it; reasoning models use a reasoning-effort setting instead
([`configs/models.yaml`](configs/models.yaml)).

</details>

<details>
<summary><b>Repository structure</b></summary>

```
AIVS3/
├── aivs3/                          Python package
│   ├── tomato_threat_scoring.py    Health Index
│   ├── evaluation.py               VLM benchmark metrics
│   ├── temporal.py                 trajectories and temporal figures
│   ├── vlm.py                      prompt, API clients and parallel runner
│   ├── detection.py                primary-leaf selection and cropping
│   └── workbook.py                 results workbook (annotations + predictions)
├── scripts/                        pipeline steps 01-07
├── configs/                        models.yaml, yolo.yaml, prompts/
├── notebooks/                      quick start and bounding-box visualisation
├── tests/                          unit tests (pytest)
├── data/README.md                  dataset layout and column schema
└── environment.yml · requirements.txt · pyproject.toml
```

Run the unit tests with `pytest`.

</details>

---

## 📝 Citation

If you use the code or the Tomato-VS3 dataset, please cite:

```bibtex
@article{nasir2026aivs3,
  title   = {{AI-VS3} (AI-Assisted Vertical Stem Stratified Scouting): A Temporal Multimodal
             Framework for Greenhouse Tomato Plant Health Assessment},
  author  = {Nasir, Muhammad Fahad and Rehman, Mobeen Ur and Shafay, Muhammad and
             Hussain, Irfan and Abdulrahman, Yusra},
  journal = {Computers and Electronics in Agriculture},
  year    = {2026},
  doi     = {}
}
```

## 📄 License

The code is released under the [MIT License](LICENSE). The dataset is distributed under its own license.

## 🙏 Acknowledgment

This research was funded by Khalifa University of Science and Technology through the
Silal: Mobile application strawberry disease inspection project (KU-EXT-8475000026-2025).
