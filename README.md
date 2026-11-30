# CROWDFLOW: CROWD FLOW PREDICTION AND SIMULATION

### Deep Learning-Based Crowd Trajectory Prediction with Social Interaction and Social Force Integration

## 1. PROJECT OVERVIEW

CrowdFlow is a crowd trajectory prediction and simulation project designed to model pedestrian movement and analyze crowd interactions. The project explores deep learning approaches alongside social interaction and Social Force integration to improve crowd trajectory prediction and simulation.

The project uses pedestrian trajectory datasets from the ETH and UCY benchmarks and evaluates different prediction approaches across multiple scenes.

## 2. PROJECT OBJECTIVES

- Develop a baseline pedestrian trajectory prediction model.
- Implement a Spatio-Temporal Graph Attention Network (ST-GAT).
- Integrate Social Force mechanisms into trajectory prediction.
- Compare baseline and improved prediction approaches.
- Evaluate prediction performance across multiple pedestrian scenes.
- Analyze crowd movement and social interactions through simulation.

## 3. MODELS AND APPROACHES

### Baseline LSTM-CVAE

A baseline trajectory prediction approach using Long Short-Term Memory networks and Conditional Variational Autoencoders.

### ST-GAT

A Spatio-Temporal Graph Attention Network that models temporal movement patterns and interactions between pedestrians.

### ST-GAT with Social Force Integration

An enhanced approach incorporating Social Force mechanisms to represent pedestrian interactions and socially influenced movement.

## 4. DATASETS

The project uses pedestrian trajectory datasets from:

- ETH
- Hotel
- Students03
- Zara01
- Zara02

The datasets contain pedestrian trajectory information and associated scene data.

## 5. PROJECT STRUCTURE

```text
CrowdFlow/
│
├── app.py
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── Baseline_LSTM_CVAE/
│   ├── Baseline_LSTM_CVAE_Absolute/
│   ├── Baseline_LSTM_CVAE_Relative/
│   ├── STGAT/
│   └── STGAT_Social_Force/
│
├── notebooks/
│   ├── 01_CrowdFlow_Dataset_Preparation.ipynb
│   ├── 02_CrowdFlow_Baseline_LSTM_CVAE.ipynb
│   ├── 03_CrowdFlow_STGAT_Model.ipynb
│   └── 04_CrowdFlow_Social_Force_Integration.ipynb
│
├── report/
├── results/
├── requirements.txt
└── README.md
```

## 6. TECHNOLOGIES USED

- Python
- PyTorch
- Jupyter Notebook
- NumPy
- Pandas
- Matplotlib
- Deep Learning
- Graph Neural Networks
- Trajectory Prediction
- Social Force Modelling

## 7. INSTALLATION AND SETUP

Clone the repository:

```bash
git clone https://github.com/sai-sanjana-d00/CrowdFlow.git
cd CrowdFlow
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python app.py
```

Note: Dataset availability and the required trained model files are necessary for the corresponding application and notebook workflows.

## 8. EXPERIMENTAL RESULTS

The repository includes:

- Baseline model evaluation results.
- ST-GAT evaluation results.
- Social Force integration comparisons.
- Scene-level evaluation outputs.
- Training histories and experimental summaries.

Refer to the `results/` directory for the generated evaluation files.

## 9. DOCUMENTATION

Project reports and phase-wise documentation are available in the `report/` directory.

Implementation notebooks are available in the `notebooks/` directory.

## 10. REPOSITORY

GitHub: [CrowdFlow Repository](https://github.com/sai-sanjana-d00/CrowdFlow)

---

**Project: CrowdFlow**

**Repository: sai-sanjana-d00/CrowdFlow**