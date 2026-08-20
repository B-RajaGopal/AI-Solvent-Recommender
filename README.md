# AI Solvent Recommender: Cheminformatics CLI 🧪💻

A machine learning backend and Unix-style command-line interface (CLI) designed to predict the thermodynamic solubility of solute-solvent pairs. By quantifying the chemical principle of "like dissolves like" through topological molecular fingerprinting, this tool rapidly screens chemical databases to recommend optimal solvents for novel compounds.

## 🎯 Project Objective
Predicting solubility is a critical bottleneck in pharmaceutical manufacturing and chemical synthesis. This project replaces heuristic trial-and-error with a robust computational pipeline. It dynamically fetches molecular structures, computes topological similarities, and utilizes a highly tuned Extreme Gradient Boosting (XGBoost) architecture to predict solubility across varying physical temperatures.

## 📊 Dataset: BigSolDB
The thermodynamic training data is sourced from **BigSolDB**, a comprehensive macroscopic database containing 54,273 experimental solubility values across 830 unique molecules and 138 individual solvents. 
*   **Citation/Download:** [Zenodo Record 6984601](https://zenodo.org/records/6984601)

**Dataset Features:**
*   `SMILES`: SMILES representation of the dissolved compound (Solute).
*   `T,K`: Thermodynamic temperature in Kelvin.
*   `Solubility`: Experimental solubility value (mole fraction).
*   `Solvent`: Trivial/Common name of the solvent.
*   `Source`: Original literature data source.

## 🖥️ Command-Line Interface (CLI)
To provide a frictionless, developer-centric experience, the predictive model is wrapped in a modern, multi-threaded Unix-style terminal application utilizing the `rich` library.

![CLI Interface](CLI_Interface.png)

### Features:
*   **Live API Validation:** Validates and parses user-input SMILES strings instantly.
*   **Dynamic Screening:** Evaluates the target solute against the entire curated solvent database in seconds.
*   **Asynchronous UX:** Features a non-blocking UI with smooth loading animations during matrix computations.

## 🧠 Machine Learning Architecture
To ensure scientific rigor, a massive algorithmic screening was conducted across multiple mathematical families (Linear, Margin-based, Bagging, and Boosting). 

Each architecture underwent rigorous Bayesian hyperparameter optimization via **Optuna** before the final evaluation. The non-linear boosting models significantly outperformed linear assumptions, proving solubility relies on complex, higher-order functional group interactions.

![Algorithmic Performance Comparision](model_comparision.png)

### Champion Model: XGBoost Regressor
The optimized XGBoost model demonstrated exceptional generalization capabilities on the unseen holdout set, completely avoiding overfitting while maintaining a razor-thin error margin.

| Metric | Holdout Performance |
| :--- | :--- |
| **Coefficient of Determination ($R^2$)** | **0.9203** |
| **Root Mean Squared Error (RMSE)** | **0.0300 mol/L** |

## 🧬 Cheminformatics Pipeline
To ensure this pipeline can ingest raw, incomplete laboratory data, it features an automated data engineering layer prior to featurization:
1.  **Automated API Retrieval:** Dynamically queries the **PubChem REST API** to convert common solvent nomenclature into standard Canonical SMILES.
2.  **Molecular Featurization:** Utilizes **RDKit** to translate text-based SMILES into mathematically tractable Morgan Fingerprints (Radius=2, 2048 bits).
3.  **Structural Complementarity:** Computes the **Tanimoto Similarity** index between the solute and solvent to provide the ML architecture with a baseline quantification of shared intermolecular forces.
4.  **Physical Constraints:** Scales and normalizes the target thermodynamic temperature (K) to ensure predictions respect physical liquid-phase boundaries (243.15 K to 403.15 K).

## ⚙️ Usage & Deployment

### 1. Installation
Clone the repository and install the required dependencies (preferably within an isolated virtual environment).
```bash
git clone [https://github.com/B-RajaGopal/AI-Solvent-Recommender.git](https://github.com/B-RajaGopal/AI-Solvent-Recommender.git)
cd AI-Solvent-Recommender
pip install -r requirements.txt
