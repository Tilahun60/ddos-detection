# Enhanced DDoS Attack Detection - Thesis Replication

This repository contains a complete replication of the thesis work: **"Enhanced DDoS Attack Detection of Network Traffic Using Machine Learning and Deep Learning Model"** by Bereket Getachew Tessema.

## Overview

This implementation replicates the entire thesis workflow exactly as described, including:
- Data preprocessing (cleaning, transformation, SMOTE balancing)
- Pearson correlation-based feature selection (19 features from 23)
- Machine Learning models (SVM, Decision Tree, KNN, XGBoost)
- Deep Learning models (FNN, Bi-RNN, LSTM, Transformer)
- Attention-Based Seq2Seq LSTM model (enhanced)
- Hyperparameter tuning (learning rate, batch size, optimizer)
- Final optimized model achieving 99.71% accuracy

## Dataset

The thesis uses the **DDoS SDN dataset** from Kaggle:
- **Size**: 104,345 rows, 23 features
- **Attack Types**: TCP, UDP, and ICMP flood attacks
- **Classes**: Binary classification (benign=0, malign=1)

**Note**: You need to download the dataset and place it in the project directory as `ddos_sdn_dataset.csv`

## Installation

1. Clone or download this repository
2. Install required packages:

```bash
pip install -r requirements.txt
```

## Usage

1. **Prepare your dataset**:
   - Download the DDoS SDN dataset from Kaggle
   - Place it in the project directory as `ddos_sdn_dataset.csv`
   - Ensure the target column is named `label` (or update `TARGET_COL` in `main.py`)

2. **Run the complete pipeline**:

```bash
python main.py
```

This will execute the entire workflow:
- Data preprocessing
- Feature selection
- ML model training and evaluation
- DL model training and evaluation
- Attention-Based Seq2Seq LSTM training
- Hyperparameter tuning
- Final optimized model training

## Project Structure

```
.
├── main.py                      # Main execution script
├── data_preprocessing.py        # Data preprocessing module
├── feature_selection.py         # Pearson correlation feature selection
├── ml_models.py                 # Machine Learning models
├── dl_models.py                 # Deep Learning models
├── attention_lstm.py            # Attention-Based Seq2Seq LSTM
├── hyperparameter_tuning.py     # Hyperparameter tuning module
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## Expected Results

### Machine Learning Models (Table 4.1)
- **XGBoost**: 98.49% accuracy
- **SVM**: 97.44% accuracy
- **Decision Tree**: 96.61% accuracy
- **KNN**: 96.48% accuracy

### Deep Learning Models (Table 4.2)
- **LSTM**: 99.59% accuracy
- **Bi-RNN**: 99.42% accuracy
- **FNN**: 97.82% accuracy
- **Transformer**: 64.23% accuracy

### Final Optimized Model
- **Attention-Based Seq2Seq LSTM**:
  - Accuracy: 99.71%
  - Precision: 99.69%
  - Recall: 99.72%
  - F1-score: 99.68%

### Optimal Hyperparameters
- **Learning Rate**: 0.001
- **Batch Size**: 16
- **Optimizer**: RMSprop

## Output Files

The script generates the following output files:

### Results CSV Files:
- `ml_models_results.csv` - ML models performance
- `dl_models_results.csv` - DL models performance
- `learning_rate_tuning.csv` - Learning rate tuning results
- `batch_size_tuning.csv` - Batch size tuning results
- `optimizer_tuning.csv` - Optimizer tuning results
- `final_model_results.csv` - Final optimized model results

### Visualization Files:
- `correlation_matrix.png` - Pearson correlation heatmap
- `attention_lstm_training_history.png` - Training history
- `attention_lstm_confusion_matrix.png` - Confusion matrix
- `final_model_training_history.png` - Final model training history
- `final_model_confusion_matrix.png` - Final model confusion matrix

### Model File:
- `final_ddos_detection_model.h5` - Saved Keras model

## Key Features

1. **Exact Replication**: All methods and parameters match the thesis exactly
2. **Modular Design**: Each component is in a separate module for easy modification
3. **Comprehensive Evaluation**: All metrics from the thesis are calculated
4. **Visualization**: Training histories and confusion matrices are plotted
5. **Model Persistence**: Final model is saved for future use

## Notes

- The implementation assumes the dataset has a `label` column. If your dataset uses a different column name, update the `TARGET_COL` variable in `main.py`
- Training deep learning models may take significant time depending on your hardware
- The Transformer model is included but expected to perform poorly (64.23% accuracy) as noted in the thesis
- All random seeds are set to 42 for reproducibility

## Citation

If you use this code, please cite the original thesis:

```
Bereket Getachew Tessema. "Enhanced DDoS Attack Detection of Network Traffic 
Using Machine Learning and Deep Learning Model." Master's Thesis, Addis Ababa 
Science and Technology University, September 2024.
```

## License

This code is provided for research and educational purposes.

