# Quick Start Guide

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

## Step 2: Prepare Dataset

1. Download the **DDoS SDN dataset** from Kaggle
2. Place it in the project directory as `ddos_sdn_dataset.csv`
3. Ensure the dataset has:
   - 23 features (columns)
   - A target column named `label` (or update `TARGET_COL` in `main.py`)
   - Binary labels: 0 for benign, 1 for malign

### Expected Dataset Format

The dataset should have the following structure:
- **Rows**: ~104,345 (as per thesis)
- **Features**: 23 columns
- **Target**: One column named `label` with values 0 (benign) or 1 (malign)

Example:
```
feature1, feature2, ..., feature23, label
0.123, 0.456, ..., 0.789, 0
0.234, 0.567, ..., 0.890, 1
...
```

## Step 3: Run the Complete Pipeline

```bash
python main.py
```

This will:
1. Load and preprocess the data
2. Select 19 features using Pearson correlation
3. Train and evaluate ML models (SVM, Decision Tree, KNN, XGBoost)
4. Train and evaluate DL models (FNN, Bi-RNN, LSTM, Transformer)
5. Train the Attention-Based Seq2Seq LSTM model
6. Perform hyperparameter tuning
7. Train the final optimized model
8. Generate all results and visualizations

## Step 4: Check Results

After execution, you'll find:

### CSV Results Files:
- `ml_models_results.csv` - Machine Learning models performance
- `dl_models_results.csv` - Deep Learning models performance
- `learning_rate_tuning.csv` - Learning rate optimization results
- `batch_size_tuning.csv` - Batch size optimization results
- `optimizer_tuning.csv` - Optimizer comparison results
- `final_model_results.csv` - Final optimized model results

### Visualization Files:
- `correlation_matrix.png` - Feature correlation heatmap
- `attention_lstm_training_history.png` - Training curves
- `attention_lstm_confusion_matrix.png` - Confusion matrix
- `final_model_training_history.png` - Final model training curves
- `final_model_confusion_matrix.png` - Final model confusion matrix

### Model File:
- `final_ddos_detection_model.h5` - Saved Keras model (can be loaded for predictions)

## Expected Runtime

- **Data Preprocessing**: 1-2 minutes
- **Feature Selection**: 30 seconds
- **ML Models Training**: 2-5 minutes
- **DL Models Training**: 10-30 minutes (depending on hardware)
- **Attention LSTM Training**: 5-15 minutes
- **Hyperparameter Tuning**: 15-45 minutes
- **Final Model Training**: 5-15 minutes

**Total**: Approximately 40-90 minutes depending on your hardware

## Troubleshooting

### Issue: "Dataset file not found"
**Solution**: Make sure the dataset file is named `ddos_sdn_dataset.csv` and is in the same directory as `main.py`

### Issue: "Column 'label' not found"
**Solution**: Check your dataset column names. Update `TARGET_COL` in `main.py` to match your dataset's target column name.

### Issue: Out of memory errors
**Solution**: Reduce batch size in the code or use a machine with more RAM/GPU memory.

### Issue: Training takes too long
**Solution**: Reduce the number of epochs in the training functions (default is 100).

## Customization

To modify the workflow:

1. **Change number of features**: Update `N_FEATURES` in `main.py` (default: 19)
2. **Change target column**: Update `TARGET_COL` in `main.py` (default: 'label')
3. **Modify hyperparameters**: Edit the values in `hyperparameter_tuning.py` or `main.py`
4. **Add new models**: Extend the classes in `ml_models.py` or `dl_models.py`

## Notes

- All random seeds are set to 42 for reproducibility
- The Transformer model is expected to perform poorly (64.23% accuracy) as noted in the thesis
- The final model should achieve approximately 99.71% accuracy as per the thesis

