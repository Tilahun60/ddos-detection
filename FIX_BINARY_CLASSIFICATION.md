# Fix: Binary Classification Shape Error

## Error Fixed

**Error Message:**
```
ValueError: `logits` and `labels` must have the same shape, received ((None, 2) vs (None, 1)).
```

## Root Cause

The Deep Learning models were configured for 2-class classification (output shape: (None, 2)) but the dataset uses binary classification (labels shape: (None, 1)).

For binary classification, we need:
- **1 output neuron** with sigmoid activation (not 2)
- Labels as single values (0 or 1), not one-hot encoded

## Changes Made

### 1. Updated `dl_models.py`
- Changed `num_classes` default from `2` to `1`
- All models now output 1 value instead of 2
- Fixed FNN data preparation to use correct 2D input (not sequential)

### 2. Updated `attention_lstm.py`
- Changed `num_classes` default from `2` to `1`
- Updated prediction handling to work with 1D outputs

### 3. Updated `hyperparameter_tuning.py`
- Changed `num_classes` default from `2` to `1`

### 4. Updated `main.py`
- Changed all DL model initializations to use `num_classes=1`

## Technical Details

**Before (Wrong):**
```python
layers.Dense(2, activation='sigmoid')  # Output shape: (batch, 2)
```

**After (Correct):**
```python
layers.Dense(1, activation='sigmoid')  # Output shape: (batch, 1)
```

## Status

✅ **FIXED** - All models now correctly configured for binary classification

You can now run:
```bash
python main.py
```

The models should train without shape errors.

