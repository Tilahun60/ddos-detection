# Fixing TensorFlow DLL Error on Windows

## Error Message
```
ImportError: DLL load failed while importing _pywrap_tensorflow_internal
```

## Solution 1: Install Microsoft Visual C++ Redistributable (Recommended)

1. Download and install **Microsoft Visual C++ Redistributable 2015-2022**:
   - 64-bit: https://aka.ms/vs/17/release/vc_redist.x64.exe
   - 32-bit: https://aka.ms/vs/17/release/vc_redist.x86.exe

2. Restart your computer after installation

3. Try running the code again:
   ```bash
   python main.py
   ```

## Solution 2: Reinstall TensorFlow

If Solution 1 doesn't work, reinstall TensorFlow:

```bash
pip uninstall tensorflow
pip install tensorflow==2.13.0
```

## Solution 3: Use TensorFlow 2.10 or 2.11 (Alternative)

If TensorFlow 2.13 doesn't work, try an older version:

```bash
pip uninstall tensorflow
pip install tensorflow==2.11.0
```

Then update `requirements.txt` to use `tensorflow==2.11.0`

## Solution 4: Run ML Models Only (Without Deep Learning)

If TensorFlow continues to cause issues, you can run only the Machine Learning models:

```bash
python ml_only.py
```

This will skip the Deep Learning models and only run:
- SVM
- Decision Tree
- KNN
- XGBoost

## Solution 5: Use CPU-Only TensorFlow

Try installing the CPU-only version:

```bash
pip uninstall tensorflow
pip install tensorflow-cpu==2.13.0
```

## Verification

After applying a solution, test TensorFlow:

```bash
python -c "import tensorflow as tf; print(f'TensorFlow version: {tf.__version__}')"
```

If this works without errors, TensorFlow is properly installed.

