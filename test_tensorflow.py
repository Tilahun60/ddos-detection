"""Test TensorFlow installation"""
try:
    import tensorflow as tf
    print(f"[OK] TensorFlow {tf.__version__} is working!")
    print(f"TensorFlow built with CUDA: {tf.test.is_built_with_cuda()}")
    print(f"GPU available: {len(tf.config.list_physical_devices('GPU')) > 0}")
except Exception as e:
    print(f"[ERROR] TensorFlow not working: {type(e).__name__}")
    print(f"Error message: {str(e)[:200]}")

