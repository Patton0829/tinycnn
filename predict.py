"""Diagnose PNG test images using a saved lightweight CNN."""

import os

from threadpoolctl import threadpool_limits

from artifacts import run_prediction
from common import load_validation
from train import IMAGE_SIZE


def predict(model_path, pixels):
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    model = tf.keras.models.load_model(model_path, compile=False)
    with threadpool_limits(limits=2):
        return model.predict(pixels[..., None], batch_size=64, verbose=0)


if __name__ == "__main__":
    run_prediction("tinycnn", IMAGE_SIZE, predict, load_validation)
