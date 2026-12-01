"""Train a small depthwise-separable CNN on grayscale time-frequency images."""

import os

from threadpoolctl import threadpool_limits

from artifacts import publish_model
from common import run_training


IMAGE_SIZE = 64


def train(dataset, epochs, seed, output):
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(seed)
    layer = tf.keras.layers
    model = tf.keras.Sequential([
        layer.Input((IMAGE_SIZE, IMAGE_SIZE, 1)),
        layer.Conv2D(16, 3, strides=2, padding="same", activation="relu"),
        layer.SeparableConv2D(24, 3, strides=2, padding="same"),
        layer.BatchNormalization(),
        layer.Activation("relu"),
        layer.SeparableConv2D(32, 3, strides=2, padding="same"),
        layer.BatchNormalization(),
        layer.Activation("relu"),
        layer.SeparableConv2D(48, 3, strides=2, padding="same"),
        layer.BatchNormalization(),
        layer.Activation("relu"),
        layer.Flatten(),
        layer.Dropout(0.15),
        layer.Dense(len(dataset.classes), activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    class Progress(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            output.log_metrics(logs["accuracy"], logs["loss"], logs["val_accuracy"], logs["val_loss"])

    images = dataset.pixels[..., None]
    training, validation = dataset.training, dataset.validation
    with threadpool_limits(limits=2):
        model.fit(
            images[training], dataset.truth[training],
            validation_data=(images[validation], dataset.truth[validation]),
            epochs=epochs, batch_size=32, callbacks=[Progress()], verbose=0,
        )
        probabilities = model.predict(images, batch_size=64, verbose=0)
        publish_model(output.artifact_root, "tinycnn", dataset.classes, dataset.labels,
                      lambda path: model.save(path, include_optimizer=False))
    return probabilities


if __name__ == "__main__":
    run_training("tinycnn", IMAGE_SIZE, train)
