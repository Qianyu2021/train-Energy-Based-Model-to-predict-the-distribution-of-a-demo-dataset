import numpy as np
import matplotlib.pyplot as plt


def display(images, n=10, size=(20, 3), cmap="gray_r", as_type="float32", save_to=None):
    """
    Displays n random images from the supplied array of images.
    Handles images normalized to either [0, 255] or [-1, 1].
    """
    if images.max() > 1.0:
        images = (images / 255.0).astype(as_type)
    elif images.min() < 0.0:
        images = ((images + 1.0) / 2.0).astype(as_type)

    plt.figure(figsize=size)
    n = min(n, images.shape[0])
    for i in range(n):
        plt.subplot(1, n, i + 1)
        plt.imshow(np.squeeze(images[i]), cmap=cmap)
        plt.axis("off")

    if save_to:
        plt.savefig(save_to)
        print(f"\nSaved to {save_to}")

    plt.show()


def sample_batch(dataset):
    """
    Pulls one batch out of a tf.data.Dataset and returns it as a numpy array.
    """
    batch = dataset.take(1).get_single_element()
    if isinstance(batch, tuple):
        batch = batch[0]
    return batch.numpy()
