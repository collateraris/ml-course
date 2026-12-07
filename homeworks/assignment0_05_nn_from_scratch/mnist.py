"""MNIST, исходное разбиение и делитель из HW08 GIRAFE 23f_basic."""
from pathlib import Path
from urllib.request import urlretrieve
from hashlib import sha256
import numpy as np

URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"


def load_dataset(flatten=False):
    path = Path(__file__).resolve().with_name("mnist.npz")
    if not path.exists():
        tmp = path.with_suffix(".part")
        urlretrieve(URL, tmp)
        if sha256(tmp.read_bytes()).hexdigest() != SHA256:
            tmp.unlink()
            raise ValueError("Ошибка проверки скачанного MNIST.")
        tmp.replace(path)
    if sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Файл mnist.npz повреждён. Удалите его и повторите запуск.")
    with np.load(path, allow_pickle=False) as data:
        x, y = data["x_train"], data["y_train"]
        xt, yt = data["x_test"], data["y_test"]
    if flatten:
        x, xt = x.reshape(len(x), -1), xt.reshape(len(xt), -1)
    x, xt = x.astype(np.float32) / 256, xt.astype(np.float32) / 256
    return x[:50000], y[:50000], x[50000:], y[50000:], xt, yt
