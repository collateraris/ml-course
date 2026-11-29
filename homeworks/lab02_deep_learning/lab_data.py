"""Загрузка оригинальных наборов курса. Корень можно задать через GIRAFE_DATA."""

import gzip
import hashlib
import os
from pathlib import Path
import shutil
import struct
import tempfile
import urllib.request
import zipfile
import numpy as np

DATA = Path(os.environ.get("GIRAFE_DATA", "data")).expanduser()
ART = Path("results")
ART.mkdir(exist_ok=True)


def download(path, url, expected, algo="sha256"):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, algo).hexdigest() == expected:
                return path
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with urllib.request.urlopen(url, timeout=120) as inp, tmp_path.open("wb") as out:
            shutil.copyfileobj(inp, out)
        with tmp_path.open("rb") as stream:
            if hashlib.file_digest(stream, algo).hexdigest() != expected:
                raise ValueError(f"Не совпала контрольная сумма {path.name}")
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return path


def digits(name):
    settings = {
        "mnist": (
            "https://ossci-datasets.s3.amazonaws.com/mnist/",
            [
                "f68b3c2dcbeaaa9fbdd348bbdeb94873",
                "d53e105ee54ea40749a09fcbcd1e9432",
                "9fb629c4189551a2d022fa330f9573f3",
                "ec29112dd5afa0611ce80d1b7f02629c",
            ],
        ),
        "fashion": (
            "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
            [
                "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
                "25c81989df183df01b3e8a0aad5dffbe",
                "bef4ecab320f06d8554ea6380940ec79",
                "bb300cfdad3c16e7a12a480ee83cd310",
            ],
        ),
    }
    base, digests = settings[name]
    arrays = []
    files = (
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz",
    )
    for filename, checksum in zip(files, digests):
        path = download(DATA / name / filename, base + filename, checksum, "md5")
        with gzip.open(path, "rb") as f:
            magic, count = struct.unpack(">II", f.read(8))
            if magic == 2051:
                h, w = struct.unpack(">II", f.read(8))
                arr = np.frombuffer(f.read(), dtype=np.uint8).reshape(count, h, w)
            elif magic == 2049:
                arr = np.frombuffer(f.read(), dtype=np.uint8).reshape(count)
            else:
                raise ValueError(f"Неверный формат IDX в {filename}")
            arrays.append(arr.copy())
    return tuple(arrays)


def unpack(path, directory):
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as zf:
        for item in zf.infolist():
            rel = Path(item.filename)
            if not rel.parts or any(p.startswith(".") or p == "__MACOSX" for p in rel.parts):
                continue
            if not (directory / rel).resolve().is_relative_to(directory):
                raise ValueError(item.filename)
            zf.extract(item, directory)


def har_root():
    root = DATA / "har" / "UCI HAR Dataset"
    if not (root / "test" / "subject_test.txt").exists():
        archive = download(
            DATA / "har.zip",
            "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
            "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031",
        )
        unpack(archive, root.parent)
        unpack(root.parent / "UCI HAR Dataset.zip", root.parent)
    return root


def dogs_root():
    root = DATA / "dogs" / "data"
    if not (root / "test" / "1502.jpeg").exists() or not (root / "train" / "49").exists():
        archive = download(
            DATA / "dogs.zip",
            "https://dl.dropboxusercontent.com/s/vgqpz2f1lolxmlv/data.zip",
            "d3e77425d8b939c42a24283b30ed83aee3fad91e50cc5ea61abea83bd110b2ce",
        )
        unpack(archive, root.parent)
    return root


def onegin_text():
    local = Path("corpus") / "onegin.txt"
    url = "https://raw.githubusercontent.com/collateraris/ml-course/23s_dd_ml/23s_dd_ml/homeworks/hw09_poetry/onegin.txt"
    path = local if local.is_file() else DATA / "onegin.txt"
    path = download(path, url, "2990bb79495c017175794596e9b5f98e9e10cf569197e4c561bdd9a2853fb948")
    return path.read_text(encoding="utf-8").replace("\t\t", "").lower()
