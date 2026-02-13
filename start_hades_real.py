import argparse
import os
import time
import numpy as np
import torch
from torchvision import datasets, transforms
from scipy import fftpack as fft

from hades import Hades, hp_grid, misc
from hades.misc import plot_filt, plot


def import_dataset(name, data_dir, download=False):
    if name == "mnist":
        dataset = datasets.MNIST(
            root=data_dir, download=download, train=True, transform=transforms.ToTensor()
        )
    elif name == "fmnist":
        dataset = datasets.FashionMNIST(
            root=data_dir, download=download, train=True, transform=transforms.ToTensor()
        )
    else:
        raise ValueError("dataset must be 'mnist' or 'fmnist'")

    X = []
    z = []
    for item in dataset:
        X.append(np.array(item[0]))
        z.append(item[1])
    X = np.concatenate(X, axis=0)
    z = np.array(z)
    return X, z


def split_by_class(X, z):
    classes = np.sort(list(set(z)))
    inds_cls = [np.nonzero(z == i)[0] for i in classes]
    X_split = [X[item] for item in inds_cls]
    return X_split, classes


def dct(X, dct_thr):
    X_dct = fft.dctn(X, axes=(1, 2))
    X_dct = X_dct[:, :dct_thr, :dct_thr]
    X_flat = X_dct.reshape(X_dct.shape[0], dct_thr * dct_thr)
    return X_flat


def process_input(X, z, dct_thr):
    X_d = dct(X, dct_thr)
    X_sp, classes = split_by_class(X, z)
    X_dsp, _ = split_by_class(X_d, z)
    return {"X_d": X_d, "X_sp": X_sp, "X_dsp": X_dsp, "classes": classes}


def runthrough(X_img, z, dct_thr, classes, hp=None, train_prop=1.0, use_manifold_check=True):
    processed_input = process_input(X_img, z, dct_thr)
    X_dsp = processed_input["X_dsp"]

    clfs = [Hades() for _ in classes]
    for i in classes:
        clfs[i].fit(X_dsp[i], hp=hp, probe_prop=train_prop)

    scores = [clfs[i].score_samples(X_dsp[i]) for i in classes]
    if not use_manifold_check:
        for i in classes:
            clfs[i].supc_output = {"verdict": False}

    return {
        "processed_input": processed_input,
        "clfs": clfs,
        "scores": scores,
    }


def gallery_extreme(X_img, X_dsp, scores, classes, n_ext, out_dir, fig_name):
    n_classes = classes.size
    nrows = n_classes
    ncols = 2 * n_ext

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(nrows=nrows, ncols=ncols)
    fig.set_size_inches(1.5 * ncols, 1.5 * nrows)
    plt.subplots_adjust(wspace=0.1, hspace=0.3, top=0.95)

    for i in range(nrows):
        for j in range(ncols):
            ax[i, j].set_xticks([])
            ax[i, j].set_yticks([])

    for i in range(nrows):
        X = X_dsp[i]
        sco = scores[i]
        inds_sort = np.argsort(sco).astype(int)
        inds_high = inds_sort[-n_ext:]
        inds_low = inds_sort[:n_ext]

        imgs_high = X_img[i][inds_high]
        imgs_low = X_img[i][inds_low]
        scores_high = sco[inds_high]
        scores_low = sco[inds_low]
        for j in range(n_ext):
            ax[i, j].imshow(imgs_low[j], cmap="gray")
            ax[i, j].set_title(f"{scores_low[j]:.3f}", fontsize=16, pad=2)
            ax[i, j + n_ext].imshow(imgs_high[j], cmap="gray")
            ax[i, j + n_ext].set_title(f"{scores_high[j]:.3f}", fontsize=16, pad=2)

    os.makedirs(out_dir, exist_ok=True)
    plt.savefig(os.path.join(out_dir, f"{fig_name}.pdf"))
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Run HADes on MNIST/FashionMNIST.")
    parser.add_argument("dataset", choices=["mnist", "fmnist"])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--dct-thr", type=int, default=10)
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--t", type=float, default=0.9, help="PCA threshold (pca_thr).")
    parser.add_argument("--a", type=float, default=0.5, help="Kernel alpha (ker_alpha).")
    parser.add_argument("--train-prop", type=float, default=1.0)
    parser.add_argument("--n-ext", type=int, default=5)
    parser.add_argument("--out-dir", default="output_txt")
    parser.add_argument(
        "--no-manifold-check",
        action="store_true",
        help="Disable manifold-hypothesis shortcut in scoring.",
    )
    args = parser.parse_args()

    X_img, z = import_dataset(args.dataset, args.data_dir, download=args.download)
    start_time = time.perf_counter()
    classes = np.arange(10)
    hp = hp_grid(k=args.k, pca_thr=args.t, ker_alpha=args.a)
    output = runthrough(
        X_img,
        z,
        args.dct_thr,
        classes,
        hp=hp,
        train_prop=args.train_prop,
        use_manifold_check=not args.no_manifold_check,
    )

    X_sp = output["processed_input"]["X_sp"]
    X_dsp = output["processed_input"]["X_dsp"]
    scores = output["scores"]
    timestamp_now = misc.timestamp()
    fig_name = f"{args.dataset.upper()}_{timestamp_now}"
    gallery_extreme(X_sp, X_dsp, scores, classes=classes, n_ext=args.n_ext, out_dir=args.out_dir, fig_name=fig_name)

    elapsed_seconds = time.perf_counter() - start_time
    print(f"Runtime: {elapsed_seconds:.2f} seconds")


if __name__ == "__main__":
    main()
