import numpy as np
import torch
import tqdm

from sklearn.metrics import roc_auc_score
from sklearn.metrics import roc_curve


def znorm(scores):
    return (
        scores - scores.mean()
    ) / (
        scores.std() + 1e-8
    )


def search_hpfs_weights(
    model,
    test_dataset,
    hpfs_class,
    device,
    dataset_name
):

    if dataset_name == "ucsd_ped2":
        patch_size = 16
        top_k = 3
    else:
        patch_size = 32
        top_k = 10

    val_size = max(
        1,
        int(0.2 * len(test_dataset))
    )

    subset = torch.utils.data.Subset(
        test_dataset,
        range(val_size)
    )

    loader = torch.utils.data.DataLoader(
        subset,
        batch_size=8,
        shuffle=False,
        num_workers=2
    )

    hpfs = hpfs_class(
        patch_weight=1.0,
        feat_weight=0.0,
        top_k=top_k,
        patch_size=patch_size
    )

    patch_scores = []
    feat_scores = []
    labels = []

    model.eval()

    with torch.no_grad():

        for batch, y in tqdm.tqdm(loader):

            batch = batch.to(device)

            recon, z = model(batch)

            _, z_hat = model(
                recon.detach()
            )

            patch_scores.extend(
                hpfs.patch_score(
                    batch,
                    recon
                )
            )

            diff = (
                z - z_hat
            ).view(
                z.shape[0],
                -1
            )

            feat_scores.extend(
                (
                    diff**2
                )
                .mean(dim=1)
                .cpu()
                .numpy()
            )

            labels.extend(
                y.numpy()
            )

    patch_scores = np.array(patch_scores)
    feat_scores = np.array(feat_scores)
    labels = np.array(labels)

    best_auc = 0.0
    best_pw = 0.5
    best_fw = 0.5

    history = []

    for pw in np.arange(
        0.0,
        1.01,
        0.1
    ):

        pw = round(float(pw), 1)

        fw = round(
            1.0 - pw,
            1
        )

        scores = (
            pw * patch_scores
            +
            fw * feat_scores
        )

        scores = znorm(scores)

        try:

            auc = roc_auc_score(
                labels,
                scores
            )

        except:

            continue

        history.append(
            (
                pw,
                fw,
                auc
            )
        )

        if auc > best_auc:

            best_auc = auc
            best_pw = pw
            best_fw = fw

    return {
        "patch_weight": best_pw,
        "feature_weight": best_fw,
        "best_auc": best_auc,
        "patch_size": patch_size,
        "top_k": top_k,
        "history": history
    }


def evaluate_dataset(
    model,
    test_loader,
    hpfs_class,
    device,
    patch_weight,
    feature_weight,
    patch_size,
    top_k
):

    scorer = hpfs_class(
        patch_weight=patch_weight,
        feat_weight=feature_weight,
        patch_size=patch_size,
        top_k=top_k
    )

    hpfs_scores = []
    mse_scores = []
    labels = []

    model.eval()

    with torch.no_grad():

        for batch, y in tqdm.tqdm(
            test_loader
        ):

            batch = batch.to(device)

            recon, z = model(batch)

            _, z_hat = model(
                recon.detach()
            )

            hpfs_scores.extend(
                scorer.score(
                    batch,
                    recon,
                    z,
                    z_hat
                )
            )

            mse_scores.extend(
                torch.mean(
                    (
                        batch - recon
                    ) ** 2,
                    dim=[
                        1,
                        2,
                        3,
                        4
                    ]
                )
                .cpu()
                .numpy()
            )

            labels.extend(
                y.numpy()
            )

    hpfs_scores = np.array(
        hpfs_scores
    )

    mse_scores = np.array(
        mse_scores
    )

    labels = np.array(
        labels
    )

    auc_hpfs = roc_auc_score(
        labels,
        znorm(hpfs_scores)
    )

    auc_mse = roc_auc_score(
        labels,
        znorm(mse_scores)
    )

    return {
        "auc_hpfs": auc_hpfs,
        "auc_mse": auc_mse,
        "gain": auc_hpfs - auc_mse,
        "labels": labels,
        "hpfs_scores": hpfs_scores,
        "mse_scores": mse_scores
    }


def roc_data(
    labels,
    scores
):

    fpr, tpr, _ = roc_curve(
        labels,
        znorm(scores)
    )

    return fpr, tpr