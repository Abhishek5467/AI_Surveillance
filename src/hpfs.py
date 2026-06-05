import torch
import numpy as np

class HPFS:

    def __init__(
        self,
        patch_weight=0.8,
        feat_weight=0.2,
        top_k=3,
        patch_size=16
    ):
        self.pw = patch_weight
        self.fw = feat_weight
        self.K = top_k
        self.ps = patch_size

    def patch_score(self, x, x_hat):

        B,T,C,H,W = x.shape

        scores = []

        for b in range(B):

            patch_errors = []

            for i in range(0, H-self.ps+1, self.ps):
                for j in range(0, W-self.ps+1, self.ps):

                    p1 = x[b,:,:,i:i+self.ps,j:j+self.ps]
                    p2 = x_hat[b,:,:,i:i+self.ps,j:j+self.ps]

                    err = torch.mean((p1-p2)**2).item()

                    patch_errors.append(err)

            patch_errors.sort(reverse=True)

            scores.append(
                np.mean(
                    patch_errors[:self.K]
                )
            )

        return np.array(scores)

    def feature_score(self, z, z_hat):

        diff = (z-z_hat).view(z.shape[0], -1)

        return (
            (diff**2)
            .mean(dim=1)
            .cpu()
            .numpy()
        )

    def score(self, x, x_hat, z, z_hat):

        patch = self.patch_score(x, x_hat)

        feat = self.feature_score(z, z_hat)

        return self.pw*patch + self.fw*feat