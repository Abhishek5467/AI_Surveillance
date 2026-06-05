from src.model import Conv3DAutoencoder
from src.hpfs import HPFS
from src.evaluate import (
    search_hpfs_weights,
    evaluate_dataset
)

# load model
model.load_state_dict(torch.load(SAVE_PATH))
model.eval()

# grid search
search = search_hpfs_weights(
    model,
    test_dataset,
    HPFS,
    device,
    CONFIG["test_on"]
)

print(
    f"Optimal Weights -> "
    f"Patch={search['patch_weight']} "
    f"Feature={search['feature_weight']}"
)

# final evaluation
results = evaluate_dataset(
    model,
    test_loader,
    HPFS,
    device,
    search["patch_weight"],
    search["feature_weight"],
    search["patch_size"],
    search["top_k"]
)

print(
    f"HPFS AUC : {results['auc_hpfs']:.4f}"
)

print(
    f"MSE AUC  : {results['auc_mse']:.4f}"
)

print(
    f"GAIN     : {(results['gain']*100):.2f}%"
)