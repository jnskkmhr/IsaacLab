"""Download model_19999.pt of the three runs compared in the gait audit."""
import sys

import wandb

api = wandb.Api(timeout=60)
RUNS = {
    "ral26_flat": "jnskkmr/gm_loco_ral/340z8j7q",
    "ref_rough": "jnskkmr/g1_29dof_contact_benchmark/6t0h2ud8",
    "ref_flat": "jnskkmr/g1_29dof_contact_benchmark/u4za5id6",
}
for name, path in RUNS.items():
    api.run(path).file("model_19999.pt").download(root=f"{sys.argv[1]}/{name}", replace=True)
    print("downloaded", name)
