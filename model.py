"""CPU model loading and patch inference."""
from pathlib import Path

import albumentations as A
import torch
from cellseg_models_pytorch.models.cellpose.cellpose_unet import cellpose_nuclei
from cellseg_models_pytorch.postproc.functional.cellpose.cellpose import (
    post_proc_cellpose,
)
from cellseg_models_pytorch.transforms.albu_transforms import MinMaxNormalization

CKPT = Path(__file__).resolve().parent / "models" / "best.pt"
DEVICE = "cpu"
TRANSFORM = A.Compose([MinMaxNormalization(p=1.0)])

def load_model():
    model = cellpose_nuclei(
        n_nuc_classes=2, enc_name="efficientnet_b3", enc_pretrain=False
    )
    model.load_state_dict(torch.load(CKPT, map_location="cpu")["model"])
    model.to(DEVICE)
    model.eval()
    return model

@torch.inference_mode()
def predict(model, img_rgb):
    img_norm = TRANSFORM(image=img_rgb)["image"]
    tensor = torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    out = model(tensor)
    type_prob = torch.softmax(out["nuc"].type_map, dim=1)
    fg_prob = type_prob[0, 1].cpu().numpy()
    flow = out["nuc"].aux_map[0].cpu().numpy()
    instances = post_proc_cellpose(fg_prob > 0.5, flow, min_size=0)
    return instances

