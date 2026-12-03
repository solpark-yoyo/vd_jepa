"""B9 loss registry: 이름 → Loss class (train.py --loss). 모든 loss 는 같은 L_base·data·step·seed 를 쓰고 보조 항만 다르다 (base.py)."""
from utils_local.lora_train.losses.aprx_vjs import AprxVjsLoss
from utils_local.lora_train.losses.base import BaseLoss, Loss
from utils_local.lora_train.losses.motion import OursTransLoss, PgmlLoss, PgmlTransLoss, PgmlWoRotLoss, PgmlWoScaleLoss, PgmlWoTransLoss
from utils_local.lora_train.losses.repa import RepaLoss
from utils_local.lora_train.losses.vjs_draft import VjsDraftLoss
from utils_local.lora_train.losses.vjs_dpo import VjsDpoLoss
from utils_local.lora_train.losses.vjs_rw import VjsRwContrastiveLoss, VjsRwLoss

REGISTRY = {"base": BaseLoss, "aprx_vjs_loss": AprxVjsLoss, "repa": RepaLoss, "vjs_rw": VjsRwLoss,
            "vjs_rw_contrastive": VjsRwContrastiveLoss, "vjs_draft": VjsDraftLoss,
            "vjs_dpo": VjsDpoLoss, "pgml_loss": PgmlLoss, "pgml_trans_loss": PgmlTransLoss, "ours_trans_loss": OursTransLoss,
            "pgml_wo_trans": PgmlWoTransLoss, "pgml_wo_rot": PgmlWoRotLoss, "pgml_wo_scale": PgmlWoScaleLoss}
ALIASES = {"aprx_vjs": "aprx_vjs_loss", "videorepa": "repa"}


def get(name):
    name = ALIASES.get(name, name)
    if name not in REGISTRY:
        raise KeyError(f"loss {name!r} 없음 (있는 것: {', '.join(REGISTRY)})")
    return REGISTRY[name]


__all__ = ["REGISTRY", "ALIASES", "get", "Loss"]
