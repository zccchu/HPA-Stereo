import torch


def make_optimizer(model, cfg):
    base_lr = cfg.SOLVER.BASE_LR
    backbone_lr_decay = cfg.SOLVER.BACKBONE_LR_DECAY
    backbone_weight_decay = cfg.SOLVER.BACKBONE_WEIGHT_DECAY
    weight_decay_norm = cfg.SOLVER.WEIGHT_DECAY_NORM
    norm_module_types = (
        torch.nn.BatchNorm2d,
        torch.nn.InstanceNorm2d,
        torch.nn.LayerNorm,
    )
    params = []
    params_norm = []
    param_backbone_relative_position_bias_table_norm = []
    param_relative_position_enc_table_norm = []
    params_backbone = []
    params_offset = []
    memo = set()
    for module_name, module in model.named_modules():
        for module_param_name, value in module.named_parameters(recurse=False):
            if not value.requires_grad:
                continue
            # Avoid duplicating parameters
            if value in memo:
                continue
            memo.add(value)

            full_param_name = f"{module_name}.{module_param_name}"
            if full_param_name.startswith("image_encoder.backbone"):
                if "relative_position_bias_table" in f"{module_param_name}":
                    param_backbone_relative_position_bias_table_norm.append(value)
                else:
                    params_backbone.append(value)
            elif "sampling_offsets" in f"{module_name}":
                params_offset.append(value)
            elif "relative_position_enc_table" in f"{module_param_name}":
                param_relative_position_enc_table_norm.append(value)
            elif (
                isinstance(module, norm_module_types) and weight_decay_norm is not None
            ):
                params_norm.append(value)
            else:
                params.append(value)
    ret = []
    if len(params) > 0:
        ret.append({"params": params, "lr": base_lr})
    if len(params_offset) > 0:
        ret.append({"params": params_offset, "lr": base_lr * 0.1})
    if len(params_norm) > 0:
        ret.append(
            {"params": params_norm, "lr": base_lr, "weight_decay": weight_decay_norm}
        )
    if len(params_backbone) > 0:
        ret.append(
            {
                "params": params_backbone,
                "lr": base_lr * backbone_lr_decay,
                "weight_decay": backbone_weight_decay,
            }
        )
    if len(param_backbone_relative_position_bias_table_norm) > 0:
        ret.append(
            {
                "params": param_backbone_relative_position_bias_table_norm,
                "lr": base_lr * backbone_lr_decay,
                "weight_decay": 0.0,
            }
        )
    if len(param_relative_position_enc_table_norm) > 0:
        ret.append(
            {
                "params": param_relative_position_enc_table_norm,
                "lr": base_lr,
                "weight_decay": 0.0,
            }
        )
    adamw_args = {"params": ret, "weight_decay": cfg.SOLVER.WEIGHT_DECAY}
    return torch.optim.AdamW(**adamw_args)
