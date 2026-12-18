def group_similarity(fea1, fea2, num_groups):
    B, C, H, W = fea1.shape
    assert C % num_groups == 0
    channels_per_group = C // num_groups
    cost = (fea1 * fea2).view([B, num_groups, channels_per_group, H, W]).mean(dim=2)
    assert cost.shape == (B, num_groups, H, W)
    return cost


def stereo_cost_volume(refimg_fea, targetimg_fea, maxdisp, num_groups, mindisp=0):
    B, C, H, W = refimg_fea.shape
    num_disp = maxdisp - mindisp
    if num_disp <= 0:
        raise ValueError(
            f"Invalid disparity range: mindisp={mindisp}, maxdisp={maxdisp}"
        )
    volume = refimg_fea.new_zeros([B, num_groups, num_disp, H, W])
    for d in range(mindisp, maxdisp):
        idx = d - mindisp
        if d > 0:
            volume[:, :, idx, :, d:] = group_similarity(
                refimg_fea[:, :, :, d:],
                targetimg_fea[:, :, :, :-d],
                num_groups,
            )
        elif d < 0:
            shift = -d
            volume[:, :, idx, :, :-shift] = group_similarity(
                refimg_fea[:, :, :, :-shift],
                targetimg_fea[:, :, :, shift:],
                num_groups,
            )
        else:
            volume[:, :, idx, :, :] = group_similarity(
                refimg_fea, targetimg_fea, num_groups
            )
    volume = volume.contiguous()
    return volume
