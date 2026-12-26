"""Class evidence on only those pixels that survive a domain mix."""
import torch
import torch.nn.functional as F


def valid_pixels(labels, padding):
    valid = torch.ones_like(labels, dtype=torch.bool)
    height, width = valid.shape[-2:]
    for i, (left, right, top, bottom) in enumerate(padding):
        if min(left, right, top, bottom) < 0 or left + right >= width or top + bottom >= height:
            raise ValueError('Invalid padding')
        valid[i, :top] = False
        valid[i, height - bottom:] = False
        valid[i, :, :left] = False
        valid[i, :, width - right:] = False
    return valid


@torch.no_grad()
def evidence(cls_logits, mask_logits, pseudo, source, pasted, valid):
    """Return per-class support, target counts and indicator of source GT support.

    Use exactly the teacher's interpolation and include no-object in softmax.
    Pixels outside the retained pseudo-label region cannot affect the mask mean.
    """
    n = cls_logits.shape[-1] - 1
    ids = torch.arange(n, device=pseudo.device)[None, :, None, None]
    src = ((source[:, None] == ids) & pasted[:, None]).flatten(2).any(-1)
    region = ((pseudo[:, None] == ids) & (valid & ~pasted)[:, None]).flatten(2).float()
    count = region.sum(-1)
    masks = F.interpolate(mask_logits.float(), size=pseudo.shape[-2:],
                          mode='bilinear', align_corners=False).sigmoid_().flatten(2)
    mean = torch.bmm(masks, region.transpose(1, 2)) / count[:, None].clamp_min(1.)
    support = (mean * cls_logits.float().softmax(-1)[..., :-1]).amax(1).clamp(0., 1.)
    return support, count, src


def class_weights(support, count, src, mode):
    eligible = (count > 0) & ~src
    if mode == 'uniform':
        # Same total positive class weight per batch, no reliability ranking.
        support = ((support * eligible).sum() / eligible.sum().clamp_min(1)).expand_as(support)
    elif mode != 'query':
        raise ValueError(mode)
    weights = torch.where(eligible, support, 1.)
    # No-object must keep its original weight.
    return F.pad(weights, (0, 1), value=1.)
