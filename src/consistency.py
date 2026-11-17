"""True-label-reliable KL and renderer-visibility-weighted patch consistency."""
import torch
import torch.nn.functional as F
from torch import Tensor


def compute_consistency(clean_logits: Tensor, dirty_logits: Tensor, labels: Tensor, *,
                        reliable: bool = False, clean_tokens: Tensor | None = None,
                        dirty_tokens: Tensor | None = None, influence: Tensor | None = None,
                        patch_size: int = 14) -> dict[str, Tensor]:
    """Average over input images, not reliability mass; detach only clean targets.

    Inputs contain only images that actually received an artifact. Caller scales
    by their fraction of the original batch. Tokens exclude all prefix tokens.
    Influence is renderer opacity/attenuation, not lesion segmentation.
    """
    if (clean_logits.ndim != 2 or dirty_logits.shape != clean_logits.shape or
            clean_logits.shape[0] == 0 or labels.shape != clean_logits.shape[:1]):
        raise ValueError('Expected matching nonempty B,C logits and B labels')
    p = clean_logits.detach().float().softmax(1)
    reliability = p.gather(1, labels[:, None]).squeeze(1)
    weights = reliability if reliable else torch.ones_like(reliability)
    divergence = F.kl_div(dirty_logits.float().log_softmax(1), p, reduction='none').sum(1)
    global_kl = (weights * divergence).mean()
    patch_loss = dirty_logits.float().sum() * 0
    patch_inputs = (clean_tokens, dirty_tokens, influence)
    diagnostics = {}
    if any(x is not None for x in patch_inputs):
        if any(x is None for x in patch_inputs):
            raise ValueError('Provide both patch token tensors and influence together')
        if (clean_tokens.ndim != 3 or dirty_tokens.shape != clean_tokens.shape or
                clean_tokens.shape[0] != len(labels) or influence.ndim != 3 or
                influence.shape[0] != len(labels) or patch_size <= 0):
            raise ValueError('Expected matching B,N,D tokens and B,H,W influence')
        h, w = influence.shape[-2:]
        if h % patch_size or w % patch_size or (h//patch_size)*(w//patch_size) != clean_tokens.shape[1]:
            raise ValueError('Influence dimensions do not match the exact patch grid')
        visibility = 1 - F.avg_pool2d(influence.detach().float().unsqueeze(1), patch_size).flatten(1)
        distance = 1 - F.cosine_similarity(clean_tokens.detach().float(), dirty_tokens.float(), dim=-1)
        visible_mass = visibility.sum(1)
        per_image = (visibility * distance).sum(1) / visible_mass.clamp_min(1e-12)
        weighted_patch = weights * per_image
        patch_loss = weighted_patch.mean()
        diagnostics = {'patch_per_image': weighted_patch.detach(),
                       'visible_fraction': visibility.mean(1)}
    return {'global_kl': global_kl, 'patch_cosine': patch_loss, 'reliability': reliability, **diagnostics}
