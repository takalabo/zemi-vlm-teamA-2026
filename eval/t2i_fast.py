"""Inference only. Import with the A-team repository on sys.path."""
import re
import torch
from data import sequences as S
from data.shapes import to_uint8

def caption_score(model, tok, ids, caption):
    bos = torch.tensor([tok.bos, tok.i2t, tok.boi], device=ids.device).expand(ids.shape[0], -1)
    eoi = torch.tensor([tok.eoi], device=ids.device).expand(ids.shape[0], -1)
    target = tok.encode_text(caption) + [tok.eos]
    target_len = len(target)
    target_t = torch.tensor(target, device=ids.device).expand(ids.shape[0], -1)
    seq = torch.cat([bos, ids, eoi, target_t], dim=1)
    logits, _ = model(seq)
    loss = torch.nn.functional.cross_entropy(logits[:, -target_len-1:-1].transpose(1, 2), target_t, reduction='none')
    return -loss.mean(dim=1)

@torch.inference_mode()
def generate(vq, model, tok, caption):
    """Return one RGB array. Use eval-mode models and set the seed in the caller."""
    count = len(re.findall(r'\b(?:a|an)\b', caption.lower()))
    k = {1: 16, 2: 128}.get(count, 256)
    prefix = torch.tensor([S.t2i_prompt(tok, caption)], device=next(model.parameters()).device)
    ids = model.generate(prefix.expand(k, -1), vq.tokens_per_image, temperature=0.6,
                         cfg_scale=1.0, allowed=(tok.img_offset, tok.vocab_size))
    scores, idx = caption_score(model, tok, ids, caption).topk(16)
    images = vq.decode(ids[idx] - tok.img_offset)
    # Score the rendered candidates again after rounding to the output pixel grid.
    codes = vq.encode(((images + 1) * 127.5).round() / 127.5 - 1) + tok.img_offset
    rank = scores + caption_score(model, tok, codes, caption)
    return to_uint8(images.index_select(0, rank.argmax().view(1)))[0]
