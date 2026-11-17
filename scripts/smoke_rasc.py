"""Real pretrained DINOv2+LoRA backward, checkpoint roundtrip and tiny trainer smoke.

Only train/val images; tiny smoke metrics are NOT experiment results.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from artifacts import add_artifacts
from consistency import compute_consistency
from eval_ckpt import EvalDataset, load_model
from train import CLASSES, adapter_state, forward_with_tokens


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--split', default=str(ROOT/'data/split.csv'))
    p.add_argument('--out', required=True)
    p.add_argument('--fp16', action='store_true')
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    random.seed(0)
    torch.manual_seed(0)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if args.fp16 and device != 'cuda':
        raise ValueError('fp16 requires CUDA')
    import timm
    from peft import LoraConfig, get_peft_model
    with open(args.split, newline='') as f:
        rows = list(csv.DictReader(f))
    selected = []
    for fold in ('train', 'val'):
        for label in CLASSES:
            selected.append(next(r for r in rows if r['fold'] == fold and r['label'] == label))
    dataset = EvalDataset([(r['image'], r['label']) for r in selected[:2]], args.data)
    clean = torch.stack([dataset[i][0] for i in range(2)]).to(device)
    clean_pil = dataset.pre_tfm(Image.open(Path(args.data)/(selected[0]['image']+'.jpg')).convert('RGB'))
    images, masks = [], []
    montage = Image.new('RGB', (224*3, 224*4))
    for i, kind in enumerate(('hair', 'ruler', 'ink', 'vignette')):
        dirty, mask = add_artifacts(clean_pil, 'heavy', random.Random(i), [kind], return_mask=True)
        montage.paste(clean_pil, (0, i*224))
        montage.paste(dirty, (224, i*224))
        montage.paste(Image.fromarray((mask*255).astype('uint8')).convert('RGB'), (448, i*224))
        ImageDraw.Draw(montage).text((228, i*224+4), kind, fill='white')
        if i < 2:
            images.append(dataset.post_tfm(dirty))
            masks.append(torch.from_numpy(mask))
    # Both dirty views above originate from image0; pair matching clean views.
    clean = clean[:1].expand(2, -1, -1, -1).contiguous()
    dirty = torch.stack(images).to(device)
    influence = torch.stack(masks).to(device)
    labels = torch.full((2,), CLASSES.index(selected[0]['label']), device=device, dtype=torch.long)
    montage.save(out/'mask_preview.png')
    model = get_peft_model(timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=True,
                                             num_classes=8, img_size=224),
                           LoraConfig(r=8, lora_alpha=16, target_modules=['qkv'], modules_to_save=['head'])).to(device)
    opt = torch.optim.AdamW([v for v in model.parameters() if v.requires_grad], lr=.001)
    model.train()
    start = time.time()
    scaler = torch.amp.GradScaler('cuda', enabled=args.fp16)
    # fp16 GradScaler skips initial steps while its scale overflows (standard
    # warmup). Each retry needs a FRESH forward: backward frees the graph.
    for _ in range(10):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device, dtype=torch.float16, enabled=args.fp16):
            logits, tokens = forward_with_tokens(model, clean, True)
            logits_d, tokens_d = forward_with_tokens(model, dirty, True)
            terms = compute_consistency(logits, logits_d, labels, reliable=True,
                                         clean_tokens=tokens, dirty_tokens=tokens_d, influence=influence)
            loss = F.cross_entropy(logits.float(), labels) + F.cross_entropy(logits_d.float(), labels)
            loss = loss + terms['global_kl'] + .1*terms['patch_cosine']
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        grads = {name: value.grad for name, value in model.named_parameters() if value.requires_grad}
        old_scale = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= old_scale:
            break
    else:
        raise AssertionError('GradScaler never took a finite step in 10 attempts')
    if not all(v is not None and torch.isfinite(v).all() for v in grads.values()):
        raise AssertionError('Missing or nonfinite trainable gradient')
    lora_grad = sum(v.abs().sum().item() for k, v in grads.items() if 'lora' in k)
    head_grad = sum(v.abs().sum().item() for k, v in grads.items() if 'modules_to_save' in k)
    if min(lora_grad, head_grad) <= 0:
        raise AssertionError('LoRA and saved head must both receive nonzero gradients')
    model.eval()
    with torch.no_grad():
        expected = model(clean).float()
        extracted, _ = forward_with_tokens(model, clean, True)
        torch.testing.assert_close(expected, extracted.float(), atol=1e-6, rtol=1e-5)
    checkpoint = out/'roundtrip.pt'
    torch.save({'state': adapter_state(model), 'args': {'lora_r':8, 'lora_alpha':16,
                'lora_targets':['qkv']}, 'classes':CLASSES}, checkpoint)
    restored, _ = load_model(str(checkpoint), device)
    with torch.no_grad():
        actual = restored(clean).float()
    torch.testing.assert_close(expected, actual, atol=1e-6, rtol=1e-5)
    evidence = {'real_pretrained_model':True, 'device':device, 'loss':loss.item(),
                'global_kl':terms['global_kl'].item(), 'patch_cosine':terms['patch_cosine'].item(),
                'lora_gradient_l1':lora_grad, 'saved_head_gradient_l1':head_grad,
                'reload_max_abs_error':(actual-expected).abs().max().item(),
                'backward_seconds':time.time()-start}
    del restored, model, opt, grads, clean, dirty, tokens, tokens_d, logits, logits_d, terms, loss
    if device == 'cuda':
        torch.cuda.empty_cache()
    split = out/'smoke_split.csv'
    with split.open('w', newline='') as f:
        writer = csv.DictWriter(f, ['image','label','fold'])
        writer.writeheader()
        writer.writerows({k:r[k] for k in ('image','label','fold')} for r in selected)
    command = [sys.executable, str(ROOT/'src/train.py'), '--run_name','tiny_trainer',
               '--data',args.data,'--split',str(split),'--out',str(out), '--epochs','1',
               '--batch','2','--val_batch','2','--workers','0','--max_steps','2','--accumulate','2',
               '--tau','.5','--lam','1','--patch_weight','.1','--reliable','--art_prob','1']
    if args.fp16:
        command.append('--fp16')
    subprocess.run(command, check=True, env={**os.environ, 'OMP_NUM_THREADS':'4', 'MKL_NUM_THREADS':'4'})
    evidence['tiny_trainer_summary'] = json.loads((out/'tiny_trainer/summary.json').read_text())
    (out/'smoke.json').write_text(json.dumps(evidence, indent=2))
    print(json.dumps(evidence, indent=2), flush=True)


if __name__ == '__main__':
    main()
