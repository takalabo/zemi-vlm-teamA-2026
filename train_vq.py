"""段階1：画像トークナイザ（VQ-GAN）を学習する。

VQ-GAN ＝ VQ-VAE（Encoder・Codebook・Decoder）＋ 学習時だけ使う判定役と知覚損失。
保存する vq.pt は従来の VQ-VAE と同じ形式なので、train_lm.py や eval/v1.py はそのまま読める。

例)
  # 共通データ v1（カさんの dataset_v1.zip）で VQ-GAN を学習
  python train_vq.py --data v1 --dataset /content/drive/MyDrive/dataset_v1.zip
  # 動作確認（短く）
  python train_vq.py --data v1 --dataset ../dataset_v1.zip --steps 50 --disc_start 20
  # 従来の簡易図形・VQ-VAE（比較用）
  python train_vq.py --data baseline --no_gan

出力)
  checkpoints/vq.pt       … Encoder・Codebook・Decoder（チームで共有するのはこれ）
  checkpoints/vq_disc.pt  … 判定役（学習を続けるときだけ使う。共有しなくてよい）
  checkpoints/vq_log.json … 学習ログ
"""
import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from common import device, seed_all
from configs.config import VQConfig
from data.shapes import random_spec, render, to_tensor_batch
from models.vqgan import PatchDiscriminator, VGGPerceptualLoss, adaptive_weight, d_hinge_loss, g_adv_loss
from models.vqvae import VQVAE


class BaselineImages:
    """従来の簡易図形（色4×形3×左右）をその場で描く。"""

    def __init__(self, seed):
        self.rng = random.Random(seed)

    def batch(self, n, split="train"):
        return to_tensor_batch([render(random_spec(self.rng)) for _ in range(n)])


class V1Images:
    """カさんの共通データ v1（dataset_v1.zip）から画像を読む。"""

    def __init__(self, path, seed):
        try:
            from dataset_reader_v1 import TeamData
        except ImportError as e:
            raise SystemExit("dataset_reader_v1 が見つかりません。共通データ v1 の PR（#6）が main に入っているか確認してください。") from e
        kwargs = {"seed": seed} if seed is not None else {}
        if path is None and os.path.exists("/content"):  # Colab
            self.ds = TeamData.from_drive("dataset_v1.zip", **kwargs)
        else:
            self.ds = TeamData(path, **kwargs)
        self.val = None

    def batch(self, n, split="train"):
        return self.ds.vq_batch(n, split=split)

    def fixed_val(self):
        """評価1と同じ固定の検証画像100枚。"""
        if self.val is None:
            imgs = [r["image"] for r in self.ds.fixed("vq")]
            self.val = to_tensor_batch(imgs)
        return self.val


@torch.no_grad()
def quick_eval(model, images, dev):
    """検証画像で PSNR と使用コード数をざっと見る（正式な評価1は eval/v1.py）。"""
    model.eval()
    x = images.to(dev)
    recon, _, idx = model(x)
    mse = ((recon.clamp(-1, 1) - x) * 127.5).pow(2).mean(dim=(1, 2, 3))
    psnr = (10 * torch.log10(255.0 ** 2 / mse.clamp(min=1e-10))).mean().item()
    model.train()
    return psnr, idx.unique().numel()


def save(model, disc, cfg, log, out):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    torch.save({"model": model.state_dict(), "cfg": cfg}, out)
    if disc is not None:
        torch.save({"model": disc.state_dict()}, os.path.splitext(out)[0] + "_disc.pt")
    with open(os.path.splitext(out)[0] + "_log.json", "w") as f:
        json.dump(log, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["v1", "baseline"], default="v1")
    ap.add_argument("--dataset", default=None, help="dataset_v1.zip のパス（Colab で省略するとマイドライブ直下）")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--disc_start", type=int, default=None)
    ap.add_argument("--no_gan", action="store_true", help="判定役と知覚損失を使わない（従来の VQ-VAE）")
    ap.add_argument("--no_pretrained_vgg", action="store_true", help="動作確認用。VGG16 の学習済み重みを使わない")
    ap.add_argument("--no_amp", action="store_true", help="混合精度を使わない")
    ap.add_argument("--save_every", type=int, default=500)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--out", default="checkpoints/vq.pt")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = VQConfig()
    if args.steps: cfg.steps = args.steps
    if args.batch_size: cfg.batch_size = args.batch_size
    if args.disc_start is not None: cfg.disc_start = args.disc_start
    if args.no_gan: cfg.use_gan = False
    seed_all(args.seed)
    dev = device()
    use_amp = dev == "cuda" and not args.no_amp

    data = V1Images(args.dataset, None) if args.data == "v1" else BaselineImages(args.seed)
    val = data.fixed_val() if args.data == "v1" else BaselineImages(12345).batch(100)

    model = VQVAE(cfg).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, betas=(0.5, 0.9))
    disc = perc = opt_d = None
    if cfg.use_gan:
        disc = PatchDiscriminator().to(dev)
        perc = VGGPerceptualLoss(pretrained=not args.no_pretrained_vgg).to(dev)
        opt_d = torch.optim.Adam(disc.parameters(), lr=cfg.disc_lr, betas=(0.5, 0.9))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    last_layer = model.decoder[-1].weight
    n = lambda m: sum(p.numel() for p in m.parameters()) / 1e6
    print(f"{'VQ-GAN' if cfg.use_gan else 'VQ-VAE'}  data={args.data}  params={n(model):.2f}M"
          + (f" + disc {n(disc):.2f}M" if disc else "") + f"  device={dev}  amp={use_amp}")

    log, t0 = [], time.time()
    for step in range(1, cfg.steps + 1):
        x = data.batch(cfg.batch_size).to(dev, non_blocking=True)
        gan_on = cfg.use_gan and step > cfg.disc_start

        # ---- Encoder・Codebook・Decoder の更新 ----
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            recon, commit, idx = model(x)
            if cfg.use_gan:
                rec = cfg.rec_l1_weight * (recon.float() - x).abs().mean()
                p_loss = perc(recon.float(), x) if cfg.perceptual_weight > 0 else torch.zeros((), device=dev)
                nll = rec + cfg.perceptual_weight * p_loss
            else:
                rec = F.mse_loss(recon.float(), x)
                p_loss = torch.zeros((), device=dev)
                nll = rec
        g_loss = torch.zeros((), device=dev)
        d_w = torch.zeros((), device=dev)
        if gan_on:
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                g_loss = g_adv_loss(disc(recon).float())
            d_w = adaptive_weight(nll, g_loss, last_layer) * cfg.disc_weight
        loss = nll + commit + d_w * g_loss
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)

        # ---- 判定役の更新 ----
        d_loss = torch.zeros((), device=dev)
        if gan_on:
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                d_loss = d_hinge_loss(disc(x).float(), disc(recon.detach()).float())
            opt_d.zero_grad(set_to_none=True)
            scaler.scale(d_loss).backward()
            scaler.step(opt_d)
        scaler.update()

        if step % 50 == 0 or step == cfg.steps:
            print(f"step {step:5d} rec {rec.item():.4f} perc {p_loss.item():.4f} commit {commit.item():.4f} "
                  f"g {g_loss.item():.3f} d {d_loss.item():.3f} w {d_w.item():.2f} codes {idx.unique().numel()} "
                  f"({time.time() - t0:.0f}s)")
        if step % args.eval_every == 0 or step == cfg.steps:
            psnr, used = quick_eval(model, val, dev)
            log.append({"step": step, "rec": rec.item(), "perceptual": p_loss.item(), "commit": commit.item(),
                        "g_loss": g_loss.item(), "d_loss": d_loss.item(), "d_weight": d_w.item(),
                        "val_psnr": psnr, "val_codes_used": used})
            print(f"  [val] PSNR {psnr:.2f} dB  使用コード {used}/{cfg.codebook_size}")
        if step % args.save_every == 0 or step == cfg.steps:
            save(model, disc, cfg, log, args.out)

    print("saved", args.out)


if __name__ == "__main__":
    main()
