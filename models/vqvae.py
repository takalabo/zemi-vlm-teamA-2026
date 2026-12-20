"""VQ-VAE：画像 (3,64,64) <-> 8x8 の離散コード列（0..K-1）。

ポイント
- 出力に sigmoid を付けない（[-1,1] の値を直接回帰。飽和で真っ黒になる問題を避ける）
- コードブックは EMA で更新し、最初のバッチのエンコーダ出力で初期化する
- 使われないコード（dead code）は定期的にエンコーダ出力で置き換える
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, ch, 3, padding=1),
                                 nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, ch, 3, padding=1))

    def forward(self, x):
        return x + self.net(x)


class VectorQuantizerEMA(nn.Module):
    def __init__(self, K, D, decay=0.99, beta=0.25, dead_threshold=1.0, reset_every=100, eps=1e-5):
        super().__init__()
        self.K, self.D, self.decay, self.beta, self.eps = K, D, decay, beta, eps
        self.dead_threshold, self.reset_every = dead_threshold, reset_every
        self.register_buffer("embed", torch.randn(K, D) * 0.1)
        self.register_buffer("embed_avg", self.embed.clone())
        self.register_buffer("cluster_size", torch.zeros(K))
        self.register_buffer("initted", torch.tensor(False))
        self.register_buffer("step", torch.tensor(0))

    def _sample(self, flat, n):
        return flat[torch.randint(0, flat.size(0), (n,), device=flat.device)]

    def lookup(self, idx):
        return self.embed[idx]

    def forward(self, z):
        z = z.float()  # 混合精度（AMP）でも距離計算と EMA 更新は float32 で行う
        B, D, H, W = z.shape
        flat = z.permute(0, 2, 3, 1).reshape(-1, D)
        if self.training and not bool(self.initted):
            self.embed.copy_(self._sample(flat.detach(), self.K))
            self.embed_avg.copy_(self.embed)
            self.cluster_size.fill_(1.0)
            self.initted.fill_(True)

        dist = flat.pow(2).sum(1, keepdim=True) - 2 * flat @ self.embed.t() + self.embed.pow(2).sum(1)
        idx = dist.argmin(1)
        q = self.embed[idx]

        if self.training:
            with torch.no_grad():
                onehot = F.one_hot(idx, self.K).type(flat.dtype)
                self.cluster_size.mul_(self.decay).add_(onehot.sum(0), alpha=1 - self.decay)
                self.embed_avg.mul_(self.decay).add_(onehot.t() @ flat, alpha=1 - self.decay)
                n = self.cluster_size.sum()
                size = (self.cluster_size + self.eps) / (n + self.K * self.eps) * n
                self.embed.copy_(self.embed_avg / size.unsqueeze(1))
                self.step += 1
                if int(self.step) % self.reset_every == 0:
                    dead = self.cluster_size < self.dead_threshold
                    if dead.any():
                        new = self._sample(flat.detach(), int(dead.sum()))
                        self.embed[dead], self.embed_avg[dead], self.cluster_size[dead] = new, new, 1.0

        commit = self.beta * F.mse_loss(flat, q.detach())
        q = flat + (q - flat).detach()  # straight-through estimator
        return q.view(B, H, W, D).permute(0, 3, 1, 2), commit, idx.view(B, H, W)


class VQVAE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h = cfg.hidden
        enc = [nn.Conv2d(3, h, 3, padding=1)]
        for _ in range(cfg.n_down):
            enc += [ResBlock(h), nn.Conv2d(h, h, 4, stride=2, padding=1)]
        enc += [ResBlock(h), nn.GroupNorm(8, h), nn.SiLU(), nn.Conv2d(h, cfg.embed_dim, 1)]
        self.encoder = nn.Sequential(*enc)

        dec = [nn.Conv2d(cfg.embed_dim, h, 3, padding=1), ResBlock(h)]
        for _ in range(cfg.n_down):
            dec += [nn.ConvTranspose2d(h, h, 4, stride=2, padding=1), ResBlock(h)]
        dec += [nn.GroupNorm(8, h), nn.SiLU(), nn.Conv2d(h, 3, 3, padding=1)]
        self.decoder = nn.Sequential(*dec)

        self.quantizer = VectorQuantizerEMA(cfg.codebook_size, cfg.embed_dim, cfg.ema_decay, cfg.beta,
                                            cfg.dead_code_threshold, cfg.reset_every)

    def forward(self, x):
        q, commit, idx = self.quantizer(self.encoder(x))
        return self.decoder(q), commit, idx

    @torch.no_grad()
    def encode(self, x):
        """[-1,1] 画像 (B,3,64,64) -> コード (B, 64)"""
        _, _, idx = self.quantizer(self.encoder(x))
        return idx.flatten(1)

    @torch.no_grad()
    def decode(self, codes):
        """コード (B, 64) -> [-1,1] 画像 (B,3,64,64)"""
        B, N = codes.shape
        side = int(N ** 0.5)
        q = self.quantizer.lookup(codes).view(B, side, side, -1).permute(0, 3, 1, 2)
        return self.decoder(q).clamp(-1, 1)
