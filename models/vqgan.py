"""VQ-GAN の学習用部品（判定役と知覚損失）。

VQ-GAN は「VQ-VAE ＋ 判定役（ディスクリミネーター）＋ 知覚損失」として学習する。
推論で使う Encoder・Codebook・Decoder は models/vqvae.py の VQVAE のまま変えないので、
保存する vq.pt の形式も今までと同じ（Transformer の学習や eval/v1.py はそのまま読める）。
ここにある部品は VQ の学習中だけ使い、vq.pt には入れない。

- PatchDiscriminator : 画像を小さな領域ごとに「本物か復元か」判定する（PatchGAN）
- VGGPerceptualLoss  : 学習済み VGG16 の特徴の差で「見た目の近さ」を測る（甲野さんの許可済み）
- hinge 損失と、再構成と GAN の勾配の大きさをそろえる adaptive weight（Esser et al. 2021, taming-transformers）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchDiscriminator(nn.Module):
    """64×64 の画像を受け取り、およそ 7×7 の「本物らしさ」マップを返す。"""

    def __init__(self, in_ch=3, ch=64, n_layers=3):
        super().__init__()
        layers = [nn.Conv2d(in_ch, ch, 4, stride=2, padding=1), nn.LeakyReLU(0.2, True)]
        mult = 1
        for i in range(1, n_layers):
            prev, mult = mult, min(2 ** i, 8)
            layers += [nn.Conv2d(ch * prev, ch * mult, 4, stride=2, padding=1, bias=False),
                       nn.BatchNorm2d(ch * mult), nn.LeakyReLU(0.2, True)]
        prev, mult = mult, min(2 ** n_layers, 8)
        layers += [nn.Conv2d(ch * prev, ch * mult, 4, stride=1, padding=1, bias=False),
                   nn.BatchNorm2d(ch * mult), nn.LeakyReLU(0.2, True),
                   nn.Conv2d(ch * mult, 1, 4, stride=1, padding=1)]
        self.net = nn.Sequential(*layers)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Conv2d):
            nn.init.normal_(m.weight, 0.0, 0.02)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.normal_(m.weight, 1.0, 0.02)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


class VGGPerceptualLoss(nn.Module):
    """VGG16 の relu1_2 / relu2_2 / relu3_3 の特徴の差（L2、チャネル方向に正規化）の合計。

    pretrained=True で ImageNet 学習済みの重みを使う（初回にダウンロード）。
    重みは固定し、学習はしない。
    """

    SLICES = (4, 9, 16)  # torchvision の vgg16.features で relu1_2, relu2_2, relu3_3 の直後

    def __init__(self, pretrained=True):
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16
        weights = VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        feats = vgg16(weights=weights).features[: self.SLICES[-1]].eval()
        for p in feats.parameters():
            p.requires_grad_(False)
        self.features = feats
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode=True):  # 常に eval モード（固定）
        return super().train(False)

    def _feats(self, x):
        x = ((x + 1) / 2 - self.mean) / self.std  # [-1,1] → ImageNet の正規化
        out, start = [], 0
        for end in self.SLICES:
            x = self.features[start:end](x)
            out.append(x)
            start = end
        return out

    def forward(self, x, y):
        loss = 0.0
        for fx, fy in zip(self._feats(x), self._feats(y)):
            fx = fx / (fx.norm(dim=1, keepdim=True) + 1e-10)
            fy = fy / (fy.norm(dim=1, keepdim=True) + 1e-10)
            loss = loss + (fx - fy).pow(2).sum(1).mean()
        return loss


def d_hinge_loss(real_logits, fake_logits):
    return 0.5 * (F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean())


def g_adv_loss(fake_logits):
    return -fake_logits.mean()


def adaptive_weight(rec_loss, g_loss, last_layer, max_weight=1e4):
    """再構成の勾配と GAN の勾配の大きさの比で、GAN の重みを自動調整する。"""
    rec_grad = torch.autograd.grad(rec_loss, last_layer, retain_graph=True)[0]
    g_grad = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
    w = rec_grad.norm() / (g_grad.norm() + 1e-4)
    return w.clamp(0.0, max_weight).detach()
