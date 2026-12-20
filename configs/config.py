"""全体の設定。値を変えるときはここだけ触る（チームで共有する唯一の設定ファイル）。"""
from dataclasses import dataclass, field


@dataclass
class VQConfig:
    img_size: int = 64            # 画像は 64x64 RGB
    hidden: int = 128             # Encoder/Decoder のチャネル数
    embed_dim: int = 64           # コードブックベクトルの次元
    codebook_size: int = 512      # コードブックのエントリ数 K
    n_down: int = 3               # 64 -> 8 に縮小（= 画像1枚 8x8 = 64 トークン）
    beta: float = 0.25            # commitment loss の重み
    ema_decay: float = 0.99
    dead_code_threshold: float = 1.0   # これ未満しか使われないコードを再初期化
    reset_every: int = 100        # 何ステップごとに dead code をリセットするか
    lr: float = 2e-4
    batch_size: int = 128
    steps: int = 3000
    # ---- VQ-GAN（学習のときだけ使う設定。推論の構造は変わらない）----
    use_gan: bool = True          # False にすると従来の VQ-VAE（MSE のみ）で学習
    rec_l1_weight: float = 1.0    # 再構成の L1 損失の重み
    perceptual_weight: float = 1.0  # VGG16 の知覚損失の重み
    disc_weight: float = 0.8      # GAN 損失の重み（adaptive weight に掛ける）
    disc_start: int = 1000        # このステップから判定役を使い始める（最初は再構成だけで安定させる）
    disc_lr: float = 2e-4

    @property
    def tokens_per_image(self) -> int:
        side = self.img_size // (2 ** self.n_down)
        return side * side


@dataclass
class LMConfig:
    # nanoVLM の LanguageModel がそのまま読むフィールド名（lm_ 接頭辞）
    lm_hidden_dim: int = 256
    lm_inter_dim: int = 768
    lm_rms_eps: float = 1e-5
    lm_re_base: int = 10000
    lm_max_position_embeddings: int = 512
    lm_vocab_size: int = 0        # トークナイザから自動で設定
    lm_n_heads: int = 8
    lm_n_kv_heads: int = 4
    lm_dropout: float = 0.1
    lm_n_blocks: int = 6
    lm_attn_scaling: float = 1.0
    lm_use_tokens: bool = True    # 単一Transformer: 画像もテキストもトークンIDで入力
    lm_tie_weights: bool = True
    lm_model_type: str = "scratch"


@dataclass
class TrainConfig:
    batch_size: int = 64
    lr: float = 3e-4
    weight_decay: float = 0.1
    warmup_steps: int = 200
    steps: int = 6000
    max_text_len: int = 200       # T2T 用 TinyStories の切り出し文字数
    cfg_drop_prob: float = 0.1    # T2I でキャプションを <null> に置き換える確率（CFG用）
    task_mix: dict = field(default_factory=lambda: {"t2t": 0.25, "i2t": 0.25, "t2i": 0.3, "i2i": 0.2})
    eval_every: int = 250
    n_tinystories: int = 20000    # 読み込む TinyStories の話数
    seed: int = 0
    ckpt_dir: str = "checkpoints"
    out_dir: str = "outputs"
