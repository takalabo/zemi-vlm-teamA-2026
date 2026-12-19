# zemi-vlm-teamA：Unified 型 小型 VLM（ゼロから学習）

テキストと画像を同じ「トークン列」として扱い、**1本の Transformer** で次トークン予測するモデルです。
事前学習済みの重み・トークナイザは一切使いません。

| 機能 | 入力 → 出力 |
|---|---|
| T2T | 文章の書き出し → 続き |
| I2T | 画像 → キャプション（例: `a red circle on the left`） |
| T2I | キャプション → 画像（CFG 対応） |
| I2I | 画像 + 編集指示（例: `Change the blue rectangle to green.`） → 編集後の画像 |

## 共通データ v1（チケット 4・6・7）

[共通データでの5項目評価とタスク別の実行手順](docs/evaluation_v1.md)

配布済みの `dataset_v1.zip` を使います。[PC・Colab での読み込み手順](dataset_reader_v1/README.md) を参照してください。ZIP はリポジトリ外に置けます。従来の学習コマンドは引き続き単一図形のベースラインを使います。共通データでの学習は [PR #4](https://github.com/takalabo/zemi-vlm-teamA-2026/pull/4) で扱います。

![物体数別の作例。各枠の内側が1枚の画像](docs/images/samples.png)

| 分割 | 元画像 | 英語キャプション | うち編集ペア付きの元画像 |
|---|---:|---:|---:|
| train | 50,000 | 150,000 | 30,000 |
| validation | 500 | 1,500 | 300 |
| test | 100 | 300 | 30 |

各分割の元画像と編集ペアはそれぞれ、物体1個が30%、2個が50%、3個が20%です。画像と説明文、編集前後の画像、マスクは同じ ID で管理します。学習には train、条件の比較には validation、最終評価には test を使います。

- **画像**　白背景の64×64 RGB PNG。円・正方形・三角形・ハート・長方形の5種類。色は赤・青・緑・黄・オレンジ・紫・ピンク・黒の8色。RGB 値は `visual/settings.json` に固定しています。
- **配置**　回転前の長辺は18～24 px。円以外の一部を−15～+15度回転し、重なり・はみ出しを防ぎます。外接矩形の中心を x、y ともに 0～21、22～42、43～63 に分けて9領域を判定します。サイズと角度は採点しません。
- **I2T・T2I**　全物体の色・形・位置を英語で記述します。例は `A yellow triangle at the top.`。I2T は先頭の文、T2I の学習には同じ画像の3文から1つを使います。
- **I2I**　例は `Change the blue rectangle to green.`。同色・同形が複数あれば位置を追加し、対象を一意に指定します。対象マスク内だけ色を変え、背景と他の物体を保存します。
- **T2T**　英語の ROCStories（学習7,194件、検証400件、テスト400件）と TinyStories（学習299,067件、検証998件）を使用。学習時の抽出確率は原則 2 対 1、テストは ROCStories のみです。

### 固定評価と未学習の組み合わせ

シードは `20261216`。固定 ID とプロンプトの順序は配布版の `visual/evaluation.json`、英文の書き出しは `text/prompts.json` に記録しています。毎回抽選せず、次の API で読み込みます。

| 呼び出し | 対象 |
|---|---|
| `ds.fixed("vq")` と `ds.fixed("i2t")` | 同じ検証画像100枚。物体数ごとに先頭から30・50・20枚 |
| `ds.fixed("i2i")` | テストの編集ペア30組とマスク。うち9組が下記の保留画像 |
| `ds.fixed("t2i")` | テスト100件の標準文、Place で始まる別表現、シード。通常例は test-00016 |
| `ds.fixed("held_out")` | test-00001～00015 の15枚 |
| `ds.fixed("t2t")` | 英文の書き出し5件 |

**中央の青い長方形・右下の緑のハート・左上のピンクの三角形**をこの順に5周し、各組み合わせを5枚ずつ用意しました。train と validation の元画像・編集後画像には含めません。組み合わせの汎化を評価するときは、この15枚と残り85枚を分けて集計します。

### 動作確認

```sh
python -m unittest -v test_shapes_v1
python dataset_reader_v1/check_data.py ../dataset_v1.zip
python -m data.verify_v1 ../dataset_v1.zip
```

```python
from dataset_reader_v1 import TeamData
from data.shapes import detect

with TeamData("../dataset_v1.zip") as ds:
    sample = next(ds.fixed("i2i"))
    print(sample["edit"]["instruction"])
    print(detect(sample["image"], version="v1"))
```

`detect(img, version="v1")` は配布版の正解 PNG から色・形・位置の組ごとの個数を返します。物体の順序に依存しません。固定色と輪郭の完全一致を使うため、モデルの生成画像の採点には使えません。従来の `detect(img)` は単一物体用のままです。

全件検証では元画像50,600枚と編集後30,330枚、計80,930枚の属性がすべて正解と一致しました。マスク、編集指示、対象外の画素、重複、保留条件、固定リストも検査します。この100%は正解データの検査結果です。

単発の生成には `data.shapes.generate_v1(random.Random(20261216), 3)` を使います。画像一式の再現が必要な場合のみ、Windows、Python 3.12.16、Pillow 13.0.0、NumPy 2.3.5 で以下を実行します。出力先には存在しないディレクトリを指定します。生成するのは画像と注釈だけです。

```sh
python -m data.shapes_v1 ../visual-repro
python -m data.verify_v1 ../visual-repro
```

## 仕組み

```
画像 64x64 ──VQ-VAE──> 8x8 = 64 個のコード（0〜511）
                                │  語彙に「画像トークン」として追加
テキスト ──文字単位トークナイザ──┤
                                ▼
       [特殊トークン | 文字 | 画像コード] の1つの語彙
                                ▼
         デコーダのみ Transformer（nanoVLM の LanguageModel を流用）
```

- ベースラインのデータ：合成図形（色4×形3×位置2）＋ TinyStories。正解が分かるので評価を自動採点できる。
- nanoVLM からの変更点：ViT（SigLIP）・Modality Projector・SmolLM2 の重みとトークナイザを削除し、
  VQ-VAE と自作トークナイザで置き換えた。Transformer 本体（RoPE・GQA・KV キャッシュ）は流用（Apache-2.0、`docs/nanoVLM_LICENSE`）。

## ファイル構成

```
configs/config.py     設定（ここだけ変えればよい）
data/shapes.py        合成図形の生成・キャプション・編集指示・自動採点用の検出器
data/text.py          TinyStories の読み込み
data/tokenizer.py     特殊トークン + 文字 + 画像コードの語彙
data/sequences.py     4タスクをトークン列に変換（loss をかける範囲もここで決める）
models/vqvae.py       VQ-VAE（EMA コードブック・dead code リセット）
models/language_model.py  nanoVLM から流用した Transformer
models/unified.py     Unified モデル（学習・CFG 付き生成）
train_vq.py           段階1：VQ-VAE の学習
train_lm.py           段階2：Transformer の学習（4タスク混合）
eval/eval_vq.py       評価1：再構成 PSNR・コードブック使用率
eval/eval_t2t.py      評価2：テキスト/画像別の検証 loss 曲線・文章生成
eval/eval_i2t.py      評価3：キャプションの属性正解率（学習前との比較つき）
eval/eval_t2i.py      評価4：CFG × temperature の 4x4 グリッド
eval/eval_i2i.py      評価5：編集領域／保持領域の誤差・属性正解率
report.md             提出レポート
```

## 実行方法（Google Colab、GPU: T4）

```bash
pip install -r requirements.txt
python train_vq.py            # 段階1（目安 10〜20 分）
python -m eval.eval_vq
python train_lm.py            # 段階2（目安 30〜60 分）
python -m eval.eval_t2t
python -m eval.eval_i2t
python -m eval.eval_t2i
python -m eval.eval_i2i
```

結果は `outputs/` に、チェックポイントは `checkpoints/` に保存されます（どちらも Git には含めない）。
動作確認だけなら `--steps 50` のように短くして実行できます。
