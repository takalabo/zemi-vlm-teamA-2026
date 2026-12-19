# A班 共通データ v1 の5項目評価

学習コードや従来の評価スクリプトを変更せず、配布済みの ZIP を読み取ります。チームの VQVAE と UnifiedModel 形式のチェックポイントを使用します。異なる構造の VQ-GAN には別途読み込みの対応が必要です。

## Colab

[学習・評価ノートブックを開く](https://colab.research.google.com/github/takalabo/zemi-vlm-teamA-2026/blob/main/notebooks/colab_run.ipynb)

マイドライブ直下に dataset_v1.zip のショートカットを置きます。ベースライン学習後に「評価」直下の共通設定セルを実行し、VQ・T2T・I2T・T2I・I2I を個別に実行できます。

## ローカル

Python 3.10 以上、PyTorch 2.6 以上、NumPy、Pillow、Matplotlib を使用します。リポジトリのルートで実行します。

```sh
python -m unittest test_eval_v1 test_shapes_v1
python -m eval.v1 --dataset ../dataset_v1.zip --checkpoints checkpoints --out outputs/run01 --label run01
```

- VQ は `vq.pt`、ほかの評価には対応する `lm.pt` も用意します。T2T のグラフには同じ学習の `lm_log.json` が必要です。ログは評価時に再計算した損失とは区別してください。
- I2T は同じ学習開始時の `lm_step0.pt` を優先します。なければ同一構成の乱数初期化を使い、レポートに明記します。別の学習の重みを混ぜないでください。
- `--tasks i2t i2i` のように対象を指定できます。既定は全項目。出力先は毎回変えてください。評価は学習済みモデルの生の出力を使い、正解マスクで生成画像を補正しません。
- `report.md` は図と同じフォルダで使います。`results.json` に試行ごとの判定、ID、ハッシュを保存します。テスト結果を学習条件の選択に使わないでください。

## タスク別に実行する場合

```sh
python -m eval.v1 --tasks vq --dataset ../dataset_v1.zip --out outputs/vq_v1
python -m eval.v1 --tasks t2t --dataset ../dataset_v1.zip --out outputs/t2t_v1
python -m eval.v1 --tasks i2t --dataset ../dataset_v1.zip --out outputs/i2t_v1
python -m eval.v1 --tasks t2i --dataset ../dataset_v1.zip --out outputs/t2i_v1
python -m eval.v1 --tasks i2i --dataset ../dataset_v1.zip --out outputs/i2i_v1
```

## 指標の読み方

1. **VQ**　検証100枚。RGB 0〜255 の MSE、画像ごとの PSNR（上限120 dB）、白以外の前景 PSNR、隣接画素の差が1チャンネルでも32以上の輪郭に対する MAE と F1（許容1 px）を計算します。コード使用率、Perplexity、最多コード占有率、出現回数も記録。前景を含むブロックと背景のみのブロックは空間位置による参考集計です。
2. **T2T**　固定の冒頭5件から最大150トークンを生成（温度0.8、top-k 20）。EOS、文末記号、3語の繰り返しを記録。ROCStories テストのうち80文字トークン以上の先頭48件で冒頭40トークンを固定し、次の40トークンに対する平均負の対数尤度を比較します。冒頭を1件ずらした NLL から正しい NLL を引きます。文法や一貫性は原文も読んで確認してください。
3. **I2T**　検証100枚の学習前・学習後・学習後の予測を1件ずらした対照を比較します。別枠で未学習組み合わせのテスト15枚も集計。句ごとに既知の色・形・位置を抽出し、完全一致する物体数、次に一致する属性数が最大になるよう一対一に対応付けます。属性別の分母は各画像の正解数と検出数の大きい方で、画像ごとに計算して平均します。余分な物体や欠落は全一致としません。英語の自由な言い換えや否定表現は対象外です。
4. **T2I**　標準文 test-00016（変更例 `--prompt-id test-00001`）、各セルでシード20261216を再設定。CFG 1.0 / 3.0 / 5.0 / 7.5、温度0.5 / 0.8 / 1.0 / 1.2。現行モデルの CFG 1.0 は条件付きロジットです。RGB 距離65以内の画素の8連結成分を検出し、48画素以上、主色75%以上、32×32に正規化したテンプレート IoU × 縦横比の一致度が0.67以上を目安に判定。接触やぼけで誤検出が起こり得ます。16条件の比較はデータ全体の成功率ではありません。
5. **I2I**　固定テスト30組。対象マスク内の85%以上で最も近い色が指定色かつ RGB 距離48以内なら改色成功。他の各物体でも元色を同じ基準で保持し、背景 MAE が12以下なら保持成功。両方の成功率と編集領域・保持領域の MAE を分離します。物体数別、変更先の色別、未学習組み合わせの有無別にも集計。比較図は固定5例です。

閾値は本評価用に設定した目安です。授業の合格基準ではありません。
