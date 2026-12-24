# 評価2　文章生成と検証損失

チケット22で決定した6層・14,000ステップの本番モデルを評価した。書き出しに応じて次の文字を予測する力は確認できた。一方、生成した物語では、登場人物や話題のつながりに課題が残った。以下は共通データ v1 での結果。評価を見てモデルや生成設定を選び直すことはしていない。

## 学習中の推移

![文章と画像の検証損失の推移](ticket20-loss.png)

| 指標 | 開始時 | 6,000 | 12,000 | 14,000 |
| --- | ---: | ---: | ---: | ---: |
| 文章トークン | 6.4640 | 0.7754 | 0.7015 | 0.7020 |
| 画像トークン | 6.4464 | 1.0302 | 0.8689 | 0.8563 |
| 文章生成（T2T）のみ | 6.4770 | 1.0028 | 0.9093 | 0.9107 |

各タスク64件の固定バッチを250ステップごとに測った全57点を使った。損失は小さい方が良い。文章トークンには画像説明と画像の終了記号なども含まれるため、物語の続きを生成するT2T単独の損失を併記した。T2Tの損失は学習前半に大きく下がり、終盤はほぼ横ばいだった。

## 固定した5件の生成例

太字が入力。その後はモデルの出力をそのまま載せた。学習用のROCStories 7,194件、TinyStories 299,067件、画像50,000場面の説明文と編集指示を検索し、5件の書き出しの全文と一致する箇所はなかった。物語は学習時の文字正規化を適用し、大文字と小文字を区別せずに部分文字列を検索した。類似表現や短い部分の重複は除いていない。

**Nora tucked a paper moon inside her lunchbox because** she was barely painful. She was terrible at home but no longer brought it in the pastry. She kept the customers for the next week. Nothing confused

**After the last bus left, Eli heard a tiny bell under the bench.** Allie was scared of the last one night. She was so happy that she told her mom she had said she would be present on to find out. But the

**The duck wore one striped sock and walked toward the pond.** While shooting he started to shake. The duck looked at him in it. He realized it was a standing mouse. His duck fell down and was very hungry

**Max promised to water the smallest tree before breakfast.** They were soon enough for a first time. One morning the water was already long. They were frustrated. They were all broken.

**Mia held the blue kite tightly when the wind** blew her knee. It was far away. Mia did not know who had told her. But, as they were trying to do one, the kite was in what it was. She took it away.

生成は温度0.8、上位20候補、最大150文字トークン。乱数シードは20261216から例ごとに1ずつ増やした。5件中4件が終了記号（EOS）を生成したが、文末記号を伴って終了したのはMaxの1件だけだった。生成文中の同じ3語の並びの反復はなかった。

たとえばEliが鈴を聞いた場面の続きに、説明なくAllieが登場し、鈴の話が続かない。Maxの例も句点で終わっているものの、木に水をやる約束の行方は描かれなかった。終了記号や反復の少なさだけでは物語の一貫性を評価できない。

## 書き出しを使えているか

[班の共通評価](evaluation_v1.md)に合わせ、ROCStoriesのテスト用データで80トークン以上ある先頭48件を用いた。各物語の41〜80トークン目を予測するとき、直前40トークンが正しい場合の平均負の対数尤度は0.937、冒頭だけを1件ずつ循環させた場合は1.725だった。差は+0.788で、元の文脈が続きの予測に役立っていた。生成した物語全体の意味を保証する指標ではない。

## 文章だけを学習したモデルとの比較

同じ初期重みから、本番の各バッチに含まれるT2Tの例だけで対照モデルを学習した。各ステップの文章の抽出順、延べ268,558件の文章、14,000ステップの学習率の推移をそろえた。各検証用の物語から最大200文字をシード9807で固定抽出し、終了記号を含む予測トークン数で重み付けして損失を集計した。学習中の固定64件とは評価対象が異なる。

| 評価対象 | 物語数 | 予測トークン数 | 本番 | 文章のみ | 本番から文章のみを引いた差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ROCStories | 400 | 76,040 | 0.9875 | 0.9890 | -0.0015 |
| TinyStories | 998 | 200,598 | 0.7169 | 0.7098 | +0.0071 |
| 全体 | 1,398 | 276,638 | 0.7913 | 0.7866 | +0.0048 |

全体では本番の損失が文章のみより約0.6%高かった。ROCStoriesでは本番がわずかに低く、TinyStoriesでは本番が高かった。今回の条件で大幅な低下を示す差は見られなかったが、学習シードは42の1種類で、文章だけの学習では1更新のバッチサイズやドロップアウトのかかり方も異なる。差を画像との同時学習の影響と断定することはできない。

## 再現手順

リポジトリ直下に共通データの `dataset_v1.zip` を置く。チケット22の `lm.pt`、`lm_log.json`、`lm_config.json` と、本番の `vq.pt` を `checkpoints/` にそろえる。出力先には空のディレクトリか未使用のパスを指定する。

```sh
python -m eval.eval_t2t --dataset dataset_v1.zip --out outputs/eval_t2t
python -m unittest eval.test_t2t_v1
```

`loss_curve.png` と `completions.md` が提出用のグラフと生成例。`results.json` にログ、個別の出力、採点値、入力ハッシュを記録する。共通評価では `python -m eval.v1 --dataset dataset_v1.zip --tasks t2t --out outputs/common_t2t` で同じ評価を再現できる。`eval.eval_t2t` で `--dataset` を省略すると従来の3例を使う。

追加の対照実験には同じ学習の `lm_step0.pt` も必要。以下の実行は学習を伴う。対照モデルの重みは保存せず、`comparison.json` と物語単位の `paired.csv` を出力する。

```sh
python -m eval.t2t_control --dataset dataset_v1.zip --checkpoints checkpoints --out outputs/text_only_control
```

本番モデルのSHA-256 は `a4bbe2676f373069a8fefed1d58e5649b8e978eae8d189e1aba9414bb444ff19`。本番学習に使用したコードは c2ee779。
