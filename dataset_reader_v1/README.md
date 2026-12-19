# A班 共通データセット v1 の読み込み

既存の `dataset_v1.zip` をそのまま使います。画像の再生成や内側の ZIP の展開は不要です。データ本体は別途共有します。このツール単体で読み込みを試せます。学習への接続方法は[プロジェクトの README](../README.md) を参照してください。

## Google Colab

1. 共有された `dataset_v1.zip` を右クリックし、Google ドライブの「マイドライブ」直下にショートカットを追加します。閲覧権限が必要です。
2. [Colab_Drive.ipynb](https://colab.research.google.com/github/takalabo/zemi-vlm-teamA-2026/blob/main/dataset_reader_v1/Colab_Drive.ipynb) を Colab で開きます。読み込みコードはノートブックに含まれています。標準の場所ならそのまま「すべてのセルを実行」し、Drive への接続を許可してください。
3. 別のフォルダを使う場合だけ先頭の入力欄を変更します。マイドライブ内なら `A班/dataset_v1.zip`、共有ドライブなら `/content/drive/Shareddrives/ドライブ名/フォルダ/dataset_v1.zip` のように指定します。ブラウザの共有 URL ではなくファイルのパスです。

初回に Drive からランタイム内の一時ディスクへコピーし、データだけを展開・照合します。ピーク時は約 500 MB の空き容量が必要です。同じランタイムではキャッシュを再利用します。ランタイムが破棄されたら再実行してください。Drive の元ファイルは変更しません。

## ローカル PC

Python 3.10 以上を推奨します。チーム環境に NumPy と Pillow があれば追加インストールは不要です。VQ バッチに限り PyTorch も必要です。

1. `dataset_v1.zip` をリポジトリ外に置き、下記のコマンドでファイルの場所を指定します。ZIP の展開は不要です。
2. リポジトリのルートで次を実行します。

```sh
python -m pip install numpy pillow
python dataset_reader_v1/check_data.py ../dataset_v1.zip
```

別の場所にある ZIP または展開済みの `dataset_v1` フォルダは `python dataset_reader_v1/check_data.py "D:/data/dataset_v1.zip"` のように指定できます。ZIP 利用時のキャッシュはホームの `.cache/zemi-vlm-teamA/` です。

## Python から使う

リポジトリのルートで実行する例です。Colab の場合はサンプル内で作成済みの `ds` を利用できます。

```python
from dataset_reader_v1 import TeamData

with TeamData("../dataset_v1.zip") as ds:
    item = ds.get("train-00001", masks=True)
    print(item["captions"], item["objects"])
    example = ds.example("i2i")
    original, edited = example["imgs"]
    print(example["text"])
```

| 呼び出し | 返り値 |
| --- | --- |
| `TeamData.from_drive("dataset_v1.zip")` | Colab で Drive をマウントして開く。マウント済みのパスは `TeamData("/content/drive/MyDrive/dataset_v1.zip", cache="/content/team_data_cache")` でも可 |
| `ds.vq_batch(32)` | CPU 上の PyTorch float32、形状 (32, 3, 64, 64)、値域 −1～1。必要に応じて .to(device) |
| `ds.example("i2t")` | 基本キャプションと画像1枚。画像は全タスク共通で RGB、NumPy uint8、(64,64,3) |
| `ds.example("t2i", cfg_drop_prob=0.1)` | 3文から1つと正解画像。指定確率で text が None。既定は 0 |
| `ds.example("i2i")` | 編集指示と画像2枚（元画像、正解画像）。編集データ付きの組だけから抽出 |
| `ds.example("t2t", max_text_len=200)` | 英文を最大200文字切り出す。原則 ROC と Tiny の抽出確率は 2 対 1。テストは ROC のみ |
| `ds.text_batch()` | ROC 24件＋Tiny 12件の全文レコード。テストは `ds.text_batch(roc=24, tiny=0, split="test")` |
| `ds.scenes("validation", edits_only=True)` | 指定した分割の注釈を順に返す。既定は train、全件 |
| `ds.get("test-00001", masks=True)` | 元画像 image、物体情報、説明文、物体 ID ごとの masks（0/255）。編集があれば edit と正解画像 target も取得 |
| `ds.fixed("vq")` / `ds.fixed("i2t")` | 共通の固定検証画像100枚を順に取得 |
| `ds.fixed("i2i")` / `ds.fixed("held_out")` | マスク付き固定編集30組 / 未学習の属性組み合わせ15件 |
| `ds.fixed("t2i")` / `ds.fixed("t2t")` | 固定プロンプトとシード等の100件 / 英文の書き出し5件 |

`example` はチームの `Batcher.example` と同じキー（kind, imgs, text）を返します。画像の VQ 符号化やテキストのトークン化は既存モデル側で行います。各学習プロセスでインスタンスを1つ作り、ループ中は再利用します。学習と検証で別々の乱数系列が必要なら別インスタンスにします。既定シードは 20261216。取り出す順番も同じにすると抽出を再現できます。

パスを省略すると環境変数 TEAM_DATASET、次に現在の作業フォルダを参照します。ファイル不一致の場合はエラーのパスを確認し、正しい v1 を用意してください。キャッシュ破損時は `cache="別の空フォルダ"` で再展開できます。検証に使う SHA256SUMS のハッシュはこの配布版専用です。
