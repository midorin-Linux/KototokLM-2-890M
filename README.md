# KototokLM-2-890M

[KototokLM-2-580M](https://github.com/midorin-Linux/KototokLM-2-580M)（24 層）の学習途中のチェックポイントを
Depth Up-Scaling (DUS) で 48 層に広げ、約 12B トークンを追加で事前学習するためのコード。
学習コードは KototokLM-2-580M と同じ（[build-nanogpt](https://github.com/karpathy/build-nanogpt) ベース、
RoPE / RMSNorm (Pre-Norm) / SwiGLU / バイアスなし / QK-Norm の Qwen3 と同じ構造、
[kototok](https://github.com/sahenjp/kototok) トークナイザー `kototok_global_264k`）で、
DUS 用の初期化と再開まわりのオプションを追加しています。
パラメータ数は本体 616.7M、語彙埋め込み (出力層と共有) を含めると 891.0M です。

重み: [midorin-Linux/KototokLM-2-890M-Base](https://huggingface.co/midorin-Linux/KototokLM-2-890M-Base)

開発中は「880M」と呼んでいたため、データセットや一部のファイル名・ログには `880m` が残っています。

| ファイル | 内容 |
|---|---|
| `src/kototokgpt/tokenizer.py` | kototok のラッパー (tokenizer.json を自動ダウンロード) |
| `src/kototokgpt/prepare_data.py` | FineWeb2-Edu Japanese をトークン化して `.npy` シャードにする (手元で試す用) |
| `src/kototokgpt/model.py` | モデル定義 (lm_head と cross-entropy をチャンク単位でまとめて計算し、巨大な logits を作らない) |
| `src/kototokgpt/jcommonsenseqa.py` | 学習中の評価に使う JCommonsenseQA |
| `src/kototokgpt/train.py` | 学習ループ (WSD 学習率、z-loss、再開用チェックポイント、`--init_from`、`--stop_step`、DDP) |
| `scripts/expand_dus.py` | 24 層のチェックポイントを DUS で 48 層の初期チェックポイントにする |
| `scripts/eval_checkpoint.py` | チェックポイントを学習ループなしで評価する (val loss と JCommonsenseQA) |
| `scripts/convert_to_hf.py` | transformers の Qwen3 形式 (safetensors) に変換し、変換前後の一致を確かめる |
| `results/` | 本番学習のログ (`log.txt`、`samples.txt`、`train_stdout.log`) |

## 使い方

小さなデータで試す場合は [KototokLM-2-580M](https://github.com/midorin-Linux/KototokLM-2-580M#使い方) と同じです。

### 1. DUS で 48 層の初期チェックポイントを作る

```sh
uv sync
uv run python scripts/expand_dus.py --input ckpt_step17750.pt --output dus_init.pt
```

元の 24 層の重みを `[0..23, 0..23]` の順に並べて 48 層にします (`--drop 0`、重みのスケーリングなし)。
埋め込み・最後の RMSNorm はそのままコピーし、optimizer・step・データの位置は引き継ぎません。
本番では、KototokLM-2-580M の学習率の減衰に入る前の最後のチェックポイント (step 17,750) を使いました。

### 2. 本番と同じ設定で学習する

学習データは [midorin-Linux/kototoklm-cpt-12B](https://huggingface.co/datasets/midorin-Linux/kototoklm-cpt-12B) です。
学習用のトークンシャード (`ktlm12b_train_*.npy`、121 ファイル、約 48GB) は公開していないので、
データセットの `recipe` (`scripts/run_build.sh`) でトークン化とシャード作成まで行ってください。
検証データ (`ktlm10b_val_000000.npy`) は KototokLM-2-580M と同じもので、
[midorin-Linux/kototoklm-pretrain-10B-shards](https://huggingface.co/datasets/midorin-Linux/kototoklm-pretrain-10B-shards) にあります。

```sh
uv run hf download midorin-Linux/kototoklm-pretrain-10B-shards --repo-type dataset \
    --include "data/ktlm10b_val_000000.npy" --local-dir kototoklm-pretrain-10B-shards
uv run python -m kototokgpt.train --data_dir <学習シャードのディレクトリ> \
    --val_data_dir kototoklm-pretrain-10B-shards/data --init_from dus_init.pt \
    --n_layer 48 --total_batch_size 524288 --batch_size 16 --seq_len 2048 \
    --max_lr 5e-4 --min_lr 0.0 --warmup_steps 1000 --max_steps 22917 --decay_steps 3818 \
    --z_loss_weight 1e-4 --train_pattern "ktlm12b_train_*.npy" --val_pattern ktlm10b_val_000000.npy
# 中断したら同じコマンドに --resume を付ける (log/ckpt_latest.pt があればそちらが優先される)
```

- `train.py` の既定値は KototokLM-2-580M の設定のままなので、890M では上の引数をすべて指定してください
- `--batch_size` は 96GB の GPU で 16 (ピーク約 86.5GiB)、40GB の GPU で 4 (約 38.2GiB) でした。勾配累積で 1 step あたりのトークン数は変わりません
- `--stop_step N` を付けると step N で `ckpt_latest.pt` を保存して終了します (学習率のスケジュールは変わりません)

### 3. 評価と変換

```sh
uv run python scripts/eval_checkpoint.py --ckpt log/ckpt_latest.pt --val_shard kototoklm-pretrain-10B-shards/data/ktlm10b_val_000000.npy
uv run --with transformers --with safetensors python scripts/convert_to_hf.py \
    --ckpt log/ckpt_latest.pt --out_dir hf_out --verify
```

## 学習結果

### 学習設定

| 項目 | 値 |
|---|---|
| モデル | 48 層, 16 ヘッド (head_dim 64), 1,024 次元, SwiGLU 中間次元 2,816, 文脈長 2,048 |
| パラメータ数 | 891.0M (本体 616.7M + 埋め込み 274.3M、埋め込みと出力層は重み共有) |
| 初期値 | KototokLM-2-580M の step 17,750 (減衰前) を DUS で 24 層 → 48 層 |
| 語彙 | 267,818 (計算効率のため 267,904 に切り上げ) |
| データ | [midorin-Linux/kototoklm-cpt-12B](https://huggingface.co/datasets/midorin-Linux/kototoklm-cpt-12B) (日本語・英語・コード・数学・中国語、12.0B トークン)。KototokLM-2-580M の学習データとは重複しない |
| データの順序 | Stage 1 (層の継ぎ目の修復、2.0B) → Stage 2 (日本語を増やした本体、8.0B) → Stage 3 (減衰用の高品質データ、2.0B) |
| バッチ | 524,288 トークン/step |
| ステップ数 | 22,917 (12.02B トークン、約 1 epoch) |
| 学習率 | WSD: 最大 5e-4、warmup 1,000 step、step 19,098 まで一定、最後の 3,818 step (Stage 3) で 0 まで線形減衰 |
| その他 | AdamW (β=0.9, 0.95, weight decay 0.1)、勾配クリップ 1.0、z-loss 1e-4、bf16 |

### ハードウェア

| step | ハードウェア | バッチ | 速度 |
|---|---|---|---|
| 0 〜 17,750 | GCP g4-standard-48 (RTX PRO 6000 Blackwell 96GB × 1) | B=16 × 勾配累積 16 | 約 13.4 秒/step、約 39K tok/s、MFU 約 47% (ピーク 500 TFLOPS) |
| 17,750 〜 19,000 | Modal (RTX PRO 6000 × 1) | B=16 × 勾配累積 16 | 約 13.3 秒/step、約 39K tok/s |
| 19,000 〜 22,917 | Google Colab (A100 40GB × 1) | B=4 × 勾配累積 64 | 約 21.4 秒/step、約 24.5K tok/s、MFU 約 47% (ピーク 312 TFLOPS) |

計算時間は合計で約 94 時間です。環境を移るたびに再開用チェックポイントから続きを学習しました
(データの読み込み位置も引き継いでいるので、データの順番は 1 台で通して学習した場合と同じです)。
Colab では 1 度 step 19,100 付近でセッションが切れ、step 19,000 からやり直しています
(`train_stdout.log` に step 19,000〜19,100 が 2 回出てきます)。
読み込み時に各シャードの端数を捨てているため、最後の約 4 step (約 225 万トークン) は先頭のシャードに戻っています。

### 学習曲線

val loss は検証データの先頭 163,840 トークン (80 系列) で測っています。KototokLM-2-580M と同じ検証データなので、そのまま比べられます。
JCommonsenseQA は validation の 1,119 問で、ランダムに選んだ場合の正解率は 0.20 です。

| step | val loss | JCommonsenseQA acc_norm | JCommonsenseQA acc_sum |
|---|---|---|---|
| 0 (DUS 直後) | 3.320 | 0.599 | 0.553 |
| 500 | 2.730 | 0.591 | 0.613 |
| 2500 | 2.677 | 0.593 | 0.624 |
| 5000 | 2.621 | 0.616 | 0.641 |
| 7500 | 2.607 | 0.635 | 0.654 |
| 10000 | 2.596 | 0.630 | 0.659 |
| 12500 | 2.596 | 0.627 | 0.660 |
| 15000 | 2.591 | 0.632 | 0.673 |
| 17500 | 2.590 | 0.621 | 0.656 |
| 19000 | 2.594 | 0.647 | 0.681 |
| 20000 | 2.482 | 0.662 | 0.680 |
| 21000 | 2.453 | 0.674 | 0.690 |
| 22000 | 2.417 | 0.661 | 0.703 |
| 22500 | 2.400 | 0.664 | 0.698 |
| 22916 (最終) | **2.393** | **0.668** | **0.699** |

- DUS 直後は同じ層を 2 回通すため val loss が 3.320 まで悪化しますが、最初の 500 step で 2.730 まで戻っています
- 一定の学習率の区間 (step 10,000〜19,000) では val loss はほぼ横ばいで、減衰に入った step 19,099 以降で大きく下がっています

KototokLM-2-580M (最終) は val loss 2.536、acc_norm 0.591、acc_sum 0.626 でした。
評価方法は [KototokLM-2-580M](https://github.com/midorin-Linux/KototokLM-2-580M) と同じです
(`<BOS>質問：{q}\n答え：{choice}` の選択肢部分の損失で選ぶ)。

### 生成例 (最終 step、top-k 50)

> 人工知能の発展により、私たちの生活は大きく変わりつつあります。 人工知能は、身近な物事の学習や予測、ロボットの制御など、あらゆる分野で活用されています。…

> 日本の首都は東京ですが、その東京にある東京都が属する地方自治体のことを、日本の中で何と呼ぶのか知っていますか? …

> The theory of relativity states that space and time are not relative; rather, it is described by some combination of “spacetime geometry and motion”. …

文法的にはおおむね自然ですが、事実関係は不正確です。ほかの step の生成例は [results/samples.txt](results/samples.txt) にあります。

## ライセンス

コードは [MIT License](LICENSE) です。学習データの本文・ライセンス・帰属表示は、元のデータセットに従います。

## 免責事項

コード自体は karpathy/build-nanogpt を使用、参考にし手打ちで作成されたものですが、コメントなどは AI を使用しております。
また実際にトレーニングに使われた完全なリポジトリではないです (クラウド環境ごとの起動・同期スクリプトは含めていません)。ローカルでの学習・評価・生成・保存ができる最小限のコードとなっております。
