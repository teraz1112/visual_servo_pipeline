# visual_servo_pipeline

画像ヤコビアン生成、IBVS推定、二段階ノード検索を、**相対パス + 設定ファイル + CLI** で再構成した公開用ディレクトリです。  

## 最小実行（3コマンド）

```powershell
cd visual_servo_pipeline
python scripts/generate_sample_data.py
python -m src.servo_pipeline.jacobian_builder --config configs/servo/rabbit_rgb_sample.yaml
python -m src.servo_pipeline.ibvs_runner --config configs/servo/ibvs_step_sample.yaml
```

## 何が入っているか

- `src/servo_pipeline`: ヤコビアン生成、IBVS 1ステップ推定、経路バッチ生成
- `src/retrieval_pipeline`: Chamfer/CLIP距離、二段階検索
- `src/path_planning`: 球面格子経路生成（straight / A*）
- `src/shared_core`: 画像I/O、幾何、設定読み込み
- `configs/`: 実行設定（YAML）
- `scripts/`: 実行ラッパー（PowerShell）
- `tests/smoke/`: スモークテスト
- `data/sample/rabbit_min/`: 最小サンプル入力
- `third_party/`: 外部コード運用ポリシー

## セットアップ

### Option A: conda（推奨）

```powershell
conda env create -f environment.yml
conda activate visual-servo-pipeline
```

### Option B: pip

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## CLI実行例

### 1. ヤコビアン生成

```powershell
python -m src.servo_pipeline.jacobian_builder --config configs/servo/rabbit_rgb_sample.yaml
```

### 2. IBVS推定（1ステップ）

```powershell
python -m src.servo_pipeline.ibvs_runner --config configs/servo/ibvs_step_sample.yaml
```

### 3. 二段階ノード検索

```powershell
python -m src.retrieval_pipeline.two_stage_search --config configs/retrieval/two_stage_sample.yaml
```

### 4. 経路上でヤコビアン生成

```powershell
python -m src.servo_pipeline.path_batch --config configs/path/sample_batch.yaml
```

## スモークテスト

```powershell
python scripts/generate_sample_data.py
python -m pytest tests/smoke -m smoke -q
```

確認項目:
- 経路生成が start/goal を満たす
- サンプル画像群からヤコビアンが生成される
- 生成ヤコビアンで IBVS 予測が実行できる
- 二段階検索が結果JSONを出力する

## 既存スクリプトとの対応

- `makeRGBJacob.py` 相当: `src/servo_pipeline/jacobian_builder.py`
- `IBVS.py` 相当（1ステップ）: `src/servo_pipeline/ibvs_runner.py`
- `path_finder.py` + `makePathJacob.py` 相当: `src/path_planning/grid_path.py`, `src/servo_pipeline/path_batch.py`
- `ChamferAndClip.py` / `nodeSearch.py` 相当: `src/retrieval_pipeline/chamfer_clip.py`, `src/retrieval_pipeline/two_stage_search.py`

## 出力先

実行時の生成物は `outputs/` 配下に出ます（`.gitignore` 済み）。

## third_party運用

1. `third_party/sources.lock` に依存先を追加
2. `scripts/setup_third_party.ps1` を実行
3. 取得後 `third_party/<name>/.git` は自動削除
4. `third_party/licenses/` に LICENSE 原文を保存

## 注意点

- 旧コードにあった絶対パス依存は、この構成では相対パス + YAML に置換済みです。
- GPU/CLIP/FAISS を使う検索は optional です（`use_clip: false` でCPU最小構成で動作）。

