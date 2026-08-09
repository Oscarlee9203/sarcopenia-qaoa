# DGX B200 上機操作手冊

本文件帶你在 NVIDIA DGX B200 上，把肌少症 QAOA 管線從環境確認一路跑到
GPU 量子模擬。每一步都附上指令與「應該看到什麼」，出問題時對照下方的疑難排解。

---

## 步驟 0 — 確認硬體與驅動

```bash
nvidia-smi
nvidia-smi -L        # 應列出 8 張 Blackwell GPU
```

確認重點：8 張 GPU 都在、驅動與 CUDA 版本正常、記憶體幾乎全空（沒有其他人在跑）。

---

## 步驟 1 — 取得專案

把 `sarcopenia_qaoa.zip` 傳到 DGX 上（`scp` 或直接下載），然後：

```bash
unzip sarcopenia_qaoa.zip
cd sarcopenia_qaoa
```

---

## 步驟 2 — 建立 Python 環境並安裝套件

建議用 conda 隔離環境：

```bash
conda env create -f environment.yml
conda activate sarcopenia-qaoa
pip install -e ".[ml,dev]"
```

先不要裝 CUDA-Q，我們先確認「CPU 版」能跑，把變因降到最低。

---

## 步驟 3 — 先跑 CPU 版驗證（重要）

```bash
pytest -q                       # 5 個測試應全部通過
python examples/run_demo.py     # 應印出 solver 比較表
```

看到 `5 passed` 和比較表，代表整條管線（前處理 → QUBO → QAOA → 基準）
邏輯正確。這一步先跟 GPU 無關。

---

## 步驟 4 — 安裝 CUDA-Q + cuQuantum

DGX B200 上兩種方式，擇一：

**(A) NGC 容器（最乾淨、官方建議）**

```bash
docker run --gpus all -it --rm \
  -v $(pwd):/work -w /work \
  nvcr.io/nvidia/quantum/cuda-quantum:latest
# 進入容器後：
pip install -e ".[ml]"
```

**(B) pip 直接安裝**

```bash
pip install cudaq          # 依 NVIDIA 官方最新套件名為準
```

裝完後確認 GPU 後端被 CUDA-Q 認得：

```bash
python -c "import cudaq; print(cudaq.__version__); print(cudaq.get_targets())"
```

`get_targets()` 裡應該要有 `nvidia`（單 GPU 狀態向量）、`tensornet` 等目標。

---

## 步驟 5 — 用 GPU 跑一次小規模 QAOA（先確認能通）

```bash
python examples/run_demo.py --backend cudaq --target nvidia --prescreen 16 --k 6
```

比較表裡 QAOA 那一列會顯示 `QAOA(p=3,cudaq:nvidia)`，代表**真的在 GPU 上跑**。
這一步的目的是先確認 GPU 路徑通，不是比效能。

---

## 步驟 6 — GPU vs CPU 基準測試（對應提案階段 0）

同一個問題，分別用 CPU 與 GPU 跑，比對結果一致、記錄時間：

```bash
# CPU
time python examples/run_demo.py --backend numpy --prescreen 18

# 單 GPU 狀態向量
time python examples/run_demo.py --backend cudaq --target nvidia --prescreen 18

# 多 GPU（8 張 Blackwell），推更大的 qubit 數
time python examples/run_demo.py --backend cudaq --target nvidia-mgpu --prescreen 30

# 張量網路，處理更大／更稀疏的線路
time python examples/run_demo.py --backend cudaq --target tensornet --prescreen 36
```

重點記錄：兩邊 QUBO 目標值是否一致（正確性）、GPU 相對 CPU 的加速倍數、
可行的 qubit 上限（狀態向量記憶體隨 qubit 數指數成長）。

---

## 步驟 7 — 換上真實資料

`examples/run_demo.py` 用的是合成資料。要換成 GTEx / GEO / UK Biobank：

寫一個回傳 `ExpressionDataset` 的 loader，餵給 pipeline：

```python
from sarcopenia_qaoa import ExpressionDataset, run_pipeline, PipelineConfig

def load_real():
    # X: (樣本, 基因) 表現量；y: 0/1 肌少症標籤
    # gene_names: 基因名稱；gwas_prior: 由 UKB GWAS 轉出的每基因先驗權重
    return ExpressionDataset(X=X, y=y, gene_names=names, gwas_prior=prior)

cfg = PipelineConfig(
    dataset_loader=load_real,
    n_prescreen=30, k=8,
    qaoa_backend="cudaq", cudaq_target="nvidia-mgpu",
)
print(run_pipeline(cfg).report())
```

前處理、QUBO、QAOA、驗證全部不用改，只換 loader。

---

## 疑難排解

| 症狀 | 可能原因 / 解法 |
|------|----------------|
| `set_target('nvidia')` 失敗 | GPU 驅動 / CUDA 不相容，或在無 GPU 環境。先 `nvidia-smi` 確認；或改用容器 (A)。 |
| `import cudaq` 失敗 | 沒裝或裝錯環境。用步驟 4 重裝，注意 conda 環境是否 activate。 |
| GPU 記憶體不足 (OOM) | qubit 數太高。降 `--prescreen`，或改 `--target tensornet`，或用 RQAOA (`--rqaoa`)。 |
| QAOA 那列仍顯示 `numpy` | CUDA-Q 沒被偵測到。確認 `python -c "import cudaq"` 能過，再加 `--backend cudaq` 強制指定。 |
| 多 GPU 目標名稱報錯 | CUDA-Q 版本間目標名稱有差異，用 `cudaq.get_targets()` 查實際可用名稱再帶入 `--target`。 |

---

## 關於「量子優勢」的定位（提醒）

如提案所述，本專案定位為**方法學與規模化示範**，不是宣稱量子優勢。QAOA 若在
QUBO 目標值上接近古典基準、且在 GPU 上取得明確加速，就達成本階段目標；生物結論
仍需真實資料的交叉驗證、外部驗證與文獻新穎性評分才成立。
