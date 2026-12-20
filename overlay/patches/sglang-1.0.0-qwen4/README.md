# sglang 1.0.0 的 Qwen4 回補 patch

- **用途：** 讓 sglang 1.0.0 能在 H100 / H200 上服務官方 Qwen4 checkpoint（`Qwen/Qwen4-35B-A3B`、`-FP8`；`model_type: qwen4_moe`）。
- **基準：** tag `v1.0.0`（`168f85b3a1`，位於 `release/v1.0.0` 分支，與 main 的 merge-base 是 2026-11-18 的 `aa83b0376b`）。
  - PyPI wheel `sglang-1.0.0-cp312-cp312-manylinux_2_34_x86_64.whl`（sha256 `b4a3d63c…f47c`）中的 Python 檔與 tag 原始碼**逐檔一致**（只差自動產生的 `_version.py`），所以這組 patch 可以直接套在 wheel 解開後的內容上。
- **產生方式：** 在 `v1.0.0` 上以 `git cherry-pick -x` 依序套用上游 main 的 commit，衝突手動解掉，最後用 `git format-patch` 匯出。分支頂端是 `2cbdf301a6`（只存在本機，沒有推到任何地方）。
- **規模：** 原始碼 35 個檔案，+2,685 / −299 行；測試 20 個檔案，+2,489 / −10 行。

## 套用方式

patch 的路徑是 repo 形式（`python/sglang/...`、`test/...`）。套到解開的 wheel（`sglang/` 目錄的上一層）時：

```bash
for p in $(cat series); do git apply -p2 --include='sglang/*' "$p"; done
```

注意 `--include` 比對的是**去掉 `-p2` 前綴之後**的路徑，所以要寫 `sglang/*`。寫成 `python/sglang/*` 的話，所有檔案都會被默默跳過，而且不會報錯。`SHA256SUMS` 是各 patch 的雜湊。

## patch 清單

| # | 上游 commit | PR | 內容 | 套用方式 |
|---|---|---|---|---|
| 0001 | `16f6c24865` | #55674 | 把 `qwen4` / `qwen4_moe` checkpoint 載入為 Qwen4-Exp | **手動解衝突**：1.0.0 的 `HfModelConfigParser` 沒有共用的 `config_dict`，所以 `_try_load_qwen4_config` 改成自己讀 config，並在 `_CONFIG_REGISTRY` 的重新載入處跳過已經正規化的 `Qwen4ExpConfig` |
| 0002 | `3529043266` | #55675 | Qwen4 reasoning parser 與 template 偵測 | 原始碼可以直接套用；測試檔衝突，改由 0017 補回 Qwen4 測試 |
| 0003 | `234d7324dd` | #55676 | Qwen4 tool-call detector | 直接套用 |
| 0004 | `e6c0ebdd6e` | #56457 | reasoning parser 保留 special token，才看得到 `</think>` | 直接套用 |
| 0005 | `b7df0693ff` | #53163 | QSA：eager batch 變大後，仍保留 CUDA graph 擷取時的 scratch | 直接套用 |
| 0006 | `75d24d4133` | #51709 | GDN：torch.compile 不再複製 state / KV pool | 直接套用 |
| 0007 | `fc22d8c1eb` | #51579 | Qwen3.5 VL MoE loader 對應 fused expert scale（FP8 checkpoint 需要） | 直接套用 |
| 0008 | `9461ed1903` | #44195 | GDN：prefix cache checkpoint 取自 fp32 state | 原始碼直接套用；測試檔保留 1.0.0 版本 |
| 0009 | `f0285287b5` | #52974 | GDN / Mamba：追蹤的 activation 轉成 conv-state dtype | 同上 |
| 0010 | `59920e742c` | #52230 | 影像前處理 GPU OOM 時可靠地退回 CPU | 同上 |
| 0011 | `b9903537f8` | #54948 | forward 中止時丟棄待處理的 PLE prefetch | **手動解衝突**：採用上游的 try/except 區塊（變數改名 `prepared_norm`）。上游的測試檔在 1.0.0 不存在，未帶入 |
| 0012 | `3517ced116` | #56455 | QSA：MTP draft decode 的有效項目排在每列前面 | 實際修正在 `qwen_sparse_attn_backend.py`，直接套用。`sparse_attn.py` 的衝突只是 #55443（SM90 FA3 paged decode，未回補）函式裡的 docstring，保留 1.0.0 版本。測試檔保留 1.0.0 版本 |
| 0013 | `7c09df24c6` | #55604 | 每張快取的圖片各自計算與釋放記憶體 | 原始碼直接套用；測試檔保留 1.0.0 版本 |
| 0014 | `0f657524ff` | #55647 | 所有 processor 在 GPU OOM 後都改用 CPU 重試 | 同上 |
| 0015 | `da75d152e4` | #55683 | Qwen4 thinking 參數、control token 文字、tool-call 錯誤 | **手工移植**，見下節 |
| 0016 | `eb6e9b06eb` | #55562 | tool 結果中的圖片依 prompt 順序對齊 | **手工移植**：只帶入 `normalize_chat_messages`；`bind_model_dtype`（屬於 #55538，效能）與 Mistral 相關部分不帶入 |
| 0017 | — | — | dsmlang 自己的修正：補完 0015 / 0016 的移植並補回 Qwen4 測試 | 見下節 |
| 0018 | `40bb7c23fd` | #57401 | orjson 換成 meteorjson（Trail of Bits 的 fork，API 相同）：orjson ≤ 3.13.0 有未修補的 heap overflow 與 key cache 缺陷 | **手動解衝突**（2026-12-16 加入）：`pyproject.toml` 保留 1.0.0 的 mistral_common 下限；`ollama/serving.py`、`serving_responses.py` 及其測試保留 1.0.0 版本，只做同樣的 orjson → meteorjson 替換，並改用 `sglang.srt.utils.json_response.ORJSONResponse`；1.0.0 沒有的兩個檔案略過。只匯出 `python/` 與 `test/`。不是 Qwen4 的修正，但放在同一個 series 以保持「patch → overlay」的單一流程 |
| 0019 | — | — | dsmlang 自己的修正：0011（#54948）把 `normalized_input` 改名為 `prepared_norm`，但 1.0.0 上迴圈後的 final norm 那一行不在 cherry-pick 的 hunk 內，沒有跟著改名，每次 forward 都會 `NameError` | 2026-12-20 由 H200 GPU 驗證發現；上游 main 在 `b9903537f8` 時這一行已是 `prepared_norm`。pyflakes 掃過所有被 patch 改到的 64 個檔案，沒有其他未定義名稱 |

## #55683 / #55562 的手工移植（0015–0017）

上游 main 在 11-18 到 12-12 之間重構了 serving 層（mistral-common、answer frame、native prompt encoder、`_apply_request_defaults` 等），1.0.0 都沒有這些。所以只移植 Qwen4 需要的部分：

- **保留：**
  - `_normalize_qwen4_request`：把 OpenAI 的 `reasoning_effort` 對應到 Qwen4 的 `off` / `low` / `high` / `xhigh`，並檢查與 `enable_thinking` 是否衝突。
  - `is_qwen4_tokenizer` / `uses_qwen4_thinking_kwargs`。
  - Qwen4Tokenizer 改走 prompt ids 路徑（含圖片時也是），`Qwen4VLProcessor` 直接接收 `input_ids`。
  - inline `<think>` 的判斷與切分。
  - `ToolCallParseError` 轉成 HTTP 500 與串流的錯誤事件。
  - Responses 的 stream-owner 寫回 store。
  - `finish_streaming_segments`（原本屬於 #52072，這裡只補基底類別的方法）。
- **改寫：**
  - 1.0.0 的 `_convert_to_internal_request` 會把 `chat_template_kwargs["reasoning_effort"]` pop 掉，Qwen4 需要保留它 → 加上 `not self.uses_qwen4_thinking_kwargs` 條件。
  - 上游放在 `_apply_request_defaults` 中的 Qwen4 正規化，改插入 1.0.0 的 `_process_messages`。
- **不帶入：** Mistral 的所有路徑、answer frame / `response_format` 的 template 注入、`prepare_native_prompt` / `native_tool_loading`、Responses 的 `_store_history`（屬於另一個 store 重構）。
- **測試：**
  - 把上游在衝突測試檔中新增的 Qwen4 測試補回來：`test_qwen4_serving_contracts`、`test_qwen4_tool_media_follows_prompt_order_across_turns`、`test_qwen4_without_processor_normalizer`、`test_qwen4_compat_jinja_uses_detected_tool_order`、`test_qwen4_processor_receives_input_ids`、`test_qwen4_compat_template_resolves_qwen4_parsers`、`test_qwen4_checkpoints_use_qwen4_parsers`。
  - `test_qwen4_thinking_and_error_store` 移到它原本所屬的 `OutputItemsTestCase`，並拿掉依賴 `_store_history` 的那一段。
  - 一個串流測試的 stub 改成接受新的 `parse_stream_segments` 參數。

## 刻意沒有回補的上游變更

| 類別 | 例子 | 原因 |
|---|---|---|
| 其他平台 | AMD / AITER / NPU / XPU 的 Qwen4 commit | 只跑 H100 / H200 |
| Blackwell / FP4 | #55684（QSA 的 fp4 KV cache）、NVFP4 | Hopper 不支援 |
| 範圍外的推測解碼 | #55468（DMTP / DFlash2）、#55681（EAGLE3 / DFlash 的 aux hidden）、#55682（paged experts） | 只用 checkpoint 內建的 MTP |
| Hopper 效能 | #55443（SM90 sparse decode 走 FA3 paged）、#55288（SM90 FlashInfer GDN in-place decode）、#56491、#46631 | 不影響正確性；與大量重構交錯，回補成本高。**H100 / H200 效能可能低於上游 main** |
| 只影響 pipeline parallel | #51216（`faa190e24a`） | 單機 TP，不用 PP |
| VLM prefix cache 共享 | #54426、#54385 | 效能；8 個檔案衝突 |
| 啟動 / 載入最佳化 | #55888 | 效能 |
| H20 MoE 調校檔 | #56573、#56981 | H20 不在範圍內 |

## 驗證狀態（2026-12-16，macOS arm64、CPU、Python 3.12、torch 2.14.1、transformers 5.19.0）

- **0018（2026-12-16，Linux x86_64 容器，安裝後的 wheel）：** 上游 `test_json_response.py` 14 項通過（環境中沒有 orjson）；`test_serving_responses.py` 的測試輔助程式需要 `datasets` 等已移除的套件，無法收集，只由 smoke test 確認模組可以 import。
- **套用：** 18 個 patch 都能套在乾淨的 1.0.0 wheel 內容上。套用後的內容與已測試的分支原始碼逐檔一致，全部可以編譯。與未修改的 1.0.0 相比，沒有新增無法解析的 `from sglang... import`。
- **單元測試：**

  | 測試 | 結果 |
  |---|---|
  | `test_qwen4_config` | 4 passed |
  | parser / function_call / protocol | 919 passed、7 xfailed |
  | 移植過來的 Qwen4 serving / processor / template 測試 | 8 passed |
  | 所有受影響的測試檔一起跑 | 2,097 passed、25 failed；同一批測試在 1.0.0 上是 1,759 passed、25 failed |

  兩邊失敗的是**同樣 20 個測試**（同名測試有多種參數，所以次數是 25），**沒有任何測試只在回補分支上失敗**。這些失敗在 1.0.0 上一樣會發生（inkling、chat-encoding adapter 等，與 macOS 上缺 Linux 專用套件有關）。回補分支多出來的通過數來自新增的 Qwen4、QSA、GDN 測試。
- **還沒驗證：** 沒有在 GPU 上跑過任何東西。QSA、GDN、PLE、MTP 的 kernel 修正都只確認了 Python 層能正確載入，**正確性與效能要在 H200 / H100 上實測**。kernel 測試（`test_qsa.py`、`test_gdn_torch_compile_pool_writes.py`）需要 CUDA，沒有跑。
