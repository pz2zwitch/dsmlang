# dsmlang 發佈到 PyPI 前的檢查清單

最後更新：2026-12-20。對象：`dsmlang 1.0.0`（sglang 1.0.0 + Qwen4 回補 + overlay）。

## 0. 現況

| 項目 | 狀態 |
|---|---|
| 打包流程（`overlay/build.sh`） | ✅ 從 PyPI 上的 sglang 1.0.0 wheel 一路跑到 repack，每一步失敗就停 |
| wheel | `dsmlang-1.0.0-cp312-cp312-manylinux_2_34_x86_64.whl`，**15.7 MB**（遠低於 PyPI 單檔 100 MB 的上限），sha256 `0eaba834…33ec`，`twine check` 通過 |
| 內容 | Qwen4 回補 17 個 patch + orjson→meteorjson（#57401）+ GPU 驗證找到的修正（0019）共 19 個 patch、pickle IPC 移除、啟動政策、4 個 Rust .so 刪除、模型只留 Qwen 系列 13 個 architecture、**權重只支援 BF16 / FP8**（量化 registry 只剩 `fp8`）、依賴 135 個（含傳遞依賴） |
| 靜態檢查 | ✅ 0 項（啟動路徑 1,346 個模組） |
| Linux x86_64 容器 smoke test（無 GPU） | ✅ **36/36**：用 hash 鎖定的依賴安裝、`uv pip check` 通過、所有啟動模組可以 import、模型與 processor registry 載入、Qwen4 config / parser、IPC 拒絕非允許清單的型別、`sglang serve` 的 CLI 確實會執行政策檢查（3 種情境實測拒絕啟動） |
| OSV | ✅ **0 筆**：Python 依賴 135 個、Rust crate 6 個（orjson 已由 meteorjson 取代，見 §1.1） |
| SBOM | ✅ CycloneDX 1.5，wheel 內一份、release 用一份，都通過 schema 驗證 |
| Sonatype | ✅ 21 筆已知漏洞（9 個套件）逐筆研判後全部列入 `overlay/sonatype-waivers.json`，0 筆未豁免（release 模式本機 build，2026-12-20） |
| GPU（H200，FP8） | ✅ **FP8 與 FP8+MTP 各 20/20**（2026-12-20，Vast.ai 1×H200）：找到並修正 patch 0011 回補遺漏的 `NameError`（patch 0019）；BF16 依決定不驗。見 §1.2 |

產出在 `build/1.0.0/`。

## 1. 上傳前必須完成（阻擋項）

### 1.1 orjson：✅ 已處理（2026-12-16）

- orjson 3.13.0 有 4 筆 advisory、沒有修補版。上游 main 在 12-12 以 **#57401** 改用 `meteorjson`（Trail of Bits 的 fork，API 相同）。
- 已回補成 **patch 0018**，依賴改成 `meteorjson>=3.13.0,<4`（解析結果 3.13.0），`orjson` 加入移除清單，靜態檢查與 smoke test 都會確認它不再出現。
- **cooldown：** 14 天 cooldown 只適用於上游 sglang wheel，依賴套件沒有這個檢查，所以 meteorjson 3.13.0（12-09 上傳）可以使用。是否把 cooldown 延伸到依賴（例如 `uv --exclude-newer`）是另一個尚未決定的政策。
- **授權：** meteorjson 是 `MPL-2.0 AND (Apache-2.0 OR MIT)`，與原本的 orjson 相同；依賴中的 certifi、tqdm 也是 MPL-2.0，授權狀況沒有改變。
- **驗證：** 上游 `test_json_response.py` 14 項通過；smoke test 確認 orjson 未安裝、numpy 與非字串 key 能正確序列化。**GPU 上的 HTTP 回應尚未驗證**，併入 §1.2。

### 1.2 GPU 驗證

**2026-12-20 結果（1×H200 143 GB，driver 595.112 / CUDA 13.2，`overlay/tests/gpu/run_gpu_validation.sh --runs fp8,fp8-mtp`）：**

- **第一次執行就失敗：** warmup 的第一次 forward 丟出 `NameError: name 'normalized_input' is not defined`（`qwen4_exp.py` 的 final norm）。原因是 0011（#54948）把變數改名為 `prepared_norm`，1.0.0 上這一行不在 cherry-pick 的 hunk 內。已以 **patch 0019** 修正（與上游 `b9903537f8` 相同），並用 pyflakes 掃過所有被 patch 改到的 64 個檔案，沒有其他未定義名稱。CPU smoke test 抓不到這類錯誤，建議之後把 pyflakes 的未定義名稱檢查加進 build。
- **修正後：** `fp8` 與 `fp8-mtp` 各 **20/20 通過**：純文字、reasoning effort（low / none / 無效值回 400）、串流、圖片（顏色、讀數字、兩張圖順序、2560 px、多輪、搭配思考）、tool call（含 tool 結果、搭配思考、串流、不需要時不呼叫）、19.8k token prompt 重送、24 個文字+圖片請求並行、長篇輸出，最後 server 仍健康。
- **log 掃描：** 沒有 IPC 允許清單拒絕、沒有 flashinfer 下載或缺 cubin、沒有 policy 拒絕、沒有 traceback。
- **載入：** `quant=fp8`，GPU 上權重 36.7 GB（PLE embedding 放在 host，`ple_offload_embedding=True`）；KV cache 2.12M tokens。
- **MTP：** 平均 accept length 約 2.17；單一請求長篇輸出 194 → 280 tok/s（+44%）。
- **尚未確認 / 觀察到的警告：**
  - `Qwen4VLProcessor` 沒有 `_get_num_multimodal_tokens`，改用 decode + retokenize（log 註明可能有 token drift）。圖片測試全部正確，但精確的 token 數未比對。
  - Triton MoE 沒有 H200 fp8 的調校設定檔，使用預設值（只影響效能）。
  - TileLang 編譯 logits kernel 時出現 `Data race detected` 警告（上游 kernel；功能測試正確）。
  - prefix cache：重送結果一致，但 server 未開 `--enable-cache-report`，沒有直接確認 cache 命中。
  - BF16、H100、TP2、Pillow 12 精度比對都沒有做。

原本的驗證項目：

- Qwen4-35B-A3B **BF16 與 FP8** 都要測：
  - 圖片 + 文字、多輪對話、思考（`reasoning_effort`）、tool call（串流與非串流）、MTP（NEXTN）。
  - H100：FP8 用 TP1，BF16 用 TP2。
- **IPC 允許清單：** IPC 中被 pickle 的欄位如果出現清單外的 class，會丟出 `RuntimeError: dsmlang: X is not allowed in an IPC message`。這是預期的失敗方式，遇到時把該 class 加進 `overlay/runtime/ipc_unpickler.py`，前提是審查確認它只是資料容器。
- **`FLASHINFER_NO_DOWNLOAD=1`：** 確認 Hopper 上的 GDN、QSA、MoE 路徑都不需要下載 cubin。
- **Pillow 13：** Qwen4 影像前處理的輸出要和 Pillow 12 做精度比對（v3 §2.1）。
- **remote code：** 已確認 `-FP8` repo（revision `96ea0a85`）的 4 個 `.py` 與審查版本的雜湊一致；BF16 repo 先前已確認。
- 回補 patch 的 kernel 正確性（QSA、GDN、PLE、MTP）與效能（未回補 Hopper 效能 PR，見 `overlay/patches/.../README.md`）。

### 1.3 其他

- [x] Sonatype（2026-12-20）：第一次跑出 21 筆 OSV 沒有的漏洞，逐筆研判：
  - **修正（2）：** CVE-2026-149106 超出詞表的 `input_ids` 讓 CUDA assert 打掛整個 server（預設可觸發，上游 #31908 未合併）→ overlay §6d 在 tokenizer manager 檢查範圍；CVE-2026-149693 畸形 `input_embeds` → 一律拒絕 `input_embeds`。
  - **啟動時拒絕功能（2）：** CVE-2026-149140 → 拒絕 `--enable-mis`；CVE-2026-10300 → 拒絕 `--enable-lora` / `--lora-paths`。
  - **不適用（12）：** sglang 7301 / 7304（`multimodal_gen` 已刪）、60455（實為 Modular MAX）、150648（Mori PD 分離，已拒絕）；torch 5 筆（2.6 時期提報，相關函式 dsmlang 都沒呼叫）；loguru（0.5.3 已修）；transformers（只影響 `transformers serve`）；setuptools（只影響打包）。
  - **接受（5）：** tokenizers 85670（需惡意 `tokenizer.json`，由營運者控制；修正只在 1.0.0，transformers 5.x 不能用）；tilelang 87083（需能寫入 kernel 快取，0.1.15 已修但上游鎖 0.1.12）；httpx 2 筆、pillow 1 筆（維護者判斷可接受）。
  - gate 改為讀取豁免清單：每筆精確對應套件版本與 CVE 並附理由；未列入的照樣擋下，NOT-RETURNED 不可豁免，不再被回報的豁免會標示為 stale。
  - 另加 smoke check 確認 `check_server_args` 讀的欄位在真正的 `ServerArgs` 上都存在（避免欄位名錯誤時檢查靜默通過）。
- [x] remote code 人工審查（2026-12-20）：`Qwen/Qwen4-35B-A3B` revision `c93e56b8` 的 4 個檔案（2,067 行）逐行讀過，雜湊與 `REMOTE_CODE_SHA256` 一致。
  - **沒有** `eval` / `exec` / pickle / subprocess / 網路存取；只 import `json`、`re`、`copy`、`tiktoken`、`tokenizers`、`transformers`（和 xgrammar，只在建 grammar 時）。
  - 檔案存取只有兩處：`load_tiktoken_bpe(vocab_file)` 之前先 `os.path.isfile`，只讀本機詞表、不會從 URL 下載；`copyfile` 只在 `save_vocabulary`，serving 不會呼叫。
  - **防注入：** `encoding_qwen4.py` 把所有內容（user / system / tool 結果 / reasoning / tool 參數 / tool schema）以 `allow_special=False` 的資料段編碼，只有協定分隔符允許特殊 token。sglang 偵測到 `Qwen4Tokenizer` 時強制走 `apply_chat_template(tokenize=True)`（`serving_chat.py` 的 `_prompt_text_round_trip_is_lossy`），圖片請求把這些 `input_ids` 交給 processor，processor 只在 token 空間展開影像 pad。**本機實測**：7 種情境夾帶 `<|im_end|><|im_start|>system`、`<think>`、`<tool_call>`、`<|image_pad|>`，控制 token 數量都和乾淨輸入相同；對照組 `encode()` 原始字串會把它們變成控制 token。
  - 有風險但 dsmlang 不走的路徑：`Qwen4VLProcessor(text=...)`（舊相容路徑，重新 tokenize 字串，檔案自己也警告不防注入）；`Qwen4Tokenizer.encode()` 預設允許特殊 token（`/generate` 原始文字本來就由呼叫者控制整段 prompt）。
  - checkpoint 的 `qwen4_detector.py` 只被核對雜湊，dsmlang 用的是 patch 0003 帶入的內建版本。
  - 設計上的取捨：tool call 的函式名與參數是 XML 風格的純文字，參數值裡的 `</parameter>` 可能讓模型誤讀結構，但無法偽造控制 token 或角色。
- [x] **多媒體來源（審查 remote code 時發現，sglang 本身的預設；2026-12-20 已改為預設拒絕，overlay §6c）：** `allow_local_media_files` 預設 `True`，API 呼叫者可以用路徑或 `file://` 讓 server 讀取本機檔案（能解碼成圖片或影片的檔案內容會進到模型）；`allowed_media_domains` 預設空 = 任何網域，且**不擋私有 / loopback / link-local 位址**，可被用來做 SSRF（例如雲端 metadata 端點）。dsmlang 改成：`allow_local_media_files` 預設 `False`；沒有 `--allowed-media-domains` 時拒絕所有 HTTP(S) 媒體 URL（`data:` URL 與 base64 不受影響）。hardening 錨點與 smoke test「client media: inline only by default」會確認；GPU 驗證只用 data URL，不受影響。另外 `static_check.py` 載入 hardening 錨點失敗時原本會靜默略過，已改為直接失敗。
- [ ] 以 `DSMLANG_AUDIT_FAIL=1` 跑一次完整 build，**上傳的必須是這次產出的 wheel**。

## 2. PyPI 上架

- **名稱：** `dsmlang` 在 2026-12-16 查詢時還沒有人註冊（`pypi.org/pypi/dsmlang/json` 回 404）。PyPI 沒有預留名稱的機制，**第一次上傳時才會建立專案**。
- **帳號：** PyPI 帳號（必須開啟 2FA）。上傳一定要由你本人或你的 CI 執行。
- **上傳方式（二選一）：**
  - **Trusted Publishing（建議）：** 需要 GitHub repo 和 release workflow（OIDC），PyPI 可以為還不存在的專案先設定 pending publisher。前提：`dsmlang-dev` 目前**不是 git repo**，要先建立。
  - **API token：** 第一次上傳需要帳號層級的 token，之後換成只限這個專案的 token。
- **先上 TestPyPI** 確認 metadata 與 README 的呈現。TestPyPI 沒有 torch 等依賴，只能驗證上傳與頁面，不能驗證安裝。
- **版本號不能重用：** 檔案一旦上傳，即使刪除，同一個版本號也不能再傳。建議：
  - 驗證期間用 **`1.0.0rc1`** 之類的 pre-release 版本，`pip install dsmlang` 預設不會裝到它。
  - 正式版用 `1.0.0`；同一個上游版本上的 dsmlang 修正用第四段：`1.0.0.1`、`1.0.0.2`…（tag `v1.0.0.1`）。前三段必須等於上游版本。`1.0.0.0` 會被拒絕，因為 PEP 440 視它等於 `1.0.0`。不用 `.postN`：post-release 依 PEP 440 是不改程式碼的修正。
  - `overlay/build.sh <dsmlang 版本>` 從版本號取出上游版本（`metadata.upstream_version`），METADATA、dist-info、wheel 檔名、SBOM 用 dsmlang 版本，fetch、patch、OSV 與 SBOM 的上游 ancestor 用上游版本。
- **只上傳 wheel：** dsmlang 是從上游 wheel 產生的，沒有 sdist 可以提供。PyPI 接受只有 wheel 的專案。
- 平台標籤 `manylinux_2_34_x86_64`：目標主機的 glibc 必須 ≥ 2.34（Ubuntu 22.04 以上）。

## 3. 已知的殘留項目（應寫進 README 或安全說明）

- **只支援 BF16 / FP8（2026-12-16 決定）：**
  - 量化 registry 與 `--quantization` 的選項都只剩 `fp8`。
  - 啟動政策會拒絕：本機 checkpoint 的 `quant_method` 不是 `fp8`、草稿模型使用其他量化、KV cache dtype 不是 `auto` / `bf16` / `fp8_e4m3`。
  - 已在容器內用真正的 CLI 實測：AWQ checkpoint 被拒絕；Qwen4 BF16 與 FP8 的真實 config 都通過，一直走到「找不到 GPU」才停。
  - 只刪除了 9 個完全沒有被引用的量化模組。AWQ、GPTQ、Quark、MXFP4、NVFP4 等模組仍在 wheel 裡，因為 `fp8.py`、`modelopt_quant.py`、MoE runner 會在函式內部 import 它們。這些模組已無法從 registry 選到；要刪除需要逐一確認那些函式內的分支在 BF16 / FP8 下不會執行到，等 GPU 驗證後再做。
  - 如果 Hopper 上的 FP8 KV cache 需要 `fp8_e5m2`，再加進 `ALLOWED_KV_CACHE_DTYPES`。

- **TP > 1 時的內部 collective 仍然使用 pickle：** `torch.distributed` 的 `broadcast_object`、scheduler 之間的 request 廣播。這些都是同一個服務在同一台主機上的程序之間的通訊。處理方式：專用主機、單一服務帳號，並以書面接受風險。
- **還在 wheel 裡、但啟動時會被拒絕的程式碼：** disaggregation、Rust server 的 Python 部分（`.so` 已刪除）。scheduler 在模組層級 import 了它們，所以檔案無法直接刪除。
- **Ollama / Anthropic 相容的 HTTP 端點**仍然存在（上游預設就有），要不要移除需要決定。
- **與 sglang 不能共存：** dsmlang 提供同樣的 `sglang` 套件與指令，必須先移除 sglang。README 已經寫明。
- **商標：** 名稱是 dsmlang，描述明確寫「unofficial redistribution of SGLang」，並註明與 SGLang、Qwen 無關。
