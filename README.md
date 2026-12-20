# 台灣企業違約回升的來源分解：重現資料包

本資料包對應 2026 年前瞻金融研究競賽「金融市場信用風險管理」主題的研究報告〈台灣企業違約回升的來源分解：共同信用循環、紓困退場與供應鏈外溢〉，內含全部分析程式、公開資料、分析輸出與報告圖表，以及正文因篇幅未列出的[補充資料](補充資料.md)。

## 內容

| 路徑 | 內容 |
|---|---|
| [`補充資料.md`](補充資料.md) | 補充資料 A 至 G：產業對照、紓困效果穩健性的逐項結果與逐半年估計、疫情前趨勢檢定、公司解散率、產業關聯矩陣與輔助網絡設計、非對稱損失下的核貸門檻、Vasicek 架構階層貝氏估計的設定與完整結果 |
| `程式/` | 分析程式（Python）與一次重跑全部分析的 `run_all.ps1` |
| `程式/輸出/` | 分析輸出（文字檔），正文與補充資料的數字都可在這裡核對 |
| `程式/圖表/` | 報告圖 1 至圖 4 與補充資料的圖 B1、C1、D1（PNG 300 dpi、SVG）；`圖說.md` 列出建議圖說與檔名對照（檔名的 `fig4`、`fig5`、`fig6` 分別是圖 B1、圖 C1 與圖 4）；`figures_log.txt` 記錄重算數字與分析輸出的比對 |
| `OpenData/` | 聯徵開放資料（公開）與原始說明檔 |
| `公司登記家數及實收資本額異動─按行業別分/` | 經濟部公司登記統計（公開），每月一檔，2011 年 12 月至 2026 年 10 月 |
| `經濟部指數/` | 主計總處 110 年產業關聯表（公開）；資料夾名稱沿用原始專案，程式依此路徑讀檔 |
| `企業金融之整體及各產業別違約率及信用評分統計數據/` | 聯徵企業違約率與信用評分原始檔（經聯徵中心同意放入），欄位說明見該資料夾的 README |
| `requirements.txt` | Python 套件版本 |

## 資料來源

| 資料 | 檔案 | 來源 | 期間 | 公開性 |
|---|---|---|---|---|
| 企業違約率（整體與 9 產業） | `ban_default.CSV`、`ban_default_industry.CSV` | 聯徵中心，競賽提供 | 2021/1–2025/7，月 | 非公開，經同意放入 |
| 企業信用評分（整體與 9 產業） | `ban_score.CSV`、`ban_score_industry.CSV` | 聯徵中心，競賽提供 | 2021/1–2026/7，月 | 非公開，經同意放入 |
| 各產業企業借款家數 | `OpenData/corporate_loan_industry.csv`（說明：`instruction_industry.doc`） | 聯徵中心 [OpenData 專區](https://www.jcic.org.tw/main_ch/download_page.aspx?uid=213&pid=190) | 2012/5–2026/7，月 | 公開 |
| 各產業資產、負債、淨利總和 | `OpenData/ASSET_AMT.csv`、`DEBT_AMT.csv`、`NI_AMT.csv`（說明：`Instruction_Asset.docx` 等） | 聯徵中心 [OpenData 專區](https://www.jcic.org.tw/main_ch/download_page.aspx?uid=213&pid=190) | 2012–2024，年 | 公開 |
| 110 年產業關聯表：63 部門生產者價格交易表、國內關聯程度表 | `經濟部指數/f110c16.xml`、`f110c23.xml` | 行政院主計總處；政府資料開放平臺 [173529](https://data.gov.tw/dataset/173529)、[173541](https://data.gov.tw/dataset/173541) | 2021，靜態 | 公開 |
| 公司登記家數及實收資本額異動（按行業別） | `公司登記家數及實收資本額異動─按行業別分/YYYYMM.csv` | 經濟部；政府資料開放平臺 [9347](https://data.gov.tw/dataset/9347) | 2011/12–2026/10，月 | 公開 |

**公開資料**：資料包附上分析時使用的檔案。授權與引用方式以各資料來源的說明為準；政府資料開放平臺的資料集多採政府資料開放授權條款第 1 版，使用時須註明來源。從來源重新下載的檔案會多出較新的期間，部分輸出（例如 2026 年的解散率）會因此改變。

**聯徵資料**：企業違約率與信用評分是聯徵中心提供給競賽參賽隊伍的非公開資料。原始檔與由其算出的分析輸出、圖表、補充資料，經聯徵中心同意放入本資料包；轉載或其他用途請洽聯徵中心。

## 環境

- 測試環境：Windows 11、Windows PowerShell 5.1、Python 3.13.9（Anaconda）；套件版本見 `requirements.txt`（numpy、pandas、scipy、matplotlib）。
- 圖表字型為微軟正黑體（Windows 內建）。其他作業系統請把 `程式/figures.py` 開頭的 `font.family` 改成系統上的中文字型。
- 記憶體：`layer3.py` 一次處理 1 萬組排列，一般筆電即可。

## 執行

在資料包根目錄安裝套件並重跑全部分析，輸出會覆蓋 `程式/輸出/` 與 `程式/圖表/`：

```powershell
pip install -r requirements.txt
```

```powershell
powershell -ExecutionPolicy Bypass -File 程式\run_all.ps1
```

輸出到別的資料夾，方便和附上的結果比對：

```powershell
powershell -ExecutionPolicy Bypass -File 程式\run_all.ps1 -Out 比對用輸出 -Fig 比對用圖表
```

單獨跑一支（第一個參數是資料根目錄，第二個是輸出檔）：

```powershell
python 程式\ci.py . 程式\輸出\ci.txt
```

執行時間約 10 分鐘至 1 小時，視電腦與電源設定而定。最久的是 `pretrend.py`、`window.py` 與 `base.py`，因為信賴區間由檢定反推，每個候選值都要重算全部排列；階層貝氏的三支程式合計約 1 至 3 分鐘。

`figures.py` 最後執行，會先用原始資料重算圖上的估計值，再和分析輸出比對，不一致就停止並回報 FAILED。

**重現測試（2026-12-18）**：用本資料包的程式與資料重跑 `run_all.ps1` 列出的全部 20 項工作，輸出到另一個資料夾（為節省時間，部分工作同時執行）。20 項都成功，19 個輸出檔、`figures_log.txt` 與 7 張 PNG 和附上的版本完全相同。拿掉聯徵原始檔時，只用公開資料的 `pretrend.py`、`trendadj.py` 與 `輔助/` 仍可執行，5 個輸出也逐字相同（2026-12-13 測試）。

## 正文數字與輸出檔對照

| 正文位置 | 內容 | 輸出檔（`程式/輸出/`） |
|---|---|---|
| 摘要、第 1.1 節 | 整體違約率的年平均、信用評分平均值的範圍、2022 年 8 月評分跳升與扣除後的範圍 | `desc.txt` |
| 第 3.1、3.3 節 | 紓困期間借款家數；暴露度、控制變數與 2021 年上半年違約率的相關 | `desc.txt`、`base.txt` 第 1 節 |
| 第 3.3 節 | 暴露度終點改為 2020 年 12 月時與主版本的相關 | `window.txt` 第 1 節 |
| 表 2 | 違約率、倍數、probit 上升、暴露度、負債比 | `desc.txt` |
| 表 2 | 偏離共同部分 $u_i$、間接出口曝險 | `layer3.txt` 第 (b) 節 |
| 表 2 | 直接出口比例 | `topicB.txt` 第 1 節（export/output） |
| 第 5.1 節、圖 2、表 3 | 共同部分 93.7%；紓困、上下游、出口衝擊的解釋比例 | `ci.txt`、`ctrl18.txt`、`layer3.txt`；換算見 `程式/圖表/figures_log.txt` |
| 摘要、表 3 | 階層貝氏估計；排除金屬業 | `vasicek_hb.txt`、`vasicek_hb_export.txt`；`export_loo.txt` |
| 第 5.2 節 | 月資料的平方和分解 | `layer3.txt`（Panel） |
| 第 5.2 節 | 共同部分的區間、共同因子 | `vasicek_hb.txt` 第 2 節 |
| 第 5.2 節 | 共同上升換算成系統因子的變動 | `vasicek_hb.txt` 第 7 節；見補充資料 G6 |
| 第 5.2 節 | 疫情前負債比與違約上升（升息管道） | `ctrl18.txt`（Rate channel）、`vasicek_hb.txt` 第 3 節 |
| 第 5.3 節 | 紓困上限占總變動與產業差異的比例 | `ctrl18.txt`（Main spec as shares） |
| 第 5.3 節、圖 3 | 紓困暴露效果與穩健性 | `ci.txt`、`ctrl18.txt`、`base.txt`、`window.txt`、`ctrl_trend.txt`；逐項見補充資料 B1 至 B4 |
| 第 5.3 節 | 逐半年估計 | `程式/圖表/figures_log.txt`（fig4）；見補充資料 B5、圖 B1 |
| 第 5.3 節 | 疫情前趨勢檢定（基期 2017 年） | `pretrend_b2017.txt`；基期 2019 年見 `pretrend.txt`；見補充資料 C、圖 C1 |
| 第 5.3 節 | 退場後的解散率 | `trendadj.txt`；見補充資料 D、圖 D1 |
| 第 5.4 節、圖 4 | 上下游連結、出口衝擊、輔助網絡設計 | `topicB.txt`、`layer3.txt`；完整結果見補充資料 E |
| 第 5.4 節 | 出口衝擊的階層貝氏估計、逐一排除產業 | `vasicek_hb_export.txt`、`export_loo.txt`；見補充資料 G5 |
| 第 5.5 節 | 抽樣誤差、產業偏離、紓困上限的先驗敏感度 | `vasicek_hb.txt` 第 0、3、4、6 節；見補充資料 G2 至 G4 |
| 第 6.1 節 | 非對稱損失下的核貸門檻 | `threshold.txt`；完整結果見補充資料 F |
| 補充資料 B1 | 2019 年零售、服務業負債比；服務業 ROA 的變化 | `window.txt` 第 3 節 |

第 1.1 節的紓困貸款戶數與期限、第 6.1 節的存放款利差與 LGD 引自文獻，來源列在報告的參考文獻。

## 程式

| 程式 | 輸出 | 內容 |
|---|---|---|
| `common.py` | （共用） | 讀檔、新舊產業代碼對照、probit 轉換、精確隨機化推論函數 |
| `desc.py` | `desc.txt` | 各產業違約率、倍數、probit 上升、暴露度、借款家數、疫情前負債比與 ROA；整體違約率與評分；2022 年 8 月評分定義調整的跳升 |
| `ci.py` | `ci.txt` | 共同部分比例；紓困效果的信賴區間 |
| `ctrl18.py` | `ctrl18.txt` | 主規格：控制疫情前負債比或 ROA（2015–18、2016–18、2017–19）；主規格換算成解釋比例；負債比與違約上升的相關 |
| `base.py` | `base.txt` | 基期選擇；控制基期違約率（不良控制）的對照；其他疫情前控制變數 |
| `window.py` | `window.txt` | 暴露度衡量期間、控制變數年份 |
| `later.py` | `later.txt` | 以 2019 至 2024 年衡量的控制變數（對照用，正文未採用） |
| `pretrend.py` | `pretrend.txt`（基期 2019）、`pretrend_b2017.txt`（基期 2017） | 疫情前趨勢檢定：ROA、負債比、新設立率、解散率 |
| `ctrl_trend.py` | `ctrl_trend.txt` | 以疫情前解散率趨勢為控制的紓困效果 |
| `trendadj.py` | `trendadj.txt` | 2012 至 2026 年解散率，扣除暴露度別的疫情前趨勢 |
| `topicB.py` | `topicB.txt` | 產業關聯表權重、QAP、出口衝擊傳遞、時間落後模型 |
| `layer3.py` | `layer3.txt` | 供應鏈層換算成解釋比例；空間自我迴歸與 9! 假網絡；月資料分解 |
| `threshold.py` | `threshold.txt` | 非對稱損失下的核貸門檻：共同循環換算成門檻調整，利差與 LGD 的敏感度、各產業結果 |
| `vasicek_hb.py` | `vasicek_hb.txt` | Vasicek 架構的階層貝氏估計（正文式 (6)）：共同部分的區間、紓困與負債比的效果、扣除抽樣誤差後的產業偏離、先驗敏感度、換算成系統因子的變動 |
| `vasicek_hb_export.py` | `vasicek_hb_export.txt` | 以同一模型估計出口管道，並與精確隨機化推論比較 |
| `export_loo.py` | `export_loo.txt` | 出口迴歸逐一排除一個產業 |
| `topicA.py` | `topicA.txt` | 紓困暴露度、借款家數退出分解、評分分配變化、單因子基準 |
| `figures.py` | `程式/圖表/` | 報告圖 1 至圖 4 與補充資料的圖 B1、C1、D1 |
| `輔助/io_names.py` | `io_names.txt` | 產業關聯表 63 部門名稱 |
| `輔助/reg_names.py` | `reg_names.txt` | 公司登記統計歷年行業名稱 |

`topicA.py` 與 `topicB.py` 是研究初期分開分析兩個題目時寫的，其中兩段已被取代，正文不採用：`topicA.py` 控制 2021H1 違約率的事件研究是不良控制，正文改用疫情前財務指標（`ctrl18.py`）；`topicA.py` 第 2 段的公司解散率以 2017 至 2019 年為疫情前比較期，包含清查殭屍公司的年份，正文改用 `pretrend.py`（基期 2017）與 `trendadj.py`。
