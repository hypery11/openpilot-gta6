<p align="center">
  <img src="docs/img/logo.svg" alt="openpilot-gta6 logo" width="96">
</p>

<h1 align="center">openpilot-gta6</h1>

<p align="center">
  <b>讓 openpilot 只看畫面，開主機遊戲裡的車。</b><br>
  comma.ai 的開源駕駛輔助軟體，接上 Apple 晶片 Mac 收到的 PS5 遙控遊玩（Remote Play）畫面。<br>
  不改遊戲、不碰遊戲檔、不讀記憶體：它看到的就是你電視上的畫面，只動搖桿和扳機。
</p>

<p align="center">
  <a href="README.md">English</a> · <a href="#沒有主機也能試">沒有主機也能試</a> · <a href="#快速開始">快速開始</a> ·
  <a href="#分享你的行車">分享你的行車</a> · <a href="CONTRIBUTING.md">參與貢獻</a>
</p>

https://github.com/user-attachments/assets/bf499cb3-7b5d-481d-9fdc-d906c2efdd55

## 這是什麼

openpilot-gta6 把你自己主機的畫面送進 openpilot，再把 openpilot 的方向與車速指令轉成手把輸入。一碰實體手把，駕駛權立刻
回到你手上。遊戲是追尾鏡頭，所以畫面會先重投影成虛擬的擋風玻璃鏡頭再給 openpilot；openpilot 的規劃、控制與安全邏輯
照原樣執行，只有 [`opbridge/patches/`](opbridge/patches) 裡的少數修補。

在《俠盜獵車手 VI》故事模式中測試。與 Rockstar Games、Sony、comma.ai 皆無關係。

https://github.com/user-attachments/assets/2b3ac34c-f1d1-4481-9be2-d0e9e2db8aa0

## 沒有主機也能試

內建的模擬器跟主機橋接層講同一套協定，任何 Apple 晶片 Mac 都能跑完整的駕駛堆疊（含 openpilot）：

```bash
git clone https://github.com/hypery11/openpilot-gta6.git && cd openpilot-gta6
bash scripts/setup_mac.sh                     # Homebrew 套件、Python 環境（uv）、rpbridge、模型、測試
scripts/setup_openpilot.sh                    # 釘選版本的 openpilot＋我們的修補，用 Metal 建置
opbridge/simtest.sh simgta-vcam --e2e 3       # openpilot 開模擬器 120 秒，印出評分
uv run python tools/recovery_sim.py -v        # 卡住脫困的離線評測（不需要 openpilot 和主機，1 秒）
```

## 快速開始

需要：Apple 晶片的 Mac、在同一個區網並開啟遙控遊玩的 PS5、你自己的遊戲（離線故事模式）。

1. `bash scripts/setup_mac.sh` 和 `scripts/setup_openpilot.sh --big`。`setup_mac.sh` 會下載並建置釘選版本的
   [rpbridge](https://github.com/hypery11/rpbridge)（遙控遊玩用戶端）。
2. 用主機自己的 PIN 配對一次（**設定 → 系統 → 遙控遊玩 → 連結裝置**）：
   ```bash
   scripts/rpbridge.sh discover
   scripts/rpbridge.sh register --host 192.0.2.10 --psn-account-id 'AbCdEfGhIjk=' --pin 12345678
   ```
3. 各開一個終端機：
   ```bash
   scripts/run_bridge.sh                                 # 遙控遊玩：畫面進、手把出
   OPGTA6_MODEL=big OPGTA6_E2E_LONG=3 opbridge/launch_op.sh    # openpilot
   uv run python tools/rp_view.py                        # 即時畫面＋openpilot 疊圖，http://<mac>:8080
   scripts/assist.sh                                     # 待命：按兩下 Create 接手
   ```
4. 上車、在地圖設目的地、按兩下 **Create**。踩煞車、轉方向或再按兩下 Create 就交回給你。
   起步時請停在直路上、車道正中間，小地圖的導航線朝正前方。在彎道、路肩或車道線上起步，openpilot 一開始常常看不見車道。

`uv run python tools/doctor.py` 會逐項檢查，告訴你缺什麼。

## 架構

<p align="center"><img src="docs/img/architecture.svg" alt="主機畫面經過 rpbridge、opbridge 進 openpilot；方向與車速再轉成搖桿與扳機" width="900"></p>

所有參數都能用設定檔調整，大多可以邊開邊改（熱重載）：[docs/CONFIG.md](docs/CONFIG.md)。
每個功能在哪個檔案、對應哪個設定段、哪個測試、用什麼工具驗證：[docs/MODULES.md](docs/MODULES.md)（英文）。送 PR 前跑 `scripts/check.sh`。

## 分享你的行車

錄下來的每一趟，一個指令就能變成可以發的片段和成績卡（全部在你的 Mac 上產生）：

```bash
opbridge/run.sh --live --drive --record drive      # 開車時錄影（或用 scripts/assist.sh）
uv run python tools/share_drive.py                 # 最新一趟 → media/share/<run>/
```

產出：16:9 片段（README、issue 用）、9:16 直式片段（Shorts、Reels、TikTok，有即時車速與里程）、1200×630 成績卡、
寫好的貼文、填好的 Drive Report。片段沒有聲音，不會因為電台音樂被聲明版權。請保留浮水印和連結，別人才找得到這個專案。

把 Drive Report 開成 issue（**New issue → Drive report**）並附上 `run.jsonl`，你的成績就會上榜。只收遙測，影片留在你自己的頻道。

## 目前狀態（v0.11，openpilot 1.0）

以 [openpilot 1.0](https://github.com/commaai/openpilot/releases/tag/v1.0) 執行。會沿著有標線的路和小地圖路線以中等車速（約 60 km/h 以內）行駛、跟車、遇到路徑上的障礙物會煞車、卡住會自己倒車脫困。

- 在 openpilot 1.0 上錄下的 256 趟測試（2026 年 12 月 23 日至 2027 年 1 月 2 日）：**206 趟抵達目的地（80%）**。請小心解讀：這些都是短程（中位數約 1 公里），多半在同一個鄉間地區、有標線的公路上，而且避開了已知會出錯的地點，不代表整張地圖的成功率。
- **離開那個地區就差很多：18 趟只到了 10 趟**（市區、郊區和高速公路，多半是加高皮卡，已包含在 256 趟裡）。到達的 10 趟裡，有 3 趟是在同一段市區高速公路上試換車道的短程；不算這 3 趟，就是 15 趟到了 7 趟。有三趟開到了雙黃線左邊，還有一趟撞上了前方的機車騎士（見下方 v0.11）。另外三次沒有計入：一次是電腦過載，開了 20 秒就中斷；下一次受那次停車影響，一起步就結束；第三次是我們把車停在施工彎道的車道線上，openpilot 在那裡看不見車道，17 秒後就開出路面。
- 這些測試幾乎都是同一台小車。v0.4 起，開車時會察覺換成較高的車，鏡頭幾何和車速跟著調整；實車先用一台加高皮卡試過九趟（其中一趟撞車），也試過換回小車。
- v0.5 起，轉向會考慮遊戲真正的延遲。車輪壓到車道線的時間是 1.5%（9 趟公路測試），先前是 6.8%（69 趟，各種道路）；同樣兩個公路彎道則從 14–27% 降到 0–3%。
- v0.7 起，小地圖上「到目的地的距離」也拿來當車速表。最後一公里內，車速平均誤差從 3.3 降到 1.3 km/h，更遠時是 2.0（12 趟錄影）。沒有設目的地就和以前一樣只看畫面，仍可能不準，例如施工路段旁。
- 夜間在沒有路燈的空曠公路上，有時會無故減速。
- 大模型仍建議用 openpilot 1.0 之前的那一版（`--big`）；1.0 自己的可以用 `--springbok` 安裝。看同樣的錄影畫面，1.0 的模型比較少無故想減速（時間比例 7%，上一版 13%），但接近前車時也煞得比較輕。在模擬器以 60 km/h 進入連續急彎時，它沒有減速，三趟都偏出車道；上一版會先減到約 50 km/h，留在車道內。
- 無故煞車大多是我們自己造成的：車速估錯，車就忽快忽慢，駕駛模型再把每次變慢延續下去。現在 40 km/h 以上，模型想煞車的時間是 2%，先前是 9%（各只有約 3 分鐘，路段也不同）。
- 約 25 km/h 以下，踏板按住不放時，車子不是繼續滑行，就是重重停下。v0.7.1 起，程式改成每次放開油門 0.1 秒來輕煞。
- 遇到停止線會煞車，但不會停在線前。v0.7.2 在夜間用加高皮卡測試：兩次停下時車頭超過線約 0.5 到 1.5 公尺，一次以 3 km/h 滑過線。程式自己沿著導航路線進入轉彎時，openpilot 想停車的要求現在也算數；先前是以 11 km/h 直接滑過。
- 轉彎時，以及轉彎後到 openpilot 看見車道為止，由程式自己沿著小地圖上的導航路線開。路線靠近車子的那一段不是每張畫面都讀得到，所以車子會左右擺動。v0.8 起，把最近 0.8 秒讀到的路線合在一起用。比較穩，但沒有根治：用錄影重算，轉彎後方向盤每 10 秒仍來回約兩次（從 2.6 次降到 2.3 次），轉彎中約一次（從 1.6 次降到 1.0 次）。
- v0.9 起，到目的地會自己停車。時速 60 時，大約從最後 350 公尺開始減速，停在針前約 10 公尺的**車道內**；它不會靠邊停車，停下後請接手。實車試過兩趟，都在夜間：一趟平順停在針前 8 公尺；另一趟在施工路段，緊急煞車把工地的東西當成卡車，在針前 23 公尺就先把車停住。時速 60、離目的地只剩 120 公尺才接合的話，會來不及停。不想要這個功能，可以加上 `--stop-at-destination off`。
- v0.9.1 起，車子開到雙黃線左邊時會更早發現，並轉回自己的車道。程式會逐張畫面追蹤同一條黃線，也從原本只看前方 20 公尺延長到 50 公尺。在 501 趟錄影裡，追蹤黃線的部分報了 12 次越線，全部屬實，其中一半以前不會發現。它不能防止車子越線，也要有看得清楚的黃線才有用；實車行駛時還沒有遇到需要它出手的情況。
- v0.10 起，走哪條車道改看小地圖上的導航路線，因為遊戲會把路線畫在該走的那條車道上。以前只看「靠左行駛」「靠右行駛」的文字：250 趟錄影裡，因此換了 42 次車道，其中 32 次開始換的時候，路線還在車子自己的車道上，有幾次旁邊根本沒有車道。現在需要換車道時，它會打方向燈，旁邊有車就先等，再換過去。在市區高速公路上實車試過兩趟，兩種車、白天和夜間各一趟，兩次都換到了正確的車道；第二次壓過了兩條車道匯合處槽化線的最後約 20 公尺。遊戲很晚才把路線移到隔壁車道（第一趟大約在分岔前 60 公尺），車多時仍可能來不及。openpilot 要在約 35 km/h 以上才能換車道，所以市區的慢速路口幫助不大。
- **v0.10.0 有時太晚才要求換車道**，這時兩條車道之間已經有分隔島、護桶或防撞墊：用 250 趟錄影重算，38 次要求裡有 5 次是這樣。v0.10.1 起，會多確認 3.5 秒後那條車道還在旁邊，而且離路口或分岔不到 2.5 秒時不再要求換車道。同一批錄影現在會要求 30 次，那 5 次少了 4 次；剩下的一次，兩條車道之間是塑膠桿，仍然會要求。30 次裡大約有 7 次是多餘的，因為遊戲只是重畫了路線。
- **v0.11 起，改用更大的模型偵測車輛和行人。** 撞到機車騎士的那一趟，舊模型在 42 張畫面裡只有 4 張看到騎士，新模型有 35 張。用那段錄影重算，現在會在騎士前方約 14 公尺全力煞車；當時實車只放開了油門。用 63 趟錄影（113 分鐘）重算，行進中的煞車從 42 次變成 47 次，把自己的車頭當成前車而煞車的情況從 7 次變成 0 次。實車試過兩趟短程，路上都沒有人擋在前面，所以「會為行人停下」目前只在錄影上證實過。速度是在 M4 Pro 上量的，M1 有多快還不知道。
- 目前最長的一次連續接合：**10.6 分鐘、7.8 公里**（那一趟共 8.5 公里，95% 由 openpilot 開）。
- 還不可靠：路口（偶爾也會闖紅燈）、狹窄的市區道路、公路分岔、迴轉、夜間沒有路燈或標線的路、警察追逐、想找你打架的其他駕駛。在路口附近也可能把遠處的紅燈光或停車標誌誤認成紅燈，起步前最多等 35 秒。請預期需要介入。

## 參與

不同設備都有事可做：模擬器情境與評分、脫困評測、合成影像的感知測試、工具、移植、文件與翻譯都不需要主機；實機 Drive
Report 需要主機。issue 會標 `no-hardware-needed`、`needs-linux` 或 `needs-ps5-tester`。從 [CONTRIBUTING.md](CONTRIBUTING.md) 開始，中文問題請到 Discussions 的中文分類。

## 法律

獨立、非商業的業餘專案，與 Take-Two Interactive、Rockstar Games、Sony Interactive Entertainment、comma.ai 皆無關係，
也未獲其背書或贊助。repo 內沒有任何遊戲程式碼、遊戲檔案、素材或錄影；不修改、不修補、不讀取任何遊戲或主機的記憶體。
只限單機離線故事模式，不得用於線上、多人或任何商業用途。使用第三方軟體可能違反遊戲發行商或平台的服務條款，風險自負。
完整條文見 [README.md](README.md#legal)。

## 授權

[AGPL-3.0](LICENSE)；部分為 MIT（見 [REUSE.toml](REUSE.toml)）。
