# 评测工具链

[Part C 动态划分](../docs/architecture/PART_C.md) 的 Cloud 仅指 Windows PC。下面的示例 IP 请替换为电脑的实际局域网地址。AUTO 实验应提前准备端侧模型，在手机上选 AUTO 后用 `--mode auto` 标记实验。`--mode` 和 `--url` 只记录元数据，不会修改手机设置。

已有报告和核验过的 CSV、JSON 见[实验结果索引](results/README.md)。新采集的日志和中间文件放在 `eval/runs/`，Git 会忽略该目录。

## 组成

| 文件 | 作用 |
|---|---|
| `run_trials.py` | 自动跑 N 次回放：点"清空并开始新一轮测量"→点 REPLAY→等待，同时开 collect.mjs |
| `stats.py` | 把一次或多次运行的 `events.ndjson` 汇总成 `report.md` + `summary.csv` |
| `join_server.py` | 把 App 日志和服务器 `p1.jsonl` 按 `request_id` 合并 |
| [compare_auto_v3.py](compare_auto_v3.py) | 用三台设备的 AUTO 3.0 组句和 P2 回放记录重建对照表 |
| [netem.md](../docs/archive/netem.md) | Part B 历史 Linux 环境记录，当前 Windows PC 实验不使用 |

计时本身（`PerfTrace`）和原始采集（`performance-tools/collect.mjs`）是现成的，这里补的是编排、合并、统计、出表。

## 前置条件

1. **计时包**：`.\gradlew.bat :app:assembleDebug -Psign2speakTiming=true`
   包名 `com.sign2speak.app.perf`。不带这个参数就没有 `S2S_PERF` 日志。
2. 手机已装计时包，`adb devices` 只有一个 `device`。
3. App 里完成一次性配置：
   - 下载页点 **Skip**（远端 P1/P2 不需要 2.58 GB 模型）
   - 右上角选 **`AUTO`** / **`P0`**、**`P1`** 或 **`P2`**
   - **`Cloud`** 填 `http://192.168.1.10:8080` 和 token
   - P2 还需要服务端 `classifier_loaded=true`（`curl /healthz`）
   - 点 **`.BIN`** 选一次素材（脚本无法代劳系统文件选择器）
4. 屏幕常亮、App 前台、后台清理干净；**充电状态全程一致**。

## 跑一个条件

```powershell
uv run python eval/run_trials.py `
  --condition p2-rtt0 --reps 30 `
  --clip-seconds 17 --settle-seconds 8 `
  --mode p2 --url http://192.168.1.10:8080
```

脚本会：
- 在 `eval/runs/<condition>_<时间戳>/` 下开一个采集目录，写 `meta.json`
- 每轮点"清空并开始新一轮测量"、点 REPLAY、等 `clip + settle` 秒
- 结束时提示分析命令

如果找不到按钮文字（Compose 语义没暴露），用 `--no-tap`，脚本会等你按回车。

## 分析

### Part C 固定五词和断网恢复

使用专用 USB 测试平板，前台打开计时版，设置 friendly，点击 SPK 切到 MUTE，选择素材并等到 REPLAY 出现。先确认 Cloud 指向本机电脑且本地模型已就绪。每次使用新输出目录。脚本退出后检查 Wi-Fi 和应用状态。

```powershell
python eval/part_c_fixed.py --device <serial> --out eval/runs/fixed --reps 30
python eval/stats.py eval/runs/fixed --compare-auto
python eval/part_c_fixed.py --device <serial> --out eval/runs/recovery --wifi-cycles 3
python eval/verify_fixed.py eval/runs/fixed eval/runs/recovery --server .edge/p1.jsonl --out eval/runs/verified
```

第一条命令按 AUTO、P1、P0 顺序测试。第三条会临时关闭并恢复平板 Wi-Fi，仅用于已授权的专用测试设备，要求使用 USB 且初始 Wi-Fi 开启。关闭后等待 8 秒，开启后默认等待 12 秒再提交。补测使用新目录并增加 `--restore-seconds 25`。等待从系统 Wi-Fi 开关变化开始，不代表网络已连通。此组只测下一次提交的选路，不测断网瞬间的请求超时。

每组预热单独写入 `warmup.ndjson`。最后一条命令按会话和请求编号核对 PC 日志并保存匹配记录，若存在失败或不匹配会报错，应回到原始日志分析。统计表中 M5 取客户端的 `submit_to_return_ms`，P50 为中位数，P95 为最近秩。

### 通用分析

已有 P0、P1 基线时，可以只采集 AUTO。下面两组在同一应用会话中按顺序运行，第二组沿用第一组的估计。保持 Wi-Fi 连接，使用本机 Windows PC 的实际局域网地址。

```powershell
python eval/part_c_fixed.py --device <serial> --out eval/runs/auto-only --auto-only --reps 30
python eval/part_c_fixed.py --device <serial> --out eval/runs/auto-queue --load-pc 192.168.60.210
python eval/verify_fixed.py eval/runs/auto-only eval/runs/auto-queue --server .edge/p1.jsonl --out eval/runs/auto-verified
```

`--load-pc` 仅用于独占实验的本机 8080 服务。先采集一次空闲提交，然后循环三次。每轮由电脑端 6 个并发客户端持续提交固定五词，6 秒后触发手机 AUTO 提交。停止追加负载并等待在途请求完成，再等 7 秒采集恢复样本。负载请求单独写入 load.ndjson，不计入手机试次。以手机日志中的 queue_depth 和切换原因验证是否确实触发了负载感知选择。

```powershell
uv run python eval/stats.py eval/runs
```

对比累计等待时间时，将同一台设备、相同输入和网络变化序列的三次运行放在一个独立目录，分别标记为 `p0`、`p1`、`auto`。运行 `python eval/stats.py <目录> --compare-auto`。脚本按提交顺序逐句核对词元，只在三组都成功且静态组未回退的记录上计算收益，报告匹配数量。各组原始失败和回退仍在分组统计中保留。离线自测用 `python eval/test_auto_stats.py`。

输出 `eval/runs/analysis/report.md`（按条件分组的中位数/P95 表）、`summary.csv`、`m3.csv`（逐窗口）和 `m3_summary.csv`（每轮窗口/丢窗/字节汇总）。

两端合并：

```powershell
uv run python eval/join_server.py `
  --events eval/runs/<run>/events.ndjson `
  --server <从服务器拷下来的 p1.jsonl> `
  --out eval/runs/<run>/joined.csv
```

## 产出的指标

| 指标 | 来源 |
|---|---|
| 词元识别 `hand_detected→50%` | `word_started` → `word_recognized` |
| 组句 `提交→文本返回` | `sentence_submitted` → `sentence_returned` |
| 客户端总耗时 | `sentence_returned.client_ms` |
| 服务器排队 / 推理 | `server_queue_ms` / `server_inference_ms`（或 p1.jsonl） |
| 网络开销 | `client_ms - queue - inference`（含 HTTP + 末段 RTT） |
| 处理帧率 | `recognition_result.frame_observed_ns` 间隔 |
| 成功率 / 超时 / 回退 / 过期响应 | `generation_status`、`remote_*`、`stale_response` |
| P2 窗口 `提交→返回` | `m3_window_submitted` → `m3_window_returned` |
| P2 服务端分段 | `server_queue_ms` / `preprocess_ms` / `inference_ms` / `vote_ms` / `total_ms` |
| P2 网络开销 | `client_ms - server_total_ms` |
| P2 丢窗 / 字节 | `m3_window_dropped`、`m3_window_submitted.bytes`、`m3_window_returned.bytes_down` |

## 已知缺口（代码侧）

1. **`RemoteGlossToText` 不发 `generation_status`**，导致远程句子在旧版 `sentences.csv` 里状态缺失。
   `stats.py` 会回退读取 `sentence_returned.status`，但 `collect.mjs` 的 CSV 仍是空。建议在
   `GlossToText.kt` 的远端分支补发一行 `generation_status`。
2. **两端 session 不同**：App 发的是 `appSessionId-epoch`，PerfTrace 日志的 `session` 是另一个 UUID。
   因此 `join_server.py` 按 `request_id` 合并；同一次采集内唯一，重启 App 会从 1 重新计数。
3. `run_trials.py` 只重复同一段素材；多素材随机顺序需要扩展参数（按 `--clips` 列表）。
4. **P2 的 M3 请求没有加入 `join_server.py`**：手机日志已带服务端分段耗时，单基线够用；需要与
   `p2.jsonl` 逐窗对拍时按 `window_id` + `body_sha256` 合并（服务端日志字段见
   `server/docs/P2_PROTOCOL.md`）。
5. **P2 无手窗口不上传**：这是为降低空转流量做的刻意偏差；服务端用 `episode_id` 变化清投票历史。
6. `run_trials.py` 仍不能自动切换 P0/P1/P2；模式需在 App 里先选好。
## Part C 2.0 回放与同条件对照

计时版先静音、选择同一个本地片段并等待 REPLAY。确认校准结束。回放会按 P1、P2、AUTO 顺序采集，片尾尝试手动提交剩余词元。保留未生成、手动提交和多次提交的轮次。

```powershell
python eval/part_c_fixed.py --device $serial --out $clips --replay --reps 5
python eval/verify_replay.py $clips --m3 .edge/p2.jsonl --m5 .edge/p1.jsonl --out replays.csv
```

每个条件用单独输出目录执行 `python eval/part_c_fixed.py --device $serial --out $out --load-pc $pc --comparison $strategy`。目录名采用两位序号加策略名，例如 `01-AUTO-v1`。标签仅指定当前已安装版本，须先核对 APK 哈希。每次预热后按空闲、2 客户端、6 客户端、恢复顺序提交相同五词。OPPO 使用以下顺序，让每种策略在每个位置出现一次。

| 轮次 | 第一组 | 第二组 | 第三组 | 第四组 |
|---|---|---|---|---|
| 1 | AUTO-v1 | P0 | P1 | AUTO-v2 |
| 2 | AUTO-v2 | P1 | P0 | AUTO-v1 |
| 3 | P0 | AUTO-v1 | AUTO-v2 | P1 |
| 4 | P1 | AUTO-v2 | AUTO-v1 | P0 |

在仓库根目录设置实验目录 `$r` 后核验。若存在 depth.ndjson，核验器要求预热和四个阶段齐全且顺序相同。pc_depth 是电脑在点击前的瞬时读数，queue_depth 是 AUTO 用于决策的探测值。切换次数只统计同组四个正式样本之间的变化。

```powershell
$roots = Get-ChildItem $r -Directory | Where-Object Name -Match '^[0-9]{2}-' | Sort-Object Name | ForEach-Object FullName
python -B eval/verify_fixed.py @roots --server .edge/p1.jsonl --out "$r/verified"
```

## AUTO 3.0 单设备网络变化

在已有受限局域网规则下使用专用服务进程，设置本机地址 `$pc`、平板地址 `$tablet`、USB 序列号 `$serial` 和新的实验目录 `$r`。服务和采集端使用同一个配置文件。不要覆盖已有实验。正常启动省略两个测试选项。

```powershell
New-Item -ItemType Directory $r -ErrorAction Stop
Set-Content "$r/profile.json" -Value '{}' -Encoding ascii
python server/edge.py --host $pc --test-client $tablet --test-link "$r/profile.json"
```

另开终端，在平板计时版静音、已完成校准和回放后运行。三个输出目录必须分别保留。

```powershell
python eval/part_c_fixed.py --device $serial --out "$r/queue" --load-pc $pc
python eval/part_c_fixed.py --device $serial --out "$r/network" --test-link "$r/profile.json" --reps 3
python eval/part_c_fixed.py --device $serial --out "$r/windows" --test-link "$r/profile.json" --replay --reps 1
python eval/verify_fixed.py "$r/queue" "$r/network" --server .edge/p1.jsonl --out "$r/verified"
python eval/verify_replay.py "$r/windows" --m3 .edge/p2.jsonl --m5 .edge/p1.jsonl --out "$r/verified/replays.csv"
```

按客户端地址匹配，其他来源不加延迟。每次请求增加一次固定延迟，带宽阶段按每个消息体分块的字节数 × 8 / Mbps 换算传输时间。重传阶段按每块向上取整的 1460 字节段独立抽样，每个命中增加 200 ms，随机种子 1218。随机序列受探测顺序影响，以 profile.ndjson 为准。此模型不修改网卡，不模拟 TCP 拥塞控制，也不测量真实丢包。超时阶段给全部请求增加 1800 ms，拒绝阶段只对组句返回 503。两类故障分别检查主动选路和单次回退。
