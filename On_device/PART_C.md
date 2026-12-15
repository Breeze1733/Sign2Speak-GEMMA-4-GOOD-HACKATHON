# Part C · Android 与 Windows PC 的动态计算划分

Cloud 只指局域网中的 Windows GPU 电脑。手机沿用原 PC 的 `edge_url` 和 `edge_token`，忽略原公网配置。首次使用在相机页点 Cloud，输入电脑的局域网地址和配对 token，检查服务再保存。地址变化需重新输入 token。仅在可信网络使用 HTTP。选 AUTO 才会定期探测。P0 全本地，P1 卸载 M5，P2 卸载 M3 和 M5。AUTO 只在 P0 和 P1 间逐句选择。

## 组件与连接器

```mermaid
flowchart TB
  subgraph A[Android]
    V[M1 采集 → M2 关键点 → M3 分类] --> B[M4 断句]
    B -->|不可变词元序列| R[TranslationRouter]
    M[RuntimeMonitor] -->|健康快照| P[PartitionPolicy]
    H[PerformanceHistory] -->|两端预计耗时| P
    P -->|P0 / P1 / 不可用| R
    R -->|本地调用| L[M5 Local Gemma]
    L --> F[结果与会话检查]
    F -->|仅有效句子| S[M6 TTS]
    R -->|成功样本| H
    R --> D[DecisionTrace 界面及日志]
  end
  subgraph C[Windows PC]
    Q[队列与模型状态]
    G[M5 GPU 推理]
  end
  M <-->|GET /healthz| Q
  R -->|POST /translate| G
  G -->|文本和计时| R
  R -->|统一结果| F
```

## 从 Part B 到决策

### MatePad Pro 校准（2026-12-15）

[静态实验报告](../server/results/matepad-pro-static-local-vs-edge.md)和[原始分轮记录](../server/results/summaries/matepad-pro-static-local-vs-edge-trials.csv)覆盖三种模式，每组去掉预热后有 5 次有效固定输入。XYAO-W00 的 GPU 首次生成在 110 秒内未返回，因此该型号在当前应用的所有本地 M5 路径均使用 CPU，包括 P0、本地回退与 AUTO。其他型号继续优先使用 GPU。

| 五词输入 | 本地 CPU | 电脑 P1 |
|---|---:|---:|
| 实测中位数 | 5209.76 ms | 612.79 ms |
| 实测 P95 | 5233.32 ms | 768.52 ms |
| 初始估计 | 5209.76 ms | 推理 572.83 ms + 其余 82.05 ms |

电脑初始估计使用分别四舍五入的分项均值。[AUTO 真机实验](../server/results/matepad-pro-part-c.md)中，稳定网络下 30 次均选择 P1，累计等待比 P0 少 93.13%，比固定 P1 多 1.78%。六次断网均选择 P0。

15 次正式视频回放均未产生提交。计时版在回放结束后按“清空并开始新一轮测量”，再按 FIXED M5，待返回后再开始下一轮。固定输入为 `hungry water sleep food thankyou`，触发标记为 `fixed_five`，走实际组句路由。单独统计此组，不能计入视频识别成功率或完整交互时延。

### 其他设备及在线更新

- [手机与 PC 五词](../server/results/find-x9-ultra-local-edge-cloud-5-glosses.md) 预热后各 5 次。手机 P0 中位数 675.12 ms，PC P1 中位数 657.50 ms。PC 先验采用可相加的均值，推理 565.24 ms，其余 66.64 ms。两端差距不足以认定 PC 稳定更快。
- [M50 四词](../server/results/teclast-m50-local-vs-cloud-mixed-lengths.md) 仅取平板 P0 中位数 25099.97 ms。M50 对同一 PC 的配对结果仍待测。其他设备暂用手机先验。未知设备、未测句长均需后续校准。
- 按 1–3、4–6、7+ 词分别更新本地与 PC 推理时间。只有 AUTO 的有效结果更新内存中的 EWMA，权重 0.3。重启应用或重新保存目标会重置估计。实际本地回退只更新本地耗时。
- 云端预计耗时 = 推理 + max(健康检查 RTT，历史通信开销) + max(队列深度 × 推理，历史排队)。通信开销取客户端耗时扣除排队及推理后的非负值。队列深度不能代表正在执行任务的剩余时间。超过 15 秒无云端样本且有新探测时，重新采用通信先验并忽略旧排队值，允许复试。
- AUTO 前台每 5 秒探测，失败、模型版本不匹配或快照超过 15 秒时排除云端。首句以本地为基准，只有收益严格超过 100 ms 且超过当前预计耗时的 15% 才切换。当前路径不可用时立即改选。
- 云端连接超时 2 秒，读取超时按两倍预计耗时限制在 2–15 秒。连续两次云端组句失败后暂停 30 秒。云端失败最多回退本地一次，保留原请求 ID。两端均不可用时显示词元，不播报。自动选路不更改模式、不打断 M3、不清空缓冲。

## 验证与实验

仅 CPU 的 JVM 验证在 On_device 下执行 `.\gradlew.bat --offline :app:testDebugUnitTest -Psign2speakTiming=true`。模拟时钟、健康快照和组句结果，不绑定设备或服务器。

下表为实验设计。已完成 MatePad Pro 固定五词对照及 Wi-Fi 断开与恢复实验。每个稳定条件预热后目标 30 次，单独记录预热和所有失败，固定视频、词元、风格和提交方式。连续场景内保留学习状态。见 [采集工具](../eval/README.md)。

| 场景 | 控制与对照 | 观察 |
|---|---|---|
| 手机和平板 | P0、P1、AUTO，同一台电脑 | 设备对选择的影响 |
| 网络变化 | 分别改变 RTT、带宽、丢包率 | 切换点与恢复时间 |
| PC 排队 | 空闲、拥堵、恢复 | 预测误差与排队 |
| 句长 | 三档固定输入 | 分桶误差 |
| 故障 | 隔离测试客户端的网络再恢复 | 回退、无重复播报 |
| 动态序列 | 三模式重放相同的变化序列 | 累计等待时间与切换次数 |

P2 只作补充对照，分开统计识别差异。计时版按 request_id 关联 partition_decision、partition_result、sentence_returned、m5_payload。placement 是初选，source 是最终来源，switches 为当前路由实例累计切换数。误差取未回退成功请求的预测值与客户端执行耗时之差的绝对值。M5 字节数仅含已记录的 HTTP 消息体，不含头、探测及底层重传。提交至文本 P50/P95 另计等待及回退。用相同输入、相同成功集合比较 min(ΣP0, ΣP1) − ΣAUTO，另报失败率，避免把快速失败算成收益。

## 六分钟演示清单

- [ ] 0–1 分钟说明组件图与两台设备基线。
- [ ] 1–2 分钟展示固定 P0 和 P1 的相同输入。
- [ ] 2–4 分钟展示 AUTO 的预测、选择与实际耗时，演示平板卸载。
- [ ] 4–5 分钟展示测试客户端断网回退及恢复，核对只播报一次。
- [ ] 5–6 分钟展示统计结果和局限。答辩前按课程要求完整排练至少 10 次。
