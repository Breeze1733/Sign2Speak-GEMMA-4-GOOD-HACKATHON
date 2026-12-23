# 实验结果索引

按实验阶段查找报告。Part C 中的 Cloud 指 Windows 局域网电脑，早期静态实验还使用过阿里云。跨阶段对比时请先核对设备、节点和输入词数。

## AUTO 3.0

[三设备对照](auto-v3/devices-auto-v3.md)汇总了 OPPO Find X9 Ultra、MatePad Pro 和台电 M50 的组句与 P2 回放结果。[小米 MI 8 UD 补测](auto-v3/xiaomi-mi-8-ud-auto-v3.md)单独统计。

- [两台平板对照](auto-v3/tablets-auto-v3.md) · [MatePad Pro 排队与网络变化](auto-v3/matepad-pro-auto-v3.md)
- [三设备对照表 CSV](auto-v3/summaries/devices-auto-v3-comparison.csv) · [全部 AUTO 3.0 数据](auto-v3/summaries/)

在仓库根目录运行 `python eval/compare_auto_v3.py` 可用已核验的分轮数据重建三设备对照表，命令会覆盖上面的 CSV。

## 早期 AUTO

| 设备 | 实验报告 |
| --- | --- |
| OPPO Find X9 Ultra | [组句与排队](auto-early/oppo-find-x9-ultra-part-c.md) · [四策略对照](auto-early/oppo-find-x9-ultra-part-c-v2.md) |
| MatePad Pro | [固定五词与断网恢复](auto-early/matepad-pro-part-c.md) |
| 台电 M50 | [两级 AUTO](auto-early/teclast-m50-part-c-v2.md) |

[早期 AUTO 数据](auto-early/summaries/) · [动态划分设计](../../docs/architecture/PART_C.md)

## 静态划分

| 设备 | 实验报告 |
| --- | --- |
| OPPO Find X9 Ultra | [本地与阿里云，四词](static/find-x9-ultra-local-vs-cloud-4-glosses.md) · [本地、局域网电脑与阿里云，五词](static/find-x9-ultra-local-edge-cloud-5-glosses.md) |
| MatePad Pro | [本地与局域网电脑](static/matepad-pro-static-local-vs-edge.md) |
| 台电 M50 | [本地与阿里云，不同词数](static/teclast-m50-local-vs-cloud-mixed-lengths.md) |

[静态实验数据](static/summaries/) · [静态计时包构建说明](../static/README.md)

## P1 和 P2 基线

| 模式 | 手机侧 | 服务端 |
| --- | --- | --- |
| P1 远程组句 | [手机测量](baseline/p1-phone-baseline.md) | [组句基线](baseline/p1-server-baseline.md) |
| P2 远程分类与组句 | [手机测量](baseline/p2-phone-baseline.md) | [分类基线](baseline/p2-server-baseline.md) |

## 归档新实验

按[评测说明](../README.md)把原始日志放入 `eval/runs/`。核验后，将报告放到对应阶段目录，分轮 CSV 和统计 JSON 放进该阶段的 `summaries/`，使用相同的设备和实验名前缀。最后在本页补上报告链接。
