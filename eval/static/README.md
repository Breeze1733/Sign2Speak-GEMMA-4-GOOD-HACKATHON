# 静态划分实验计时包

该工具用于分别测量实时回放的识别表现和相同词元输入的组句时延。它从提交 `aa35069` 导出 Android 静态版本，单独构建，不使用当前工作区的 Android 源码。需要本地仓库保留该提交、JDK 17、Android SDK 36、Git 和 uv。

## 构建

在仓库根目录运行。先设置 ANDROID_HOME 指向本机 Android SDK。脚本遇到已有输出目录会停止，避免覆盖实验文件。

```powershell
uv run --no-project --python 3.11 python eval/static/prepare.py
Set-Location eval/runs/static-default/On_device
.\gradlew.bat :app:assembleDebug -Psign2speakTiming=true
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

如果本机 GPU 加载成功但生成超时，可在仓库根目录运行 `uv run --no-project --python 3.11 python eval/static/prepare.py --cpu`。进入 `eval/runs/static-cpu/On_device` 重复构建安装步骤。该选项仅将本机 M5 改为 CPU，单独记录结果。两种计时包都使用 `com.sign2speak.app.perf`，同签名覆盖安装保留应用数据。实验结束后可用原计时包覆盖恢复。

## 两组测试

1. 按 [电脑节点说明](../../server/EDGE.md) 配置 Local PC。复制 Gemma 模型和 `sign2speak.bin` 到平板应用外部文件目录。进入 CLIPS，选中该片段，等到 REPLAY 再开始。通过 `adb logcat -s S2S_PERF:I Gloss2TextEngine:I` 记录运行日志。
2. 对 P0、电脑 P1、电脑 P2 分别做以下两组测试。每组连续执行六轮，首轮预热，后五轮纳入统计。中断或切换后端后重新预热。使用同一界面风格与模型配置。
3. **固定 M5**　每轮先清空并开始新一轮测量，再点 FIXED M5。它向现有组句流程提交 `hungry water sleep food thankyou`，触发源为 `fixed_five`，不运行识别。待文本返回再开始下一次。检查本地来源为 local、远程为 remote、状态为 generated。报告 `sentence_returned.submit_to_return_ms`，并按请求编号和会话核对服务端耗时。超时、回退和失败单列。
4. **视频回放**　每轮清空后点 REPLAY，待播放结束。保留自动断句，若尚未提交则点 TRANS。此组不点 FIXED M5。记录无词元和未提交轮次。P0/P1 用 `recognition_result.classification_call_ms`，P2 用 `m3_window_returned.client_ms`。两者分别是本地调用与含网络的往返耗时。
5. 逐组计算中位数及最近秩 P95。只有五个值时 P95 等于最大值。不能把固定 M5 的返回结果当作视频识别成功，也不能将两项耗时简单相加当作视频端到端时延。
