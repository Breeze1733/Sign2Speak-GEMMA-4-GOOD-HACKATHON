# Windows 局域网 GPU 节点

电脑与手机连接同一个可信网络，确认 Wi-Fi 没有开启客户端隔离。电脑使用 IPv4 地址提供服务，USB 只用于安装与调试。以下命令在仓库根目录的 PowerShell 运行。

## 启动

用 `ipconfig` 找到 WLAN 地址。下文示例假设电脑地址为 `192.168.1.10`，手机地址为 `192.168.1.20`。请替换成当前地址，每次只启动一个实例。

```powershell
.\server\start-edge.ps1 -LanIp 192.168.1.10
```

启动脚本使用 uv 管理独立的 Python 3.11 环境 `.venv-edge`，复用 `server/p1/requirements.txt`、`models/gemma-4-E2B-it.litertlm` 和 Android assets 内的分类模型。按 Ctrl+C 停止前台实例。

等待启动日志中的 `Selected adapter` 确认实际使用的显卡。M5 使用 LiteRT-LM GPU，M3 使用 CPU 单线程。GPU 加载失败时服务不会改用 CPU 生成句子。原有 ECS 启动方式默认使用 CPU。

## 手机配置

1. 在 CFG 中选择 Local PC，地址填写 `http://192.168.1.10:8080`。首次使用或地址变化后，输入本机 `.edge/pairing.txt` 中的配对值。不要将此文件发给他人。
2. 点 CHECK SERVER，等到 M5 显示 GPU、M3 显示 ready，再点 SAVE。检查只访问 /healthz，配对是否成功以实际推理为准。
3. 选择 P1 或 P2，点 CLIPS 选择素材，回放结束后若未自动提交就点 TRANS。检查结果应显示 remote 和 generated。切换服务器前先完成当前句子，切换会清空待处理词元。
4. 在 CFG 中选择 Alibaba Cloud 并保存即可切回原服务器。两组地址与配对信息分别保存。

## 网络与复测

手机连接超时时，先核对地址。临时防火墙规则在 Windows 重启后失效。若需重新开放，在管理员 PowerShell 中核对手机与电脑地址、网卡名和网络类型后运行以下命令，仅允许对应的手机通过 WLAN 连接。不要在不可信网络使用明文 HTTP。

```powershell
New-NetFirewallRule -PolicyStore ActiveStore -Name Sign2Speak-LAN-8080-Phone -DisplayName 'Sign2Speak LAN phone 8080' -Direction Inbound -Action Allow -Protocol TCP -LocalAddress 192.168.1.10 -RemoteAddress 192.168.1.20 -LocalPort 8080 -InterfaceAlias WLAN -Profile Public
```

手机地址改变后旧规则不再适用。可提前移除本次临时规则。

```powershell
Remove-NetFirewallRule -PolicyStore ActiveStore -Name Sign2Speak-LAN-8080-Phone
```

组句记录位于 `.edge/p1.jsonl`，P2 的每窗分类记录位于 `.edge/p2.jsonl`。两者包含识别内容，和配对文件一起排除在 Git 之外。实验时将首次生成单独记录，用同一词元序列比较手机端的 sentence_returned.submit_to_return_ms，另列服务端 inference_ms。

```powershell
uv pip install --python .venv-edge -r server/tests/requirements-dev.txt
uv run --no-project --python .venv-edge/Scripts/python.exe python -m pytest server/tests -q
```
