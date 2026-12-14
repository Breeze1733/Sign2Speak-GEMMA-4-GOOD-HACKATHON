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

### 已配置持久规则的实验电脑

在管理员 PowerShell 中检查规则。允许规则限定 WLAN、本机指定 IPv4、TCP 8080、两个测试端地址和 Python 程序。阻止规则覆盖此网卡、地址和端口的其他 IPv4 来源，防止已有的宽泛 Python 规则放行额外设备。两条规则均保存在 PersistentStore，重启后仍有效。服务仍需手动启动。

```powershell
$names = 'Sign2Speak-WLAN-8080-TestDevices','Sign2Speak-WLAN-8080-BlockOthers'
Get-NetFirewallRule -PolicyStore PersistentStore -Name $names
Get-NetFirewallRule -PolicyStore ActiveStore -Name $names | Get-NetFirewallAddressFilter
Get-NetTCPConnection -State Listen -LocalPort 8080
```

在路由器上为电脑和两台测试端分别保留 DHCP 地址。若 Wi-Fi 使用随机 MAC，确保该网络的地址稳定。电脑地址变化后旧规则无法保护新地址，应先停服再恢复原地址或重新配置规则。手机或平板地址变化时需要同步调整允许地址和阻止范围。IP 可能被重新分配，因此必须保留 Token 认证。不要启用公网端口转发。HTTP 不加密，仅在可信局域网使用。

撤销时先停止服务，再在管理员 PowerShell 中执行下方命令。如已有宽泛的程序放行规则，重新启动前需复核该端口的访问范围。

```powershell
Remove-NetFirewallRule -PolicyStore PersistentStore -Name 'Sign2Speak-WLAN-8080-TestDevices','Sign2Speak-WLAN-8080-BlockOthers'
```

### 其他电脑的临时单机实验

以下规则在 Windows 重启后失效。已配置上述持久规则的电脑无需执行。先检查是否已有更宽的程序放行规则，单独新增允许规则不能缩小已有放行范围。核对示例地址、网卡名和网络类型后在管理员 PowerShell 中运行。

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
