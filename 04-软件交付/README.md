# 04 软件交付

构建后的安装程序为 `dist/田间识别.exe`，此前在 Windows x64 验证的版本约为 **94.97 MB**。仓库提供源码、模型、样例和构建脚本，按下方命令生成安装程序。双击打开中文安装向导，选择新建或空的安装目录，并自行勾选是否创建桌面快捷方式。安装完成后，从所选目录打开 `FieldDiagnosis.exe`，或使用已创建的快捷方式。默认安装到当前用户的 `%LOCALAPPDATA%\Programs\田间识别`。

分发时只需复制或发送这个安装程序到目标 Windows x64 电脑。安装程序已包含 Python 运行时、识别模型和示例图片，安装完成后可离线使用。

Windows 应用使用 PyInstaller 的 **`--onedir` 目录模式**构建。`FieldDiagnosis.exe` 和旁边的 `_internal` 目录共同组成应用，运行时应一起保留。安装向导会把这套目录结构完整安装到用户选择的位置。

## 构建环境

| 工具 | 作用 |
|---|---|
| Windows x64、PowerShell 7、Python 3.12 x64 | 执行构建脚本 |
| PyInstaller 6.22.3 | 生成应用 EXE 和运行目录 |
| ONNX 与 NumPy | 减小安装用模型文件并验证模型结构 |
| Python 标准库 `zipfile` | 使用 DEFLATE 压缩目录版应用 |
| Windows .NET Framework 4.x C# 编译器与 Windows Forms | 将 ZIP 嵌入安装程序，并提供安装目录、快捷方式和安装进度页面 |

应用源代码位于本阶段的 `app\app.py`，模型和样例位于同级的 `models` 与 `examples`。在工作区根目录准备构建依赖。

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r .\04-软件交付\app\requirements.txt
& .\.venv\Scripts\python.exe -m pip install "pyinstaller==6.22.3" "onnx>=1.20,<2"
Set-Location .\04-软件交付
```

## 从源代码生成安装程序

可以分别执行两阶段，便于在封装前检查目录版应用。

```powershell
# 第一阶段：优化安装用模型、构建 onedir 应用并检查主窗口
pwsh -NoProfile -ExecutionPolicy Bypass -File .\build.ps1 -Stage App

# 第二阶段：再次检查应用启动，将完整运行目录打包为安装程序
pwsh -NoProfile -ExecutionPolicy Bypass -File .\build.ps1 -Stage Installer
```

也可一次完成。

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\build.ps1 -Stage All
```

默认使用工作区 `.venv\Scripts\python.exe`；也可通过 `-Python` 指定 Python 3.12 解释器的完整路径。

### 第一阶段的实际命令

以下命令在 `04-软件交付` 目录执行。`--windowed` 关闭应用的控制台窗口，`--onedir` 保留独立的运行目录。

```powershell
$python = (Resolve-Path ..\.venv\Scripts\python.exe).Path
$source = (Resolve-Path .\app).Path
$build = Join-Path (Get-Location).Path 'build'
$models = Join-Path $build 'staged-models'
$examples = Join-Path $source 'examples'
$work = Join-Path $build 'pyinstaller'
$appDist = Join-Path $build 'windows-app'

& $python .\compact_models.py (Join-Path $source 'models') $models
& $python -m PyInstaller --noconfirm --onedir --windowed --name FieldDiagnosis `
  --exclude-module torch --exclude-module torchvision --exclude-module ultralytics --exclude-module onnx `
  --add-data "${models}:models" --add-data "${examples}:examples" `
  --specpath $build --workpath $work --distpath $appDist (Join-Path $source 'app.py')
```

产物位于 `build\windows-app\FieldDiagnosis\`。应用依赖的 Python、Tk、ONNX Runtime、模型和示例图片都在目录内。构建脚本启动 `FieldDiagnosis.exe`，确认「田间识别 · 农作物病虫害助手」主窗口出现后关闭测试进程。

### 第二阶段的实际命令

向导使用 Windows Forms。ZIP 作为 `FieldDiagnosis.Payload` 资源嵌入安装程序，安装时由 Windows 的 .NET 文件压缩库解包到所选目录。

```powershell
$app = Join-Path $appDist 'FieldDiagnosis'
$payload = Join-Path $build 'application.zip'
$setup = Join-Path (Get-Location).Path 'dist\田间识别.exe'
$csc = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
New-Item -ItemType Directory -Path (Split-Path -Parent $setup) -Force | Out-Null

& $python .\make_payload.py $app $payload
& $csc /nologo /target:winexe /platform:x64 /optimize+ /codepage:65001 /main:Installer `
  "/out:$setup" "/resource:$payload,FieldDiagnosis.Payload" `
  /reference:System.Windows.Forms.dll /reference:System.Drawing.dll `
  /reference:System.IO.Compression.dll /reference:Microsoft.CSharp.dll `
  .\Installer.cs .\InstallEngine.cs

(Get-Item -LiteralPath $setup).Length
```

`build.ps1` 会检查 ZIP 内容是否来自目录版应用，并要求最终安装程序严格小于 **100,000,000 字节**。

## 体积优化和模型回归检查

- PyInstaller 只打包推理和桌面运行依赖。训练及转换工具不进入运行目录。
- `compact_models.py` 将安装用 ONNX 的大卷积权重按 FP16 存储，加载后使用 FP32 运算。分类头参数和项目中的原始权重文件保留。病害模型从 57,092,573 字节减到 32,942,126 字节，害虫模型从 38,052,032 字节减到 19,185,445 字节。
- 对 145 张 PlantDoc 测试图复测了作物、健康状态和 25 类病害的首选标签及界面判定。与原 ONNX 一致。叶片、害虫两张内置样例的疑似害虫框数量分别为 0、5，与原 ONNX 一致。

## 验收步骤

1. 双击 `田间识别.exe`，确认出现中文安装向导。
2. 选择一个新的或空的自定义目录，勾选「创建桌面快捷方式」后安装。检查该目录内存在 `FieldDiagnosis.exe` 与 `_internal`，从快捷方式和安装目录均可打开应用。
3. 选择另一个新目录，保留快捷方式选项未勾选后安装。确认应用可以从安装目录运行，并且本次安装没有新增桌面快捷方式。
4. 从样例下拉列表选择「苹果黑星病」或「玉米灰斑病」，点击「载入样例」和「开始识别」，检查病害结果和图表。选择「大豆健康叶片」可检查健康样例。

## 源码运行与样例来源

安装本阶段的依赖后，在本阶段目录运行 `python app/app.py`。界面提供七张叶片和一张蚜虫照片。 [样例与模型来源](app/README.md)
