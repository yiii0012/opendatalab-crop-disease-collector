using System;
using System.Drawing;
using System.IO;
using System.Threading.Tasks;
using System.Windows.Forms;

internal static class Installer
{
    [STAThread]
    private static void Main()
    {
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        Application.Run(new SetupWizard());
    }
}

internal sealed class SetupWizard : Form
{
    private readonly Panel content = new Panel();
    private readonly Button back = new Button();
    private readonly Button next = new Button();
    private readonly Button cancel = new Button();
    private readonly TextBox directory = new TextBox();
    private readonly CheckBox shortcut = new CheckBox();
    private readonly ProgressBar progress = new ProgressBar();
    private readonly Label stage = new Label();
    private int page;
    private bool installing;
    private string destination;
    private string notice;

    internal SetupWizard()
    {
        Text = "田间识别 安装向导";
        ClientSize = new Size(610, 390);
        StartPosition = FormStartPosition.CenterScreen;
        FormBorderStyle = FormBorderStyle.FixedDialog;
        MaximizeBox = false;
        MinimizeBox = false;
        AutoScaleMode = AutoScaleMode.Font;
        Font = new Font("Microsoft YaHei UI", 10F);
        BackColor = Color.White;

        var banner = new Panel { Dock = DockStyle.Top, Height = 80, BackColor = Color.FromArgb(21, 56, 44) };
        var title = new Label
        {
            Text = "田间识别",
            Font = new Font(Font.FontFamily, 20F, FontStyle.Bold),
            ForeColor = Color.White,
            Location = new Point(23, 13),
            AutoSize = true
        };
        stage.Location = new Point(26, 53);
        stage.AutoSize = true;
        stage.ForeColor = Color.FromArgb(205, 231, 215);
        banner.Controls.Add(title);
        banner.Controls.Add(stage);

        var buttons = new FlowLayoutPanel
        {
            Dock = DockStyle.Bottom,
            Height = 58,
            Padding = new Padding(13, 9, 13, 0),
            FlowDirection = FlowDirection.RightToLeft,
            BackColor = Color.FromArgb(237, 242, 237)
        };
        foreach (Button button in new[] { cancel, next, back })
        {
            button.Size = new Size(100, 32);
            buttons.Controls.Add(button);
        }
        back.Text = "上一步";
        cancel.Text = "取消";
        back.Click += delegate { ShowPage(page - 1); };
        cancel.Click += delegate { Close(); };
        next.Click += Advance;
        AcceptButton = next;
        CancelButton = cancel;
        FormClosing += delegate(object sender, FormClosingEventArgs args) { args.Cancel = installing; };

        content.Dock = DockStyle.Fill;
        Controls.Add(content);
        Controls.Add(buttons);
        Controls.Add(banner);
        directory.Text = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                                      "Programs", "田间识别");
        directory.SetBounds(26, 106, 435, 30);
        shortcut.Text = "创建桌面快捷方式";
        shortcut.SetBounds(26, 94, 480, 30);
        ShowPage(0);
    }

    private void ShowPage(int index)
    {
        page = index;
        foreach (Control control in new System.Collections.Generic.List<Control>(ChildControls()))
        {
            content.Controls.Remove(control);
            if (control != directory && control != shortcut && control != progress)
                control.Dispose();
        }
        back.Enabled = page == 1 || page == 2;
        next.Enabled = page != 3;
        cancel.Enabled = page < 3;
        switch (page)
        {
            case 0:
                stage.Text = "安装向导";
                Heading("欢迎安装田间识别");
                Body("在 Windows 中离线识别作物叶片病害和可见害虫。向导会将程序、模型和示例照片安装到所选位置。", 62, 88);
                next.Text = "下一步";
                break;
            case 1:
                stage.Text = "第 1 步 / 共 2 步";
                Heading("选择安装位置");
                Body("可填写完整路径，或点击浏览选取目录。", 62, 34);
                content.Controls.Add(directory);
                var browse = new Button { Text = "浏览…" };
                browse.SetBounds(474, 103, 101, 32);
                browse.Click += Browse;
                content.Controls.Add(browse);
                Body("已有文件的目录会保留，请选择新目录或空目录。", 160, 50);
                next.Text = "下一步";
                break;
            case 2:
                stage.Text = "第 2 步 / 共 2 步";
                Heading("选择快捷方式");
                Body("程序将安装至以下目录。", 61, 28);
                content.Controls.Add(shortcut);
                Body(destination, 138, 70);
                next.Text = "安装";
                break;
            case 3:
                stage.Text = "正在安装";
                Heading("正在解压应用和模型");
                Body("安装完成后可从所选目录启动应用。", 62, 42);
                progress.SetBounds(26, 112, 549, 22);
                progress.Value = 0;
                content.Controls.Add(progress);
                next.Text = "完成";
                break;
            case 4:
                stage.Text = "安装完成";
                Heading("田间识别已安装");
                Body(Path.Combine(destination, InstallEngine.AppExe), 64, 62);
                Body(notice ?? (shortcut.Checked ? "已创建桌面快捷方式。" : "可双击安装目录内的 FieldDiagnosis.exe 启动。"), 129, 100);
                next.Text = "完成";
                break;
        }
    }

    private System.Collections.Generic.IEnumerable<Control> ChildControls()
    {
        foreach (Control control in content.Controls)
            yield return control;
    }

    private void Heading(string text)
    {
        content.Controls.Add(new Label
        {
            Text = text,
            Location = new Point(25, 20),
            AutoSize = true,
            Font = new Font(Font.FontFamily, 15F, FontStyle.Bold)
        });
    }

    private void Body(string text, int y, int height)
    {
        content.Controls.Add(new Label { Text = text, Bounds = new Rectangle(26, y, 548, height) });
    }

    private void Browse(object sender, EventArgs args)
    {
        using (var picker = new FolderBrowserDialog())
        {
            picker.Description = "选择田间识别的安装目录";
            picker.ShowNewFolderButton = true;
            if (Directory.Exists(directory.Text))
                picker.SelectedPath = directory.Text;
            if (picker.ShowDialog(this) == DialogResult.OK)
                directory.Text = picker.SelectedPath;
        }
    }

    private async void Advance(object sender, EventArgs args)
    {
        if (page == 0)
        {
            ShowPage(1);
            return;
        }
        if (page == 4)
        {
            Close();
            return;
        }
        if (page == 1)
        {
            try
            {
                destination = InstallEngine.GetDestination(directory.Text);
                ShowPage(2);
            }
            catch (Exception ex)
            {
                MessageBox.Show(this, ex.Message, "请选择有效安装位置", MessageBoxButtons.OK, MessageBoxIcon.Warning);
            }
            return;
        }
        if (page != 2)
            return;
        bool createShortcut = shortcut.Checked;
        string desktop = Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory);
        installing = true;
        ShowPage(3);
        var updates = new Progress<int>(value => progress.Value = value);
        try
        {
            notice = await Task.Run(() => InstallEngine.Install(destination, createShortcut, desktop,
                                                               (value) => ((IProgress<int>)updates).Report(value)));
            progress.Value = 100;
            ShowPage(4);
        }
        catch (Exception ex)
        {
            MessageBox.Show(this, "安装未完成。请检查安装位置是否有写入权限，或选择其他目录。\r\n\r\n" + ex.Message,
                            "安装失败", MessageBoxButtons.OK, MessageBoxIcon.Error);
            ShowPage(1);
        }
        finally
        {
            installing = false;
        }
    }
}
