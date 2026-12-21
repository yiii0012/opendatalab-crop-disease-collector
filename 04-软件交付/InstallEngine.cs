using System;
using System.IO;
using System.IO.Compression;
using System.Runtime.InteropServices;

internal static class InstallEngine
{
    internal const string AppExe = "FieldDiagnosis.exe";
    private const string ResourceName = "FieldDiagnosis.Payload";

    internal static string GetDestination(string directory)
    {
        string path = Environment.ExpandEnvironmentVariables(directory.Trim());
        if (String.IsNullOrWhiteSpace(path) || !Path.IsPathRooted(path) ||
            (path.Length > 1 && path[1] == ':' && (path.Length < 3 || (path[2] != '\\' && path[2] != '/'))))
        {
            throw new ArgumentException("请输入完整的安装目录，例如 C:\\Apps\\田间识别。");
        }

        string fullPath = Path.GetFullPath(path);
        path = fullPath.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        string driveRoot = Path.GetPathRoot(fullPath).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        if (String.Equals(path, driveRoot, StringComparison.OrdinalIgnoreCase) || Path.GetDirectoryName(path) == null)
            throw new ArgumentException("请选择磁盘内的文件夹作为安装目录。");
        if (File.Exists(path))
            throw new IOException("此位置已有同名文件，请选择其他目录。");
        if (Directory.Exists(path))
        {
            using (var entries = Directory.EnumerateFileSystemEntries(path).GetEnumerator())
            {
                if (entries.MoveNext())
                    throw new IOException("该目录里已有文件。请选择新目录或空目录以保留现有文件。");
            }
        }
        return path;
    }

    internal static string Install(string requestedDirectory, bool createShortcut, string desktopDirectory,
                                   Action<int> progress)
    {
        string destination = GetDestination(requestedDirectory);
        string parent = Path.GetDirectoryName(destination);
        Directory.CreateDirectory(parent);
        string staging = Path.GetFullPath(Path.Combine(parent, ".FieldDiagnosis-" + Guid.NewGuid().ToString("N")));
        if (!String.Equals(Path.GetDirectoryName(staging), parent, StringComparison.OrdinalIgnoreCase))
            throw new IOException("无法在所选目录下准备安装文件。");

        Directory.CreateDirectory(staging);
        try
        {
            Extract(staging, progress);
            VerifyApplication(staging);
            GetDestination(destination);
            bool hadEmptyDirectory = Directory.Exists(destination);
            if (hadEmptyDirectory)
                Directory.Delete(destination, false);
            try
            {
                Directory.Move(staging, destination);
            }
            catch
            {
                if (hadEmptyDirectory && !Directory.Exists(destination))
                    Directory.CreateDirectory(destination);
                throw;
            }
        }
        finally
        {
            if (Directory.Exists(staging))
                Directory.Delete(staging, true);
        }

        if (createShortcut)
        {
            try
            {
                CreateShortcut(destination, desktopDirectory);
            }
            catch (Exception ex)
            {
                if (!(ex is IOException) && !(ex is UnauthorizedAccessException) && !(ex is COMException))
                    throw;
                return "应用已安装，桌面快捷方式创建失败。你可以从安装目录打开应用。\r\n" + ex.Message;
            }
        }
        return null;
    }

    private static void Extract(string directory, Action<int> progress)
    {
        var source = typeof(InstallEngine).Assembly.GetManifestResourceStream(ResourceName);
        if (source == null)
            throw new InvalidDataException("安装包中没有应用文件。");
        string root = directory + Path.DirectorySeparatorChar;
        using (source)
        using (var archive = new ZipArchive(source, ZipArchiveMode.Read))
        {
            int done = 0;
            foreach (ZipArchiveEntry entry in archive.Entries)
            {
                string path = Path.GetFullPath(Path.Combine(root, entry.FullName));
                if (!path.StartsWith(root, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException("安装包含有无效的文件路径。");
                if (entry.Name.Length == 0)
                {
                    Directory.CreateDirectory(path);
                }
                else
                {
                    Directory.CreateDirectory(Path.GetDirectoryName(path));
                    using (var input = entry.Open())
                    using (var output = new FileStream(path, FileMode.CreateNew, FileAccess.Write))
                    {
                        input.CopyTo(output);
                    }
                }
                progress(++done * 95 / archive.Entries.Count);
            }
        }
    }

    private static void VerifyApplication(string directory)
    {
        if (!File.Exists(Path.Combine(directory, AppExe)) ||
            !File.Exists(Path.Combine(directory, "_internal", "models", "disease.onnx")) ||
            !File.Exists(Path.Combine(directory, "_internal", "models", "pests.onnx")))
            throw new InvalidDataException("安装包中的应用文件不完整。");
    }

    private static void CreateShortcut(string destination, string desktopDirectory)
    {
        if (String.IsNullOrWhiteSpace(desktopDirectory) || !Directory.Exists(desktopDirectory))
            throw new DirectoryNotFoundException("无法找到当前用户的桌面目录。");
        var wsh = Type.GetTypeFromProgID("WScript.Shell");
        if (wsh == null)
            throw new IOException("Windows 快捷方式组件不可用。");
        string shortcutPath = Path.Combine(desktopDirectory, "田间识别.lnk");
        for (int suffix = 2; File.Exists(shortcutPath); suffix++)
            shortcutPath = Path.Combine(desktopDirectory, "田间识别 (" + suffix + ").lnk");

        dynamic shell = Activator.CreateInstance(wsh);
        try
        {
            dynamic shortcut = shell.CreateShortcut(shortcutPath);
            try
            {
                shortcut.TargetPath = Path.Combine(destination, AppExe);
                shortcut.WorkingDirectory = destination;
                shortcut.IconLocation = Path.Combine(destination, AppExe) + ",0";
                shortcut.Description = "农作物病虫害识别";
                shortcut.Save();
            }
            finally
            {
                Marshal.FinalReleaseComObject((object)shortcut);
            }
        }
        finally
        {
            Marshal.FinalReleaseComObject((object)shell);
        }
    }
}
