
using Microsoft.ML.OnnxRuntime;
using Microsoft.Windows.AI.MachineLearning;
using OpenCvSharp;
using System.Diagnostics;
using YoloSharpOnnx.Providers;

namespace YoloSharpOnnx.WindowsML
{
    internal class Program
    {
        static int _deviceId = 1;
        static string modelPath = @"C:\code\model\best.onnx";
        static string dir = @"C:\code\model\TestImages_300";
        static void Main(string[] args)
        {
            Console.WriteLine("Hello, World!");
            var task = Task.Run(async () => await RunTestAsync());
            Task.WaitAll(task);
          
            foreach (ProcessModule module in Process.GetCurrentProcess().Modules)
            {
                if (module.ModuleName.Contains("onnxruntime",
                    StringComparison.OrdinalIgnoreCase))
                {
                    Console.WriteLine(module.FileName);
                    Console.WriteLine(module.FileVersionInfo.FileVersion);
                }
            }
            Console.WriteLine("end!");
            Console.ReadKey();
        }

        private static async Task RunTestAsync()
        {
            Console.WriteLine("Windows ML Demo");

            try
            {
                using var options = new SessionOptions();

                // 5. 自动选择 EP
                options.SetEpSelectionPolicy(
                    ExecutionProviderDevicePolicy.MAX_PERFORMANCE);
                options.EnableProfiling = true;
                options.ProfileOutputPathPrefix = "yolo_profile";
                // 1. 初始化 Windows ML
                var catalog = ExecutionProviderCatalog.GetDefault();

                // 3. 下载并注册兼容的认证 EP
                Console.WriteLine("Registering Execution Providers...");

                await catalog.EnsureAndRegisterCertifiedAsync();

                Console.WriteLine("Execution Providers registered.");

                // 2. 获取当前设备兼容的 EP
                var providers = catalog.FindAllProviders();

                if (providers != null)
                {
                    Console.WriteLine("\nAvailable Execution Providers:");
                    foreach (var provider in providers)
                    {
                        Console.WriteLine($"EP: {provider.Name}");

                        if (provider.PackageId != null)
                        {
                            var version = provider.PackageId.Version;

                            Console.WriteLine(
                                $"Version: {version.Major}.{version.Minor}.{version.Build}.{version.Revision}");
                        }
                        else
                        {
                            Console.WriteLine("Not installed");
                        }
                    }
                }

                // 4. 创建 ONNX Runtime SessionOptions


                // 6. 加载 ONNX 模型


                TestInferPerf(options);

                Console.WriteLine("Windows ML initialized successfully.");
            }
            catch (Exception ex)
            {
                Console.WriteLine($"Error: {ex}");
            }

            
        }



        private static void TestInferPerf(SessionOptions options)
        {
           
            var dd = new ExecutionProviderWindowsML(modelPath, options);

            DirectoryInfo directory = new DirectoryInfo(dir);
            var files = directory.GetFiles();
            System.Diagnostics.Stopwatch _stopwatchTotal = new System.Diagnostics.Stopwatch();
            _stopwatchTotal.Start();

            long totalInfer = 0;
            int count = 0;
            Stopwatch stopwatch = new Stopwatch();
            using (YoloSharp yolo = new YoloSharp(dd))
            {
                foreach (var item in files)
                {
                    string filePath = item.Extension.ToLower();
                    if (filePath.EndsWith(".jpg") || filePath.EndsWith(".png"))
                    {
                        count++;
                        using Mat img = Cv2.ImRead(item.FullName);
                        var res = yolo.RunDetectWithTime(img);
                        totalInfer += res.SpeedResult.Inference;
                        stopwatch.Restart();
                        yolo.DrawDetections(img, res.Items);
                        stopwatch.Stop();
                        Console.WriteLine($"{item.Name} {res.ToString()}, {res.SpeedResult.ToString()}, draw time: {stopwatch.ElapsedMilliseconds} ms");
                    }
                }
            }

            _stopwatchTotal.Stop();

            float avg = totalInfer / (float)count;
            Console.WriteLine($"total time:{_stopwatchTotal.Elapsed},count:{count} Infer avg time:{avg}ms");

        }
    }
}
