using OpenCvSharp;
using OpenCvSharp.Dnn;
using System;
using System.Buffers;
using System.Collections.Generic;
using System.Linq;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using System.Text;
using System.Threading.Tasks;
using YoloSharpOnnx.DataResult;
using YoloSharpOnnx.Inference.Detect.Models;
using YoloSharpOnnx.Models;

namespace YoloSharpOnnx.Inference.OutputDecode
{
    internal class NmsDecode
    {
        private readonly int _numAnchors;
        private readonly int _numAnchors2;
        private readonly int _numAnchors3;
        private readonly int _numAnchors4;
        private readonly int _classCount;

        private readonly YoloConfig _yoloConfig;

        public NmsDecode(OnnxModel onnx, YoloConfig yoloConfig)
        {
            _numAnchors = (int)onnx.OutputShape0[2];

            _numAnchors2 = _numAnchors * 2;
            _numAnchors3 = _numAnchors * 3;
            _numAnchors4 = _numAnchors * 4;

            _classCount = onnx.Labels.Length;
            _yoloConfig = yoloConfig;
        }
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public IReadOnlyList<int> Decode(ReadOnlySpan<float> output0, PreDetectResult preResult, List<Rect> boxes, List<float> scores, List<int> classIds, List<int> ids = null)
        {
            for (int i = 0; i < _numAnchors; i++)
            {
                int classOffset = i + _numAnchors4;
                float maxScore = 0f;
                int classId = -1;

                for (var c = 0; c < _classCount; c++, classOffset += _numAnchors)
                {
                    float score = output0[classOffset];

                    if (score > maxScore)
                    {
                        maxScore = score;
                        classId = c;
                    }
                }
                if (maxScore < _yoloConfig.Confidence) continue;

                float cx = output0[i] - preResult.PadX;
                float cy = output0[_numAnchors + i] - preResult.PadY;
                float w = output0[_numAnchors2 + i];
                float h = output0[_numAnchors3 + i];

                float x = (cx - w * 0.5f) / preResult.Scale;
                float y = (cy - h * 0.5f) / preResult.Scale;
                float width = w / preResult.Scale;
                float height = h / preResult.Scale;

                // Ensure coordinates are within image bounds
                x = Math.Max(0, x);
                y = Math.Max(0, y);
                width = Math.Min(width, preResult.ImageWidth - x);
                height = Math.Min(height, preResult.ImageHeight - y);

                // Add the class ID, score, and box coordinates to the respective lists
                if (width > 0 && height > 0)
                {
                    classIds.Add(classId);
                    scores.Add(maxScore);
                    boxes.Add(new Rect(FloatRound(x), FloatRound(y), FloatRound(width), FloatRound(height)));

                    ids?.Add(i);
                }
            }
            // 非极大值抑制
            int[] indices = [];
            if (boxes.Count > 0)
            {
                Cv2.Dnn.NMSBoxes(boxes, scores, _yoloConfig.Confidence, _yoloConfig.IoU, out indices);
            }
            // return NmsBoxes1(boxes, scores, _yoloConfig.Confidence, _yoloConfig.IoU);
            return indices;
        }

        private static int FloatRound(float val)
        {
            int a = (int)MathF.Round(val);
            return a;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]

        public List<ObbResult> Decode(ReadOnlySpan<float> output0, PreDetectResult preResult, List<ObbResult> obbResults, LabelModel[] labels)
        {
            int angleIndex = (4 + _classCount) * _numAnchors;//cx, cy, w, h

            for (int i = 0; i < _numAnchors; i++)
            {
                int classOffset = i + _numAnchors4;
                float maxScore = 0f;
                int classId = -1;

                for (var c = 0; c < _classCount; c++, classOffset += _numAnchors)
                {
                    float score = output0[classOffset];

                    if (score > maxScore)
                    {
                        maxScore = score;
                        classId = c;
                    }
                }
                if (maxScore < _yoloConfig.Confidence) continue;

                float cx = (output0[i] - preResult.PadX) / preResult.Scale;
                float cy = (output0[_numAnchors + i] - preResult.PadY) / preResult.Scale;
                float w = output0[_numAnchors2 + i] / preResult.Scale;
                float h = output0[_numAnchors3 + i] / preResult.Scale;

                float angle = output0[angleIndex + i]; // 弧度

                obbResults.Add(new ObbResult
                {
                    ClassId = classId,
                    ClassName = labels[classId].Name,
                    Confidence = maxScore,
                    Center = new Point2f(cx, cy),
                    Width = w,
                    Height = h,
                    Angle = YoloUtils.ToDegree(angle)
                });
            }

            return ApplyRotatedNms(obbResults);
        }
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private List<ObbResult> ApplyRotatedNms(List<ObbResult> candidates)
        {
            // 按照得分降序排列
            candidates.Sort((x, y) => y.Confidence.CompareTo(x.Confidence));

            var results = new List<ObbResult>();
            bool[] skipped = new bool[candidates.Count];

            for (int i = 0; i < candidates.Count; i++)
            {
                if (skipped[i]) continue;

                var c1 = candidates[i];
                results.Add(c1);

                // OpenCV 的 RotatedRect 角度参数需要角度制 (Degrees)

                RotatedRect rect1 = ToCvRect(c1);
                double area1 = (double)c1.Width * c1.Height;

                for (int j = i + 1; j < candidates.Count; j++)
                {
                    if (skipped[j]) continue;

                    var c2 = candidates[j];

                    if (c1.ClassId != c2.ClassId) continue;

                    RotatedRect rect2 = ToCvRect(c2);
                    double area2 = (double)c2.Width * c2.Height;

                    // 计算两个旋转矩形的交集顶点
                    var intersectType = Cv2.RotatedRectangleIntersection(rect1, rect2, out Point2f[] intersectPoints);

                    if (intersectType == RectanglesIntersectTypes.None || intersectPoints == null || intersectPoints.Length < 3)
                    {
                        continue;
                    }

                    double intersectArea = Math.Abs(Cv2.ContourArea(intersectPoints));

                    // 计算旋转 IoU
                    double iou = intersectArea / (area1 + area2 - intersectArea);

                    if (iou > _yoloConfig.IoU)
                    {
                        skipped[j] = true; // 剔除高重叠的低分框
                    }
                }
            }

            return results;
        }
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static RotatedRect ToCvRect(ObbResult box)
        {
            return new RotatedRect(box.Center, new Size2f(box.Width, box.Height), box.Angle);
        }

        #region NmsBoxes


        private static float CalculateIoU(Rect a, Rect b)
        {
            // 先转换再做加法和乘法，避免 int 溢出。
            double left = Math.Max(a.X, b.X);
            double top = Math.Max(a.Y, b.Y);
            double right = Math.Min(a.X + a.Width, b.X + b.Width);
            double bottom = Math.Min(a.Y + a.Height, b.Y + b.Height);

            double width = right - left;
            double height = bottom - top;

            if (width <= 0 || height <= 0)
                return 0;

            double intersection = width * height;
            double union = (double)a.Width * a.Height
                         + (double)b.Width * b.Height
                         - intersection;

            return (float)(intersection / union);
        }


        public static List<int> NmsBoxes1(IList<Rect> boxes, IList<float> scores, float scoreThreshold, float iouThreshold)
        {
            ArgumentNullException.ThrowIfNull(boxes);
            ArgumentNullException.ThrowIfNull(scores);

            if (boxes.Count != scores.Count)
                throw new ArgumentException("The number of boxes and scores must match.");
            if (float.IsNaN(iouThreshold) || iouThreshold < 0f || iouThreshold > 1f)
                throw new ArgumentOutOfRangeException(nameof(iouThreshold));

            var candidates = new List<int>(boxes.Count);

            // 只保留分数严格大于阈值、且宽高有效的检测框。
            for (int i = 0; i < boxes.Count; i++)
            {
                if (scores[i] > scoreThreshold &&
                    boxes[i].Width > 0 &&
                    boxes[i].Height > 0)
                {
                    candidates.Add(i);
                }
            }

            // 按置信度降序排列；同分时优先保留原始下标较小的框。
            candidates.Sort((a, b) =>
            {
                int order = scores[b].CompareTo(scores[a]);
                return order != 0 ? order : a.CompareTo(b);
            });

            var kept = new List<int>(candidates.Count);

            foreach (int i in candidates)
            {
                bool suppressed = false;

                foreach (int j in kept)
                {
                    if (CalculateIoU(boxes[i], boxes[j]) > iouThreshold)
                    {
                        suppressed = true;
                        break;
                    }
                }

                if (!suppressed)
                    kept.Add(i);
            }

            return kept;
        }



        public static List<int> NMSBoxes2(IReadOnlyList<Rect> boxes, IReadOnlyList<float> scores, IReadOnlyList<int> classIds, float scoreThreshold, float nmsThreshold)
        {
            ArgumentNullException.ThrowIfNull(boxes);
            ArgumentNullException.ThrowIfNull(scores);
            ArgumentNullException.ThrowIfNull(classIds);
            if (boxes.Count != scores.Count || boxes.Count != classIds.Count)
                throw new ArgumentException("boxes, scores, and classIds must have the same count.");

            int n = boxes.Count;
            var result = new List<int>();
            if (n == 0) return result;

            // 1. 置信度过滤
            int[] order = new int[n];
            int count = 0;
            for (int i = 0; i < n; i++)
                if (scores[i] > scoreThreshold) order[count++] = i;
            if (count == 0) return result;

            // 2. 分数降序；同分按下标升序，保证结果和稳定排序一致
            Array.Sort(order, 0, count, Comparer<int>.Create((a, b) =>
            {
                int c = scores[b].CompareTo(scores[a]);
                return c != 0 ? c : a.CompareTo(b);
            }));

            // 3. 预计算面积
            double[] areas = new double[n];
            for (int k = 0; k < count; k++)
            {
                Rect r = boxes[order[k]];
                areas[order[k]] = (double)Math.Max(0, (double)r.Width) * Math.Max(0, (double)r.Height);
            }

            // 4. 贪心抑制（只和同类别、已保留的框比较）
            for (int k = 0; k < count; k++)
            {
                int idx = order[k];
                Rect a = boxes[idx];
                int cls = classIds[idx];
                bool keep = true;

                for (int j = 0; j < result.Count; j++)
                {
                    int kept = result[j];
                    if (classIds[kept] != cls) continue;

                    Rect b = boxes[kept];
                    double w = Math.Min(a.X + a.Width, b.X + b.Width) - Math.Max(a.X, b.X);
                    if (w <= 0) continue;
                    double h = Math.Min(a.Y + a.Height, b.Y + b.Height) - Math.Max(a.Y, b.Y);
                    if (h <= 0) continue;

                    double inter = (double)w * h;
                    double union = areas[idx] + areas[kept] - inter;
                    float iou = (float)(inter / union);
                    if (union > 0 && iou > nmsThreshold)
                    {
                        keep = false;
                        break;
                    }
                }

                if (keep) result.Add(idx);
            }

            return result;
        }

        #endregion
    }
}
