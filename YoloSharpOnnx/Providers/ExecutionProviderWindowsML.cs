using Microsoft.ML.OnnxRuntime;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using YoloSharpOnnx.DataResult;
using YoloSharpOnnx.Inference.Classify;
using YoloSharpOnnx.Inference.Detect;
using YoloSharpOnnx.Inference.DetectCore;
using YoloSharpOnnx.Inference.Obb;
using YoloSharpOnnx.Inference.Pose;
using YoloSharpOnnx.Inference.Segment;
using YoloSharpOnnx.Models;


// Author: Hongtao Luo
// Date: 12/25/2026 2:17:28 PM

namespace YoloSharpOnnx.Providers
{
    public class ExecutionProviderWindowsML : ExecutionProvider
    {
        public ExecutionProviderWindowsML(string modelPath, SessionOptions sessionOptions) 
            : base(modelPath, sessionOptions)
        {
            BuildInferenceSession();
        }

        internal override InferenceSession BuildSessionOptions(SessionOptions sessionOptions)
        {
            return new InferenceSession(ModelPath, sessionOptions);
        }

        internal override DeviceType GetDeviceType()
        {
            return DeviceType.CPU;
        }

        internal override IYoloClassify GetYoloClassify(InferenceSession session, IClsPostprocess postprocess, IClsPreprocess preprocess, OnnxModel onnxModel)
        {
            return new YoloClsOrtVal(session, onnxModel, YoloConfiguration, postprocess, preprocess);
        }

        internal override IYoloDetectCore<DetectionResult, DetectionBatchResult> GetYoloDetector(InferenceSession session, IDetCorePostprocess<DetectionResult> postprocess, IDetPreprocess preprocess, OnnxModel onnxModel)
        {
            return new YoloDetectOrtVal(session, postprocess, preprocess, onnxModel, YoloConfiguration);
        }

        internal override IYoloDetectCore<ObbResult, ObbBatchResult> GetYoloObb(InferenceSession session, IDetCorePostprocess<ObbResult> postprocess, IDetPreprocess preprocess, OnnxModel onnxModel)
        {
            return new YoloObbOrtVal(session, postprocess, preprocess, onnxModel, YoloConfiguration);
        }

        internal override IYoloDetectCore<PoseResult, PoseBatchResult> GetYoloPose(InferenceSession session, IDetCorePostprocess<PoseResult> postprocess, IDetPreprocess preprocess, OnnxModel onnxModel)
        {
            return new YoloPoseOrtVal(session, postprocess, preprocess, onnxModel, YoloConfiguration);
        }

        internal override IYoloSegment GetYoloSegment(InferenceSession session, ISegPostprocess postprocess, IDetPreprocess preprocess, OnnxModel onnxModel)
        {
            return new YoloSegOrtVal(session, postprocess, preprocess, onnxModel, YoloConfiguration);
        }
    }
}
