import ai.onnxruntime.OnnxJavaType;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Runs fft_rotation.onnx on V5's ONNX Runtime 1.16.1 with V5's session options (TensorRT, then CUDA; or CUDA only) on
 * the inputs of write_inputs.py, and compares the angles with those of evaluate.py.
 * usage: java -Donnxruntime.native.path=D:/IMDprograms/ONNX/v1.16.1 -cp onnxruntime_gpu-1.16.1.jar;. OrtCheck
 *        results/v5-runtime models/fft_rotation.onnx trt|cuda
 */
public class OrtCheck {

    public static void main(String[] args) throws Exception {
        Path dir = Path.of(args[0]);
        Path model = Path.of(args[1]);
        boolean trt = args.length > 2 && args[2].equals("trt");
        OrtEnvironment env = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions options = new OrtSession.SessionOptions();
        if (trt) {
            options.addTensorrt(0);
        }
        options.addCUDA(0);
        long t0 = System.nanoTime();
        OrtSession session = env.createSession(model.toString(), options);
        System.out.printf("ORT %s, %s, session %.1f s, inputs %s%n", env.getVersion(), trt ? "TensorRT + CUDA" : "CUDA",
                (System.nanoTime() - t0) / 1e9, session.getInputNames());
        long[] shape = {1, 3, 320, 320};
        ByteBuffer ref = load(dir.resolve("inputs/reference.bin"));
        List<String> lines = Files.readAllLines(dir.resolve("caps.txt"));
        double maxDiff = 0;
        double[] ms = new double[lines.size() * 5];
        int n = 0;
        long first = System.nanoTime();
        for (int rep = 0; rep < 6; rep++) {
            for (String line : lines) {
                String[] f = line.split(" ");
                ByteBuffer img = load(dir.resolve("inputs/" + f[0] + ".bin"));
                long s = System.nanoTime();
                try (OnnxTensor a = OnnxTensor.createTensor(env, img, shape, OnnxJavaType.FLOAT);
                     OnnxTensor b = OnnxTensor.createTensor(env, ref, shape, OnnxJavaType.FLOAT)) {
                    Map<String, OnnxTensor> in = new HashMap<>();
                    in.put("images", a);
                    in.put("reference", b);
                    try (OrtSession.Result r = session.run(in)) {
                        float[] out = ((float[][][]) r.get(0).getValue())[0][0];
                        double t = (System.nanoTime() - s) / 1e6;
                        if (rep == 0) {
                            double d = Math.abs(((out[0] - Double.parseDouble(f[1])) + 540) % 360 - 180);
                            maxDiff = Math.max(maxDiff, d);
                            if (n < 3 || d > 0.05) {
                                System.out.printf("  cap %s: angle %.2f (ORT 1.22: %s, V5: %s), score %.3f / %.3f%n", f[0], out[0], f[1], f[2], out[1], out[2]);
                            }
                            n++;
                        } else {
                            ms[(rep - 1) * lines.size() + lines.indexOf(line)] = t;
                        }
                    }
                }
            }
        }
        Arrays.sort(ms);
        System.out.printf("47 caps: max difference to ORT 1.22 %.3f deg | time per call median %.2f ms, p99 %.2f ms (%d runs)%n",
                maxDiff, ms[ms.length / 2], ms[(int) (ms.length * 0.99)], ms.length);
    }

    private static ByteBuffer load(Path file) throws Exception {
        byte[] bytes = Files.readAllBytes(file);
        ByteBuffer b = ByteBuffer.allocateDirect(bytes.length).order(ByteOrder.nativeOrder());
        b.put(bytes).rewind();
        return b;
    }
}
