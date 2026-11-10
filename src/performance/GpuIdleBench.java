import ai.onnxruntime.OnnxJavaType;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

import java.io.InputStream;
import java.io.PrintWriter;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.file.DirectoryStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.zip.ZipEntry;
import java.util.zip.ZipFile;

/**
 * Runs a V5 Neuron2 ONNX model the way V5 does (same ONNX Runtime, TensorRT + CUDA, one image per call)
 * and feeds it cap images at a fixed interval, like V5's demo mode. Writes one line per inference.
 *
 * Usage (single-file launch, see README section 10):
 *   java -cp onnxruntime_gpu-1.16.1.jar -Donnxruntime.native.path=D:/IMDprograms/ONNX/v1.16.1 GpuIdleBench.java
 *        model.onnx iviFolder cameraIndex imageCount trt|cuda out.csv phase [phase ...]
 *
 * A phase is  interval_ms:parts  or  interval_ms:parts:keepwarm_ms .
 * With keepwarm_ms, a dummy inference runs every keepwarm_ms while waiting for the next part.
 */
public class GpuIdleBench {

    private static final int SIZE = 512;        // image_size in the model's metadata
    private static final int WARMUP = 5;        // like NUM_WARMUP_IMAGES in Neuron2RuntimeWorkspace

    public static void main(String[] args) throws Exception {
        Path model = Path.of(args[0]);
        Path folder = Path.of(args[1]);
        String imageEntry = "image_cam_" + args[2] + ".img";
        int imageCount = Integer.parseInt(args[3]);
        boolean tensorRt = args[4].equals("trt");
        Path out = Path.of(args[5]);

        List<float[]> images = loadImages(folder, imageEntry, imageCount);
        System.out.println("Loaded " + images.size() + " images (" + imageEntry + ")");

        OrtEnvironment env = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions options = new OrtSession.SessionOptions();
        if (tensorRt) {
            options.addTensorrt(0);     // same order as V5
        }
        options.addCUDA(0);

        long t0 = System.nanoTime();
        try (OrtSession session = env.createSession(model.toString(), options);
             PrintWriter csv = new PrintWriter(Files.newBufferedWriter(out))) {
            ByteBuffer buffer = ByteBuffer.allocateDirect(SIZE * SIZE * 3 * Float.BYTES).order(ByteOrder.nativeOrder());
            FloatBuffer floats = buffer.asFloatBuffer();
            for (int n = 0; n < WARMUP + 1; n++) {
                run(env, session, buffer, floats, images.get(0));
            }
            System.out.printf("Session ready after %.1f s%n", (System.nanoTime() - t0) / 1e9);

            csv.println("phase,interval_ms,keepwarm_ms,kind,index,epoch_ms,duration_ms");
            int imageIndex = 0;
            for (int p = 6; p < args.length; p++) {
                String[] spec = args[p].split(":");
                long intervalMs = Long.parseLong(spec[0]);
                int parts = Integer.parseInt(spec[1]);
                long keepWarmMs = spec.length > 2 ? Long.parseLong(spec[2]) : 0;
                int phase = p - 6;

                double sum = 0;
                long next = System.nanoTime();
                for (int i = 0; i < parts; i++) {
                    // Wait for the next part, like the interval timer of V5's demo mode
                    while (true) {
                        long waitNs = next - System.nanoTime();
                        if (waitNs <= 0) {
                            break;
                        }
                        if (keepWarmMs > 0 && waitNs > (keepWarmMs + 15) * 1_000_000L) {
                            Thread.sleep(keepWarmMs);
                            double ms = run(env, session, buffer, floats, images.get(0));
                            csv.printf("%d,%d,%d,keepwarm,%d,%d,%.3f%n", phase, intervalMs, keepWarmMs, i, System.currentTimeMillis(), ms);
                        } else {
                            Thread.sleep(Math.max(1, waitNs / 1_000_000L));
                        }
                    }
                    next = Math.max(next + intervalMs * 1_000_000L, intervalMs == 0 ? 0 : System.nanoTime());

                    long epoch = System.currentTimeMillis();
                    double ms = run(env, session, buffer, floats, images.get(imageIndex++ % images.size()));
                    sum += ms;
                    csv.printf("%d,%d,%d,part,%d,%d,%.3f%n", phase, intervalMs, keepWarmMs, i, epoch, ms);
                }
                csv.flush();
                System.out.printf("phase %d: interval %d ms, keepwarm %d ms, %d parts, mean %.1f ms%n", phase, intervalMs, keepWarmMs, parts, sum / parts);
            }
        }
    }

    /** One inference, timed like V5's "Neuron duration": tensor creation and session.run(). */
    private static double run(OrtEnvironment env, OrtSession session, ByteBuffer buffer, FloatBuffer floats, float[] image) throws Exception {
        floats.clear();
        floats.put(image);
        buffer.clear();
        long from = System.nanoTime();
        try (OnnxTensor tensor = OnnxTensor.createTensor(env, buffer, new long[] {1, 3, SIZE, SIZE}, OnnxJavaType.FLOAT);
             OrtSession.Result result = session.run(Map.of("input", tensor))) {
            return (System.nanoTime() - from) / 1e6;
        }
    }

    /** Reads camera images out of V5's .ivi part files (a zip with one raw image per camera). */
    private static List<float[]> loadImages(Path folder, String imageEntry, int count) throws Exception {
        List<float[]> images = new ArrayList<>();
        try (DirectoryStream<Path> files = Files.newDirectoryStream(folder, "*.ivi")) {
            for (Path file : files) {
                try (ZipFile zip = new ZipFile(file.toFile())) {
                    ZipEntry entry = zip.getEntry(imageEntry);
                    if (entry == null) {
                        continue;       // this part has no image of that camera
                    }
                    try (InputStream in = zip.getInputStream(entry)) {
                        images.add(toModelInput(in.readAllBytes()));
                    }
                }
                if (images.size() == count) {
                    break;
                }
            }
        }
        return images;
    }

    /** Raw camera image (header, then height x width x channels bytes) to a 3 x 512 x 512 planar float image. */
    private static float[] toModelInput(byte[] raw) {
        ByteBuffer header = ByteBuffer.wrap(raw).order(ByteOrder.BIG_ENDIAN);
        int headerSize = header.getShort(1);
        int width = header.getInt(3);
        int height = header.getInt(7);
        int channels = (raw.length - headerSize) / (width * height);
        int side = Math.min(width, height);
        int offsetX = (width - side) / 2;
        int offsetY = (height - side) / 2;

        float[] image = new float[3 * SIZE * SIZE];
        for (int y = 0; y < SIZE; y++) {
            int sourceY = offsetY + y * side / SIZE;
            for (int x = 0; x < SIZE; x++) {
                int sourceX = offsetX + x * side / SIZE;
                int pixel = headerSize + (sourceY * width + sourceX) * channels;
                for (int c = 0; c < 3; c++) {
                    image[c * SIZE * SIZE + y * SIZE + x] = raw[pixel + Math.min(c, channels - 1)] & 0xFF;
                }
            }
        }
        return image;
    }
}
