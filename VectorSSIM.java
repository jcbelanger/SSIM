import jdk.incubator.vector.DoubleVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorShuffle;

import java.awt.image.BufferedImage;

public class VectorSSIM {

    /**
     * See ScalarSSIM#compare(BufferedImage,BufferedImage) for details.
     * This implementation does not support sliding windows that go outside the image at the image's edge -- it's a TODO.
     */
    public static double compare(BufferedImage img1, BufferedImage img2) {
        //see https://live.ece.utexas.edu/publications/2021/Hitchiker_SSIM_Access.pdf
        if (img1.getWidth() != img2.getWidth() || img1.getHeight() != img2.getHeight()) {
            throw new IllegalArgumentException("Image dimensions don't match");
        }

        final int WIDTH = img1.getWidth();
        final int HEIGHT = img1.getHeight();
        final int[] rgb1 = img1.getRGB(0, 0, WIDTH, HEIGHT, null, 0, WIDTH);
        final int[] rgb2 = img2.getRGB(0, 0, WIDTH, HEIGHT, null, 0, WIDTH);
        final int CHANNELS = 3; // getRGB always returns values in sRGB color space with 8 bit wide RGB color channels
        final int CHANNEL_BITS = 8;
        final double K1 = 0.01;
        final double K2 = 0.03;
        final double L = Math.pow(2, CHANNEL_BITS) - 1; // 255 for 8 bit colors
        final double C1 = Math.pow(K1 * L, 2);
        final double C2 = Math.pow(K2 * L, 2);
        final int WINDOW_SIZE = 11;
        final double[] weights = gaussian(WINDOW_SIZE, 1.5);
        final int[] windowOffsets = kernelOffsets(WINDOW_SIZE, WIDTH, HEIGHT);

        var speciesD = DoubleVector.SPECIES_PREFERRED;
        var speciesI = IntVector.SPECIES_PREFERRED;

        double totalSSIM = 0;
        final int NUM_WINDOWS_WIDTH = WIDTH - WINDOW_SIZE;
        final int NUM_WINDOWS_HEIGHT = HEIGHT - WINDOW_SIZE;
        for (int row = WINDOW_SIZE / 2; row < NUM_WINDOWS_HEIGHT; row++) {
            for (int col = WINDOW_SIZE / 2; col < NUM_WINDOWS_WIDTH; col++) {
                int windowCenter = row * WIDTH + col;

                //calc means
                double[] means1 = new double[CHANNELS];
                double[] means2 = new double[CHANNELS];
                int i;
                for (i = 0; i < speciesI.loopBound(weights.length); i += speciesI.length()) {
                    var pixel1I = IntVector.fromArray(speciesI, rgb1, windowCenter, windowOffsets, i);
                    var pixel2I = IntVector.fromArray(speciesI, rgb2, windowCenter, windowOffsets, i);
                    for (int c = 0; c < CHANNELS; c++) {
                        var intensity1I = pixel1I.lanewise(VectorOperators.LSHR, c * CHANNEL_BITS).lanewise(VectorOperators.AND, 0xFF); // pixel >> (c * CHANNEL_BITS) & 0xff
                        var intensity2I = pixel2I.lanewise(VectorOperators.LSHR, c * CHANNEL_BITS).lanewise(VectorOperators.AND, 0xFF); // pixel >> (c * CHANNEL_BITS) & 0xff
                        for (int part = 0; part < Math.max(1, speciesI.partLimit(speciesD, true)); part++) {
                            var intensity1D = intensity1I.convertShape(VectorOperators.I2D, speciesD, part);
                            var intensity2D = intensity2I.convertShape(VectorOperators.I2D, speciesD, part);
                            var weight = DoubleVector.fromArray(speciesD, weights, i + part * speciesD.length());
                            var mean1 = weight.mul(intensity1D);
                            var mean2 = weight.mul(intensity2D);
                            means1[c] += mean1.reduceLanes(VectorOperators.ADD);
                            means2[c] += mean2.reduceLanes(VectorOperators.ADD);
                        }
                    }
                }
                for (; i < weights.length; i++) {
                    double weight = weights[i];
                    int pixel1 = rgb1[windowCenter + windowOffsets[i]];
                    int pixel2 = rgb2[windowCenter + windowOffsets[i]];
                    for (int c = 0; c < CHANNELS; c++) {
                        int intensity1 = pixel1 >> (c * CHANNEL_BITS) & 0xFF;
                        int intensity2 = pixel2 >> (c * CHANNEL_BITS) & 0xFF;
                        double mean1 = weight * intensity1;
                        double mean2 = weight * intensity2;
                        means1[c] += mean1;
                        means2[c] += mean2;
                    }
                }

                //calc std dev / correlation
                double[] stdDevs1 = new double[CHANNELS];
                double[] stdDevs2 = new double[CHANNELS];
                double[] correlations = new double[CHANNELS];
                for (i = 0; i < speciesI.loopBound(weights.length); i += speciesI.length()) {
                    var pixel1I = IntVector.fromArray(speciesI, rgb1, windowCenter, windowOffsets, i);
                    var pixel2I = IntVector.fromArray(speciesI, rgb2, windowCenter, windowOffsets, i);
                    for (int c = 0; c < CHANNELS; c++) {
                        var intensity1I = pixel1I.lanewise(VectorOperators.LSHR, c * CHANNEL_BITS).lanewise(VectorOperators.AND, 0xFF); // pixel >> (c * CHANNEL_BITS) & 0xff
                        var intensity2I = pixel2I.lanewise(VectorOperators.LSHR, c * CHANNEL_BITS).lanewise(VectorOperators.AND, 0xFF); // pixel >> (c * CHANNEL_BITS) & 0xff
                        for (int part = 0; part < Math.max(1, speciesI.partLimit(speciesD, true)); part++) {
                            var intensity1D = intensity1I.convertShape(VectorOperators.I2D, speciesD, part);
                            var intensity2D = intensity2I.convertShape(VectorOperators.I2D, speciesD, part);
                            var weight = DoubleVector.fromArray(speciesD, weights, i + part * speciesD.length());
                            var stdDev1 = weight.mul(intensity1D).mul(intensity1D).sub(means1[c] * means1[c]);
                            var stdDev2 = weight.mul(intensity2D).mul(intensity2D).sub(means2[c] * means2[c]);
                            var correlation = weight.mul(intensity1D).mul(intensity2D).sub(means1[c] * means2[c]);
                            stdDevs1[c] += stdDev1.reduceLanes(VectorOperators.ADD);
                            stdDevs2[c] += stdDev2.reduceLanes(VectorOperators.ADD);
                            correlations[c] += correlation.reduceLanes(VectorOperators.ADD);
                        }
                    }
                }
                for (; i < weights.length; i++) {
                    int pixel1 = rgb1[windowCenter + windowOffsets[i]];
                    int pixel2 = rgb2[windowCenter + windowOffsets[i]];
                    for (int c = 0; c < CHANNELS; c++) {
                        int intensity1 = pixel1 >> (c * CHANNEL_BITS) & 0xFF;
                        int intensity2 = pixel2 >> (c * CHANNEL_BITS) & 0xFF;
                        double weight = weights[i];
                        double stdDev1 = weight * intensity1 * intensity1 - means1[c] * means1[c];
                        double stdDev2 = weight * intensity2 * intensity2 - means2[c] * means2[c];
                        double correlation = weight * intensity1 * intensity2 - means1[c] * means2[c];
                        stdDevs1[c] += stdDev1;
                        stdDevs2[c] += stdDev2;
                        correlations[c] += correlation;
                    }
                }

                //calc ssim
                double[] ssims = new double[CHANNELS];
                for (i = 0; i < speciesD.loopBound(CHANNELS) + speciesD.length(); i += speciesD.length()) {
                    var mask = speciesD.indexInRange(0, CHANNELS);
                    var mean1 = DoubleVector.fromArray(speciesD, means1, i, mask);
                    var mean2 = DoubleVector.fromArray(speciesD, means2, i, mask);
                    var stdDev1 = DoubleVector.fromArray(speciesD, stdDevs1, i, mask);
                    var stdDev2 = DoubleVector.fromArray(speciesD, stdDevs2, i, mask);
                    var correlation = DoubleVector.fromArray(speciesD, correlations, i, mask);
                    var numerator = mean1.mul(mean2).mul(2).add(C1).mul(correlation.mul(2).add(C2));
                    var denominator = mean1.mul(mean1).add(mean2.mul(mean2)).add(C1).mul(stdDev1.add(stdDev2).add(C2));
                    var ssim = numerator.div(denominator);
                    totalSSIM += ssim.reduceLanes(VectorOperators.ADD, mask);
                }
            }
        }

        return totalSSIM / (NUM_WINDOWS_WIDTH * NUM_WINDOWS_HEIGHT * CHANNELS);
    }

    public static int[] kernelOffsets(int size, int width, int height) {
        int[] offsets = new int[size * size];
        var speciesI = IntVector.SPECIES_PREFERRED;

        int i;
        for (i = 0; i < speciesI.loopBound(offsets.length); i += speciesI.length()) {
            var index = speciesI.iotaShuffle(i, 1, false)
                    .toVector()
                    .reinterpretAsInts()
                    .add(i);
            var row = index.div(size);
            var col = index.sub(row.mul(size));
            var offsetRow = row.sub(size / 2);
            var offsetCol = col.sub(size / 2);
            var offset = offsetRow.mul(width).add(offsetCol);
            offset.intoArray(offsets, i);
        }
        for (; i < offsets.length; i++) {
            int row = i / size;
            int col = i % size;
            int offsetRow = row - size / 2;
            int offsetCol = col - size / 2;
            int offset = offsetRow * width + offsetCol;
            offsets[i] = offset;
        }

        return offsets;
    }

    public static double[] gaussian(int size, double sigma) {
        double[] weights = new double[size * size];

        var speciesD = DoubleVector.SPECIES_PREFERRED;
        var speciesI = IntVector.SPECIES_PREFERRED;

        double sum = 0;
        int i;
        for (i = 0; i < speciesD.loopBound(weights.length); i += speciesD.length()) {
            for (int part = 0; part < Math.max(1, speciesD.partLimit(speciesI, true)); part++) {
                var index = VectorShuffle.iota(speciesD, i, 1, false)
                        .toVector()
                        .convertShape(VectorOperators.D2I, speciesI, part)
                        .reinterpretAsInts();
                var row = index.div(size);
                var col = index.sub(row.mul(size));
                var x = row.sub(size / 2);
                var y = col.sub(size / 2);
                var weight = x.mul(x).add(y.mul(y))
                        .convertShape(VectorOperators.I2D, speciesD, 0)
                        .reinterpretAsDoubles()
                        .div(-2 * sigma * sigma)
                        .lanewise(VectorOperators.EXP);
                weight.intoArray(weights, i);
                sum += weight.reduceLanes(VectorOperators.ADD);
            }
        }
        for (; i < weights.length; i++) {
            int row = i / size;
            int col = i % size;
            int x = row - size / 2;
            int y = col - size / 2;
            double weight = Math.exp(-(x * x + y * y) / (2 * sigma * sigma));
            weights[i] = weight;
            sum += weight;
        }

        for (i = 0; i < speciesD.loopBound(weights.length); i += speciesD.length()) {
            var weight = DoubleVector.fromArray(speciesD, weights, i);
            weight = weight.div(sum);
            weight.intoArray(weights, i);
        }
        for (; i < weights.length; i++) {
            double weight = weights[i];
            weight = weight / sum;
            weights[i] = weight;
        }

        return weights;
    }
}
