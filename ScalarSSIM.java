import java.awt.image.BufferedImage;


public class ScalarSSIM {

    /**
     * The structural similarity index between two images allows developers to compute how similar 2 images are
     * that is resilient to noise.  The values range from 1.0 to -1.0 with larger values indicating more similarity.
     * The measure has a few properties:
     * <ul>
     *     <li>It will return 1.0 for the same image: {@code ScalarSSIM.compare(a, a) == 1.0}</li>
     *     <li>It is reflexive and the param order does not matter: {@code ScalarSSIM.compare(a, b) == ScalarSSIM.compare(b, a)}</li>
     * </ul>
     * @see <a href="https://live.ece.utexas.edu/publications/2021/Hitchiker_SSIM_Access.pdf">Implentation guide</a> for details.
     *
     * @param img1 BufferedImage to compare
     * @param img2 BufferedImage to compare
     * @return SSIM between images
     */
    public static double compare(BufferedImage img1, BufferedImage img2) {
        if (img1.getWidth() != img2.getWidth() || img1.getHeight() != img2.getHeight()) {
            throw new IllegalArgumentException("Image dimensions don't match");
        }

        final int WIDTH = img1.getWidth();
        final int HEIGHT = img1.getHeight();
        final int[] rgb1 = img1.getRGB(0, 0, WIDTH, HEIGHT, null, 0, WIDTH);
        final int[] rgb2 = img2.getRGB(0, 0, WIDTH, HEIGHT, null, 0, WIDTH);
        final int CHANNELS = 3; // getRGB always returns 8 bit wide RGB color channels
        final int CHANNEL_BITS = 8;
        final double K1 = 0.01;
        final double K2 = 0.03;
        final double L = Math.pow(2, CHANNEL_BITS) - 1; // 255 for 8 bit colors
        final double C1 = Math.pow(K1 * L, 2);
        final double C2 = Math.pow(K2 * L, 2);
        final int WINDOW_SIZE = 11;
        final double[][] weights = gaussian(WINDOW_SIZE, 1.5);
        final double[][] csWeights = cumSumWithPad(weights);

        double ssimSum = 0;
        //sliding window with center at i,j
        for (int j = 0; j < HEIGHT; j++) {
            for (int i = 0; i < WIDTH; i++) {
                //calc window stats across color channels to avg at end
                double[] means1 = new double[CHANNELS];
                double[] means2 = new double[CHANNELS];
                double[] stdDevs1 = new double[CHANNELS];
                double[] stdDevs2 = new double[CHANNELS];
                double[] correlations = new double[CHANNELS];

                int top = j - WINDOW_SIZE / 2;
                int left = i - WINDOW_SIZE / 2;
                int bottom = j + (WINDOW_SIZE + 1) / 2;
                int right = i + (WINDOW_SIZE + 1) / 2;

                int validTop = Math.max(0, top);
                int validLeft = Math.max(0, left);
                int validBottom = Math.min(HEIGHT, bottom);
                int validRight = Math.min(WIDTH, right);

                int windowWidth = validRight - validLeft;
                int windowHeight = validBottom - validTop;
                int windowLeft = validLeft - left;
                int windowTop = validTop - top;
                int windowRight = windowLeft + windowWidth - 1;
                int windowBottom = windowTop + windowHeight - 1;

                // The local statistics computed within the sliding window have to decided how to handle the image edges
                // because some portion of the window will go beyond the image. These 'edge cases' can be handled differently
                // Ex: extending the last edge pixel / extending a neutral or average pixel / ignoring invalid regions.
                // This code ignores the invalid regions by weighting them as 0 and scaling the valid region by what remains.
                // We can compute valid window's total weight by leveraging corners of a precomputed cum sum of the weights.
                // Note: the cum sum array is zero padded top/left edges to skip any bounds checking.
                double tl = csWeights[windowTop][windowLeft];
                double tr = csWeights[windowTop][windowRight + 1];
                double br = csWeights[windowBottom + 1][windowRight + 1];
                double bl = csWeights[windowBottom + 1][windowLeft];
                double windowWeight = br - bl - tr + tl;

                // calc mean across window for use in std dev / correlation
                for (int n = windowTop; n <= windowBottom; n++) {
                    for (int m = windowLeft; m <= windowRight; m++) {
                        double weight = weights[n][m] / windowWeight;
                        int row = top + n;
                        int col = left + m;
                        int rgbOffset = row * WIDTH + col;
                        int pixel1 = rgb1[rgbOffset];
                        int pixel2 = rgb2[rgbOffset];
                        for (int c = 0; c < CHANNELS; c++) {
                            // x is red/green/blue channel value ranging from 0-255
                            int x1 = (pixel1 >> (CHANNEL_BITS * c)) & 0xFF;
                            int x2 = (pixel2 >> (CHANNEL_BITS * c)) & 0xFF;
                            means1[c] += weight * x1;
                            means2[c] += weight * x2;
                        }
                    }
                }

                // calc std dev / correlation across window for use in ssim
                for (int n = windowTop; n <= windowBottom; n++) {
                    for (int m = windowLeft; m <= windowRight; m++) {
                        double weight = weights[n][m] / windowWeight;
                        int row = top + n;
                        int col = left + m;
                        int rgbOffset = row * WIDTH + col;
                        int pixel1 = rgb1[rgbOffset];
                        int pixel2 = rgb2[rgbOffset];
                        for (int c = 0; c < CHANNELS; c++) {
                            // x is red/green/blue channel value ranging from 0-255
                            int x1 = (pixel1 >> (CHANNEL_BITS * c)) & 0xFF;
                            int x2 = (pixel2 >> (CHANNEL_BITS * c)) & 0xFF;
                            stdDevs1[c] += weight * x1 * x1 - means1[c] * means1[c];
                            stdDevs2[c] += weight * x2 * x2 - means2[c] * means2[c];
                            correlations[c] += weight * x1 * x2 - means1[c] * means2[c];
                        }
                    }
                }

                // ssim
                for (int c = 0; c < CHANNELS; c++) {
                    double ssim = (2 * means1[c] * means2[c] + C1) * (2 * correlations[c] + C2) / ((means1[c] * means1[c] + means2[c] * means2[c] + C1) * (stdDevs1[c] + stdDevs2[c] + C2));
                    ssimSum += ssim;
                }
            }
        }

        int numWindows = WIDTH * HEIGHT;
        return ssimSum / numWindows / CHANNELS; // average across all windows
    }

    /**
     * Cumulative sum with a padded first row/col of 0's to make later calculation easier
     *
     * @param src - input array
     * @return array where result[i][j] is a cumulative sum of src[0..i][0...j]
     */
    private static double[][] cumSumWithPad(double[][] src) {
        if (src.length == 0) {
            return new double[1][1];
        }
        double [][] dst = new double[src.length + 1][src[0].length + 1];
        for (int row = 1; row <= src[0].length; row++) {
            for (int col = 1; col <= src.length; col++) {
                double top = dst[row - 1][col];
                double left = dst[row][col - 1];
                double topLeft = dst[row - 1][col - 1];
                double x = src[row - 1][col - 1];
                dst[row][col] = top + left - topLeft + x;
            }
        }
        return dst;
    }

    /**
     * @param size - width/height of the kernel
     * @param sigma - controls width of normal distribution
     * @return a 2d gaussian/normal distribution with weights summing to 1
     */
    private static double[][] gaussian(int size, double sigma) {
        double[][] weights = new double[size][size];
        double totalWeight = 0;
        for (int i = 0; i < size; i++) {
            int x = i - size / 2;
            for (int j = 0; j < size; j++) {
                int y = j - size / 2;
                double weight = Math.exp(-(x * x + y * y) / (2 * sigma * sigma));
                weights[i][j] = weight;
                totalWeight += weight;
            }
        }

        //normalize weights to sum to 1
        for (int i = 0; i < size; i++) {
            for (int j = 0; j < size; j++) {
                weights[i][j] /= totalWeight;
            }
        }

        return weights;
    }

}
