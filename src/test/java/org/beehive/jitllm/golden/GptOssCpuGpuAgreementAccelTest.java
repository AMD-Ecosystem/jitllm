/*
 * Copyright (c) 2024-2026, APT Group, Department of Computer Science,
 * The University of Manchester.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 */
package org.beehive.jitllm.golden;

import static org.junit.Assert.assertTrue;
import static org.junit.Assume.assumeTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.Test;

// @formatter:off
/**
 * gpt-oss on the GPU against the host, on two prompts.
 *
 * <p>The host captures 64 greedy rows. The GPU then runs the same prompt three ways: teacher-forced
 * on the host's tokens, single-token and through the batched prefill, and free-running. The device
 * path quantizes activations to eight bits for its int8 GEMMs and the host does not, so the rows
 * are not expected to match closely; what must hold is:
 *
 * <ul>
 *   <li>teacher-forced, the GPU picks the host's token at every step where the host's top two
 *       logits are more than {@link #NEAR_TIE} apart;
 *   <li>free-running, the first token where the GPU leaves the host's sequence, if any, is such a
 *       near tie on the host (the contexts are identical up to that step, so the rows compare).
 * </ul>
 *
 * <p>The worst relative L2 and cosine of the teacher-forced rows are printed, not bounded.
 *
 * <p>Needs {@code gpt-oss-20b-MXFP4.gguf} (ggml-org/gpt-oss-20b-GGUF) under {@code
 * $JITLLM_TEST_MODELS}; skipped when it is absent.
 */
// @formatter:on
public class GptOssCpuGpuAgreementAccelTest {

    private static final String FILE = "gpt-oss-20b-MXFP4.gguf";

    /** A host top-1 margin below this, in logits, is a near tie either path may break. */
    private static final float NEAR_TIE = 0.1f;

    private static final int BATCH = 128;

    @Test
    public void theFixedGoldenPromptAgrees() throws Exception {
        check(GoldenCapture.PROMPT);
    }

    @Test
    public void aSecondPromptAgrees() throws Exception {
        check("Give three reasons why the sky looks blue during the day, one sentence each.");
    }

    private static void check(String prompt) throws Exception {
        Path model = GoldenFixture.modelsRoot().resolve(FILE);
        assumeTrue("environment absent: " + model, Files.isRegularFile(model));
        assumeTrue("no TornadoVM device", TupleInfo.acceleratorPresent());

        GoldenCapture.Result host = GoldenCapture.capture(model, false, null, 1, false, prompt);
        List<Integer> tokens = host.tokenIds;
        GoldenCapture.Result forced = GoldenCapture.capture(model, true, tokens, 1, false, prompt);
        GoldenCapture.Result batched =
                GoldenCapture.capture(model, true, tokens, BATCH, true, prompt);
        GoldenCapture.Result free = GoldenCapture.capture(model, true, null, 1, false, prompt);

        assertTeacherForced("single-token", host, forced);
        assertTeacherForced("batched " + BATCH, host, batched);

        int agree = 0;
        while (agree < tokens.size()
                && agree < free.tokenIds.size()
                && tokens.get(agree).equals(free.tokenIds.get(agree))) {
            agree++;
        }
        System.out.printf(
                "[gpt-oss] free-running: %d of %d tokens agree before the first difference%n",
                agree, tokens.size());
        if (agree < Math.min(tokens.size(), free.tokenIds.size())) {
            float gap = topTwoGap(host.rows.get(agree));
            System.out.printf(
                    "[gpt-oss] step %d: host %d, GPU %d, host top-2 gap %.4f%n",
                    agree, tokens.get(agree), free.tokenIds.get(agree), gap);
            assertTrue(
                    "free-running, the GPU left the host's sequence at step "
                            + agree
                            + " where the host's top two logits are "
                            + gap
                            + " apart, not a near tie",
                    gap < NEAR_TIE);
        }
    }

    private static void assertTeacherForced(
            String mode, GoldenCapture.Result host, GoldenCapture.Result gpu) {
        int steps = Math.min(host.rows.size(), gpu.rows.size());
        assertTrue(mode + ": no rows", steps > 0);
        int top1 = 0;
        double worstRelativeL2 = 0;
        double worstCosine = 1;
        for (int s = 0; s < steps; s++) {
            float[] c = host.rows.get(s);
            float[] g = gpu.rows.get(s);
            int hostTop = argmax(c);
            int gpuTop = argmax(g);
            if (hostTop == gpuTop) {
                top1++;
            } else {
                float gap = topTwoGap(c);
                assertTrue(
                        mode
                                + ": step "
                                + s
                                + " the GPU picks "
                                + gpuTop
                                + " over the host's "
                                + hostTop
                                + ", whose margin is "
                                + gap
                                + ", not a near tie",
                        gap < NEAR_TIE);
            }
            double diff = 0;
            double norm = 0;
            double dot = 0;
            double gpuNorm = 0;
            for (int i = 0; i < c.length; i++) {
                double d = c[i] - g[i];
                diff += d * d;
                norm += (double) c[i] * c[i];
                dot += (double) c[i] * g[i];
                gpuNorm += (double) g[i] * g[i];
            }
            worstRelativeL2 = Math.max(worstRelativeL2, Math.sqrt(diff / norm));
            worstCosine = Math.min(worstCosine, dot / Math.sqrt(norm * gpuNorm));
        }
        System.out.printf(
                "[gpt-oss] %s teacher-forced: top-1 %d/%d, worst relative L2 %.4f, worst cosine"
                        + " %.6f%n",
                mode, top1, steps, worstRelativeL2, worstCosine);
    }

    private static int argmax(float[] v) {
        int best = 0;
        for (int i = 1; i < v.length; i++) {
            if (v[i] > v[best]) {
                best = i;
            }
        }
        return best;
    }

    private static float topTwoGap(float[] v) {
        int first = argmax(v);
        float second = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < v.length; i++) {
            if (i != first && v[i] > second) {
                second = v[i];
            }
        }
        return v[first] - second;
    }
}
