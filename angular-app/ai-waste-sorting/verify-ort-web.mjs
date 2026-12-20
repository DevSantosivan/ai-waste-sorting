/**
 * Verifies the bundled ONNX model runs correctly through onnxruntime-web's
 * WASM backend (the exact runtime the Angular app uses in the browser).
 *
 * Python exported the preprocessed Glass_15.jpg input tensor and its expected
 * PyTorch logits to ml/ort_web_test/. This script feeds the same input through
 * ort-web WASM and compares.
 *
 * Run: node verify-ort-web.mjs
 */
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { resolve } from 'node:path';
import * as ort from 'onnxruntime-web';

const testDir = resolve(process.cwd(), '..', '..', 'ml', 'ort_web_test');
const ortDir = resolve(process.cwd(), 'public', 'ort');

ort.env.wasm.wasmPaths = pathToFileURL(ortDir + '/') .href;
ort.env.wasm.numThreads = 1;

const input = Float32Array.from(
  new Float32Array(readFileSync(resolve(testDir, 'input.bin')).buffer, 0, 3 * 224 * 224),
);
const expectedBuf = readFileSync(resolve(testDir, 'expected_logits.bin'));
const expected = new Float32Array(expectedBuf.buffer, expectedBuf.byteOffset, expectedBuf.byteLength / 4);
const meta = JSON.parse(readFileSync(resolve(testDir, 'meta.json'), 'utf-8'));

const session = await ort.InferenceSession.create(
  resolve(process.cwd(), 'public', 'models', 'waste-classifier-v6.onnx'),
  { executionProviders: ['wasm'], graphOptimizationLevel: 'all' },
);

const tensor = new ort.Tensor('float32', input, [1, 3, 224, 224]);
const results = await session.run({ input: tensor });
const logits = results['logits'].data;

let maxDiff = 0;
for (let i = 0; i < logits.length; i++) {
  maxDiff = Math.max(maxDiff, Math.abs(logits[i] - expected[i]));
}

// softmax + argmax
let sum = 0;
const exps = [...logits].map((v) => Math.exp(v - Math.max(...logits)));
for (const e of exps) sum += e;
const probs = exps.map((e) => e / sum);
const argmax = probs.indexOf(Math.max(...probs));

console.log('=== onnxruntime-web WASM verification ===');
console.log('Runtime:', ort.env.wasm.numThreads === 1 ? 'wasm (single thread)' : 'wasm');
console.log('Predicted:', meta.classes[argmax], `(${(Math.max(...probs) * 100).toFixed(1)}%)`);
console.log('Expected: glass (93.9%)');
console.log(`Max |logit diff| vs PyTorch: ${maxDiff.toExponential(2)}`);
console.log(maxDiff < 1e-3 && meta.classes[argmax] === 'glass' ? '✅ PASS — browser runtime matches PyTorch' : '❌ FAIL');
process.exit(maxDiff < 1e-3 && meta.classes[argmax] === 'glass' ? 0 : 1);
