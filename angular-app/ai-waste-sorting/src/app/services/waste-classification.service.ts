import { Injectable } from '@angular/core';
import { Observable, catchError, defer, throwError } from 'rxjs';
import { ClassificationResult, TopPrediction } from '../models/classification-result';

// Import the WASM-only build: it uses the lightweight .mjs/.wasm pair in /ort,
// instead of requesting the optional WebGPU/JSEP runtime files.
type OrtModule = typeof import('onnxruntime-web/wasm');

const DEFAULT_CLASS_ORDER = ['glass', 'metal', 'organic', 'paper', 'plastic', 'residual'] as const;
const LABELS: Record<string, string> = {
  glass: 'Glass',
  metal: 'Metal',
  organic: 'Organic',
  paper: 'Paper',
  plastic: 'Plastic',
  residual: 'Residual',
  ewaste: 'E-waste',
  hazardous: 'Hazardous',
};
const RECOMMENDATIONS: Record<string, string> = {
  plastic: 'Clean and place in the recyclable collection stream.',
  paper: 'Keep dry; flatten cardboard and separate from contaminated paper.',
  metal: 'Rinse cans; separate recyclable metal containers.',
  glass: 'Handle carefully; rinse and follow local glass collection rules.',
  organic: 'Separate biodegradable food scraps for composting.',
  residual: 'Dispose of via general waste collection.',
  ewaste: 'Take electronics and batteries to an authorized e-waste collection point.',
  hazardous: 'Keep separate and follow your local hazardous-waste collection guidance.',
  uncertain: 'Could not identify this item confidently. Try a clearer, well-lit photo.',
};
const MODEL_URL = '/models/waste-classifier.onnx';
const MODEL_METADATA_URL = '/models/waste-classifier.onnx.json';
const INPUT_SIZE = 224;
const IMAGENET_MEAN = [0.485, 0.456, 0.406];
const IMAGENET_STD = [0.229, 0.224, 0.225];
// Avoid returning a confident-looking label when the top classes are close.
const UNCERTAINTY_THRESHOLD = 80;
const MIN_CONFIDENCE_GAP = 15;

@Injectable({ providedIn: 'root' })
export class WasteClassificationService {
  private ort: OrtModule | null = null;
  private classOrder: readonly string[] = DEFAULT_CLASS_ORDER;
  private session: import('onnxruntime-web/wasm').InferenceSession | null = null;
  private sessionPromise: Promise<import('onnxruntime-web/wasm').InferenceSession> | null = null;

  /** Load and verify the on-device model; no backend health check is involved. */
  checkHealth(): Observable<{ status: string; model_loaded: boolean; error?: string }> {
    return defer(async () => {
      try {
        await this.ensureSession();
        return { status: 'ok', model_loaded: true };
      } catch (error) {
        return {
          status: 'error',
          model_loaded: false,
          error: error instanceof Error ? error.message : String(error),
        };
      }
    });
  }

  classifyImage(file: File): Observable<ClassificationResult> {
    return defer(() => this.runInference(file)).pipe(
      catchError((error: unknown) =>
        throwError(() => this.friendlyError(error)),
      ),
    );
  }

  private async ensureSession(): Promise<import('onnxruntime-web/wasm').InferenceSession> {
    if (this.session) return this.session;
    this.sessionPromise ??= (async () => {
      const ort = await import('onnxruntime-web/wasm');
      const appBase = document.baseURI;
      ort.env.wasm.wasmPaths = new URL('ort/', appBase).href;
      await this.loadClassOrder(new URL(MODEL_METADATA_URL.slice(1), appBase).href);
      // Single-threaded WASM works on iOS Safari and does not require COOP/COEP.
      ort.env.wasm.numThreads = 1;
      this.ort = ort;
      this.session = await ort.InferenceSession.create(new URL(MODEL_URL.slice(1), appBase).href, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      return this.session;
    })().catch((error: unknown) => {
      this.sessionPromise = null;
      this.ort = null;
      this.session = null;
      throw error;
    });
    return this.sessionPromise;
  }

  private async runInference(file: File): Promise<ClassificationResult> {
    const session = await this.ensureSession();
    const ort = this.ort;
    if (!ort) throw new Error('The on-device AI model is not ready.');

    const input = await this.preprocess(file);
    const tensor = new ort.Tensor('float32', input, [1, 3, INPUT_SIZE, INPUT_SIZE]);
    const results = await session.run({ [session.inputNames[0]]: tensor });
    const output = results[session.outputNames[0]];
    if (!output) throw new Error('The on-device AI model returned no result.');
    return this.buildResult(softmax(output.data as Float32Array));
  }

  private async loadClassOrder(url: string): Promise<void> {
    try {
      const response = await fetch(url, { cache: 'force-cache' });
      if (!response.ok) return;
      const metadata = await response.json() as { class_names?: unknown };
      if (Array.isArray(metadata.class_names) && metadata.class_names.length > 1 &&
          metadata.class_names.every((name) => typeof name === 'string' && name in LABELS)) {
        this.classOrder = metadata.class_names;
      }
    } catch {
      // Existing six-class deployments keep using their built-in class order.
    }
  }

  /** Resize and normalize exactly like the Python validation pipeline. */
  private async preprocess(file: File): Promise<Float32Array> {
    let source: ImageBitmap | HTMLImageElement;
    try {
      source = await createImageBitmap(file);
    } catch {
      source = await this.loadImageElement(file);
    }

    const canvas = document.createElement('canvas');
    canvas.width = INPUT_SIZE;
    canvas.height = INPUT_SIZE;
    const context = canvas.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('This browser cannot prepare the camera image.');
    context.drawImage(source as CanvasImageSource, 0, 0, INPUT_SIZE, INPUT_SIZE);
    const rgba = context.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data;
    const pixels = INPUT_SIZE * INPUT_SIZE;
    const output = new Float32Array(3 * pixels);
    for (let pixel = 0, rgbaIndex = 0; pixel < pixels; pixel++, rgbaIndex += 4) {
      output[pixel] = (rgba[rgbaIndex] / 255 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
      output[pixels + pixel] = (rgba[rgbaIndex + 1] / 255 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
      output[2 * pixels + pixel] = (rgba[rgbaIndex + 2] / 255 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
    }
    if ('close' in source) source.close();
    return output;
  }

  private loadImageElement(file: File): Promise<HTMLImageElement> {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(file);
      const image = new Image();
      image.onload = () => {
        URL.revokeObjectURL(url);
        resolve(image);
      };
      image.onerror = () => {
        URL.revokeObjectURL(url);
        reject(new Error('Could not read this image. Try another photo.'));
      };
      image.src = url;
    });
  }

  private buildResult(probabilities: number[]): ClassificationResult {
    const ranked = this.classOrder.map((id, index) => ({ id, probability: probabilities[index] ?? 0 }))
      .sort((left, right) => right.probability - left.probability);
    const top = ranked[0];
    const confidence = Math.round(top.probability * 1000) / 10;
    const confidenceGap = Math.round(((top.probability - (ranked[1]?.probability ?? 0)) * 1000)) / 10;
    const topPredictions: TopPrediction[] = ranked.slice(0, 3).map(({ id, probability }) => ({
      class: LABELS[id],
      confidence: Math.round(probability * 1000) / 10,
    }));

    if (confidence < UNCERTAINTY_THRESHOLD || confidenceGap < MIN_CONFIDENCE_GAP) {
      return {
        status: 'uncertain',
        predicted_class: 'Uncertain',
        category_id: 'uncertain',
        raw_class: LABELS[top.id],
        confidence,
        top_predictions: topPredictions,
        disposal_recommendation: RECOMMENDATIONS['uncertain'],
        scanned_at: new Date().toISOString(),
      };
    }

    return {
      status: 'success',
      predicted_class: LABELS[top.id],
      category_id: top.id,
      raw_class: LABELS[top.id],
      confidence,
      top_predictions: topPredictions,
      disposal_recommendation: RECOMMENDATIONS[top.id],
      scanned_at: new Date().toISOString(),
    };
  }

  private friendlyError(error: unknown): Error {
    if (error instanceof Error && /fetch|wasm|onnx|model|network|load|http/i.test(error.message)) {
      return new Error(`On-device AI failed to load: ${error.message}`);
    }
    return error instanceof Error ? error : new Error('Could not analyze this image. Try again.');
  }
}

function softmax(logits: Float32Array): number[] {
  let max = -Infinity;
  for (const value of logits) max = Math.max(max, value);
  const exponentials = Array.from(logits, (value) => Math.exp(value - max));
  const sum = exponentials.reduce((total, value) => total + value, 0);
  return exponentials.map((value) => value / sum);
}
