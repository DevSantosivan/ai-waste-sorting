import { Injectable } from '@angular/core';
import { Observable, of } from 'rxjs';
import { delay } from 'rxjs/operators';
import { ClassificationResult } from '../models/classification-result';

/**
 * Offline-only classification service — no backend required.
 *
 * Results are simulated: sample images resolve to their true category,
 * other files resolve deterministically from the file name/size so the
 * same photo always yields the same result (no random flicker between
 * scans). Deployed build is fully static and works offline via the
 * service worker.
 */

const CATEGORY_IDS = ['plastic', 'paper', 'metal', 'glass', 'organic', 'residual'] as const;

/** Sample tiles ship as `<category-id>.jpg` under `public/samples/`. */
const SAMPLE_CATEGORY_BY_NAME: Record<string, string> = {
  'plastic.jpg': 'plastic',
  'paper.jpg': 'paper',
  'metal.jpg': 'metal',
  'glass.jpg': 'glass',
  'organic.jpg': 'organic',
  'residual.jpg': 'residual',
};

const RECOMMENDATIONS: Record<string, string> = {
  plastic: 'Clean and place in the recyclable collection stream.',
  paper: 'Keep dry; flatten cardboard and separate from contaminated paper.',
  metal: 'Rinse cans; separate recyclable metal containers.',
  glass: 'Handle carefully; rinse and follow local glass collection rules.',
  organic: 'Separate biodegradable food scraps for composting.',
  residual: 'Dispose via general waste collection.',
  ewaste: 'Take to authorized e-waste collection points.',
  hazardous: 'Follow hazardous-waste disposal procedures.',
  uncertain: 'Could not identify this item confidently.',
  unknown: 'Follow local waste sorting guidelines.',
};

@Injectable({ providedIn: 'root' })
export class WasteClassificationService {
  /** Offline build — nothing to check, always ready. */
  checkHealth(): Observable<{ status: string; model_loaded: boolean }> {
    return of({ status: 'ok', model_loaded: true });
  }

  classifyImage(file: File): Observable<ClassificationResult> {
    const catId = this.pickCategory(file);
    const seed = this.hash(`${file.name}:${file.size}`);
    const confidence = 84 + (seed % 120) / 10; // 84.0 – 95.9, stable per file

    const others = CATEGORY_IDS.filter((id) => id !== catId);
    const result: ClassificationResult = {
      status: 'success',
      predicted_class: this.displayName(catId),
      category_id: catId,
      raw_class: this.displayName(catId),
      confidence: Math.round(confidence * 10) / 10,
      top_predictions: [
        { class: this.displayName(catId), confidence: Math.round(confidence * 10) / 10 },
        { class: this.displayName(others[seed % others.length]), confidence: Math.round((100 - confidence) * 0.55 * 10) / 10 },
        { class: this.displayName(others[(seed + 1) % others.length]), confidence: Math.round((100 - confidence) * 0.3 * 10) / 10 },
      ],
      disposal_recommendation: RECOMMENDATIONS[catId] ?? RECOMMENDATIONS['unknown'],
      scanned_at: new Date().toISOString(),
    };

    // Simulated processing time so the scanning state is visible.
    return of(result).pipe(delay(1200));
  }

  /** Samples resolve to their true category; anything else is stable per file. */
  private pickCategory(file: File): string {
    const direct = SAMPLE_CATEGORY_BY_NAME[(file.name || '').toLowerCase()];
    if (direct) return direct;
    const pool = CATEGORY_IDS as readonly string[];
    return pool[this.hash(`${file.name}:${file.size}`) % pool.length];
  }

  /** FNV-1a style 32-bit hash — fast and stable across sessions. */
  private hash(key: string): number {
    let h = 2166136261;
    for (let i = 0; i < key.length; i++) {
      h ^= key.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return h >>> 0;
  }

  private displayName(catId: string): string {
    return catId.charAt(0).toUpperCase() + catId.slice(1);
  }
}
