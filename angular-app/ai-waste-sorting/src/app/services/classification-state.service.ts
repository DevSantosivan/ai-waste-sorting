import { Injectable, signal } from '@angular/core';
import { ClassificationResult } from '../models/classification-result';

/**
 * Shared UI state for the classification flow. The scanner writes,
 * the result panel reads — no @Input/@Output wiring needed.
 */
@Injectable({ providedIn: 'root' })
export class ClassificationStateService {
  readonly result = signal<ClassificationResult | null>(null);
  readonly history = signal<ClassificationResult[]>([]);
  readonly scannerReset = signal(0);
  readonly scanning = signal(false);
  readonly error = signal<string | null>(null);

  setResult(result: ClassificationResult | null): void {
    this.result.set(result);
    if (result) this.history.update((items) => [result, ...items].slice(0, 20));
  }

  setScanning(scanning: boolean): void {
    this.scanning.set(scanning);
  }

  setError(message: string | null): void {
    this.error.set(message);
  }

  requestScannerReset(): void {
    this.result.set(null);
    this.error.set(null);
    this.scannerReset.update((request) => request + 1);
  }
}
