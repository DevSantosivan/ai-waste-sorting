import { Component, computed, inject } from '@angular/core';
import { ClassificationStateService } from '../../services/classification-state.service';
import {
  TopPrediction,
} from '../../models/classification-result';
import {
  WasteCategory,
  resolveCategory,
} from '../../models/waste-categories';
import { WasteCategoryIconComponent } from '../../ui/waste-category-icon.component';

@Component({
  selector: 'app-classification-result',
  imports: [WasteCategoryIconComponent],
  templateUrl: './classification-result.html',
  styleUrl: './classification-result.scss',
})
export class ClassificationResult {
  protected readonly state = inject(ClassificationStateService);

  /** Categories for coloring prediction rows. */
  private readonly categoryCache = new Map<string, WasteCategory>();

  protected readonly result = this.state.result;
  protected readonly scanning = this.state.scanning;

  protected readonly isUncertain = computed(
    () => this.result()?.status === 'uncertain',
  );

  protected readonly category = computed<WasteCategory>(() => {
    const result = this.result();
    if (!result) return resolveCategory(null);
    return resolveCategory(result.category_id, result.predicted_class);
  });

  protected readonly topPredictions = computed<TopPrediction[]>(() => {
    const predictions = this.result()?.top_predictions ?? [];
    const selectedId = this.category().id;
    const alternatives = predictions.filter((prediction) => {
      const predictedCategory = resolveCategory(
        prediction.class.toLowerCase(),
        prediction.class,
      );
      return this.isUncertain() || predictedCategory.id !== selectedId;
    });
    return alternatives.slice(0, 2);
  });

  protected readonly scannedAt = computed<string | null>(() => {
    const timestamp = this.result()?.scanned_at;
    if (!timestamp) return null;
    const date = new Date(timestamp);
    return Number.isNaN(date.getTime())
      ? timestamp
      : date.toLocaleString(undefined, {
          dateStyle: 'medium',
          timeStyle: 'short',
        });
  });

  protected predictionCategory(prediction: TopPrediction): WasteCategory {
    const cached = this.categoryCache.get(prediction.class);
    if (cached) return cached;
    const resolved = resolveCategory(
      prediction.class.toLowerCase(),
      prediction.class,
    );
    this.categoryCache.set(prediction.class, resolved);
    return resolved;
  }

  protected confidenceColor(value: number): string {
    // Green when confident, amber for the shaky middle, red when guessing.
    if (value >= 70) return 'var(--color-primary)';
    if (value >= 40) return 'var(--color-amber)';
    return '#ef4444';
  }

  protected confidenceDescription(value: number): string {
    if (value >= 85) return 'High model confidence';
    if (value >= 60) return 'Moderate model confidence';
    return 'Low model confidence';
  }

  protected scanAnother(): void {
    this.state.requestScannerReset();
  }
}
