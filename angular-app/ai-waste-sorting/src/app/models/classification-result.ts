/** Shape returned by the backend `POST /api/classify` endpoint. */

export interface TopPrediction {
  class: string;
  confidence: number;
}

export interface ClassificationResult {
  status: 'success' | 'uncertain' | (string & {});
  predicted_class: string;
  category_id: string;
  raw_class?: string;
  /** 0–100 percentage (values ≤ 1 are normalized ×100 by the service). */
  confidence: number;
  top_predictions?: TopPrediction[];
  disposal_recommendation: string;
  /** Set client-side when the response is stored in state. */
  scanned_at?: string;
}
