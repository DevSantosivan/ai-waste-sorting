import {
  Component,
  DestroyRef,
  ElementRef,
  effect,
  inject,
  signal,
  untracked,
  viewChild,
} from '@angular/core';
import { firstValueFrom } from 'rxjs';
import { WasteClassificationService } from '../../services/waste-classification.service';
import { ClassificationStateService } from '../../services/classification-state.service';
import {
  SAMPLE_IMAGES,
  SampleTile,
  WASTE_CATEGORIES,
  WasteCategory,
} from '../../models/waste-categories';
import { ClassificationResult } from '../../models/classification-result';

type ScannerTab = 'camera' | 'upload' | 'sample';
type LiveStatus = 'idle' | 'checking' | 'detected' | 'uncertain' | 'error';
type ScanFocus = 'all' | 'metal';
const LIVE_VOTE_WINDOW = 7;
const LIVE_VOTES_REQUIRED = 5;

@Component({
  selector: 'app-waste-scanner',
  templateUrl: './waste-scanner.html',
  styleUrl: './waste-scanner.scss',
})
export class WasteScanner {
  private readonly classificationService = inject(WasteClassificationService);
  protected readonly state = inject(ClassificationStateService);
  private readonly destroyRef = inject(DestroyRef);

  readonly tabs: Array<{ id: ScannerTab; label: string }> = [
    { id: 'camera', label: 'Camera' },
    { id: 'upload', label: 'Upload File' },
    { id: 'sample', label: 'Sample Images' },
  ];
  readonly categories: readonly WasteCategory[] = WASTE_CATEGORIES;
  readonly samples: readonly SampleTile[] = SAMPLE_IMAGES;

  readonly activeTab = signal<ScannerTab>('camera');
  readonly cameraActive = signal(false);
  readonly cameraStarting = signal(false);
  readonly cameraError = signal<string | null>(null);
  readonly facingMode = signal<'environment' | 'user'>('environment');
  readonly liveStatus = signal<LiveStatus>('idle');
  readonly scanFocus = signal<ScanFocus>('all');
  readonly dropZoneActive = signal(false);

  /** Preview URL of the currently selected image (data URL, blob URL or asset path). */
  readonly previewUrl = signal<string | null>(null);
  readonly previewLabel = signal<string | null>(null);
  readonly selectedSampleId = signal<string | null>(null);
  readonly preparingSample = signal(false);

  private mediaStream: MediaStream | null = null;
  private liveTimer: ReturnType<typeof setTimeout> | null = null;
  private liveScanInFlight = false;
  private cameraGeneration = 0;
  private recentPredictions: ClassificationResult[] = [];
  private publishedCategory = '';
  private lastPublishedAt = 0;
  private selectedFile: File | null = null;
  private blobPreviewUrl: string | null = null;

  private readonly videoEl =
    viewChild<ElementRef<HTMLVideoElement>>('videoEl');
  private readonly fileInput =
    viewChild<ElementRef<HTMLInputElement>>('fileInput');

  constructor() {
    // Attach the live stream once the <video> element is rendered.
    effect(() => {
      const video = this.videoEl()?.nativeElement;
      if (this.cameraActive() && video && this.mediaStream) {
        if (video.srcObject !== this.mediaStream) {
          video.srcObject = this.mediaStream;
          video.play().then(
            () => this.scheduleLiveDetection(150),
            () => this.cameraError.set('Could not start the live camera preview.'),
          );
        }
      }
    });

    effect(() => {
      const resetRequest = this.state.scannerReset();
      if (!resetRequest) return;
      untracked(() => {
        this.clearPreview();
        this.selectTab('camera');
      });
    });

    this.destroyRef.onDestroy(() => this.stopCamera());
  }

  selectTab(tab: ScannerTab): void {
    if (this.activeTab() === tab) return;
    this.activeTab.set(tab);
    if (tab !== 'camera') this.stopCamera();
    this.cameraError.set(null);
  }

  stopCameraManually(): void {
    this.cameraError.set(null);
    this.stopCamera();
  }

  // ── Camera ──────────────────────────────────────────────────────────

  async startCamera(): Promise<void> {
    if (this.cameraStarting() || this.cameraActive()) return;
    this.cameraError.set(null);

    if (!navigator.mediaDevices?.getUserMedia) {
      this.cameraError.set(
        'Camera is not supported by this browser. Try the Upload or Sample tab instead.',
      );
      return;
    }

    this.cameraStarting.set(true);
    this.liveStatus.set('checking');
    this.state.setResult(null);
    this.recentPredictions = [];
    try {
      this.mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: { ideal: this.facingMode() },
          width: { ideal: 640 },
          height: { ideal: 480 },
        },
      });
      this.state.setLiveCameraActive(true);
      this.cameraActive.set(true);
    } catch (error) {
      this.cameraError.set(this.describeCameraError(error));
    } finally {
      this.cameraStarting.set(false);
    }
  }

  async switchCamera(): Promise<void> {
    const wasActive = this.cameraActive();
    const nextFacingMode = this.facingMode() === 'environment' ? 'user' : 'environment';
    this.stopCamera();
    this.facingMode.set(nextFacingMode);
    if (wasActive) await this.startCamera();
  }

  protected cameraModeLabel(): string {
    return this.facingMode() === 'environment' ? 'Rear camera' : 'Front camera';
  }

  protected cameraSwitchLabel(): string {
    return this.facingMode() === 'environment' ? 'Switch to front camera' : 'Switch to rear camera';
  }

  protected setScanFocus(focus: ScanFocus): void {
    if (this.scanFocus() === focus) return;
    this.scanFocus.set(focus);
    this.state.setResult(null);
    this.recentPredictions = [];
    this.publishedCategory = '';
    this.lastPublishedAt = 0;
    if (this.cameraActive()) this.liveStatus.set('checking');
  }

  // ── Upload ──────────────────────────────────────────────────────────

  openFilePicker(): void {
    this.fileInput()?.nativeElement.click();
  }

  onFileSelected(event: Event): void {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0];
    input.value = '';
    if (file) this.useFile(file, file.name);
  }

  onDrop(event: DragEvent): void {
    event.preventDefault();
    this.dropZoneActive.set(false);
    const file = event.dataTransfer?.files?.[0];
    if (file) this.useFile(file, file.name);
  }

  onDragOver(event: DragEvent): void {
    event.preventDefault();
    this.dropZoneActive.set(true);
  }

  onDragLeave(event: DragEvent): void {
    event.preventDefault();
    this.dropZoneActive.set(false);
  }

  private useFile(file: File, label: string): void {
    if (!file.type.startsWith('image/')) {
      this.state.setError('That file is not an image — please pick a JPG, PNG or WebP.');
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      this.setPreview(
        typeof reader.result === 'string' ? reader.result : null,
        file,
        label,
      );
    };
    reader.onerror = () => {
      this.state.setError('Could not read that file — please try another image.');
    };
    reader.readAsDataURL(file);
  }

  // ── Samples ─────────────────────────────────────────────────────────

  async selectSample(sample: SampleTile): Promise<void> {
    if (sample.unavailable || !sample.url || this.preparingSample()) return;
    const sampleUrl = sample.url;

    this.state.setError(null);
    this.selectedSampleId.set(sample.id);
    this.previewUrl.set(sample.url);
    this.previewLabel.set(`${sample.name} sample`);
    this.selectedFile = null;
    this.preparingSample.set(true);

    try {
      const response = await fetch(sampleUrl);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const blob = await response.blob();
      this.selectedFile = new File([blob], `${sample.id}.jpg`, {
        type: blob.type || 'image/jpeg',
      });
    } catch {
      this.clearPreview();
      this.state.setError('Could not load that sample image — try another one.');
    } finally {
      this.preparingSample.set(false);
    }
  }

  // ── Preview + scan ──────────────────────────────────────────────────

  clearPreview(): void {
    if (this.blobPreviewUrl) {
      URL.revokeObjectURL(this.blobPreviewUrl);
      this.blobPreviewUrl = null;
    }
    this.previewUrl.set(null);
    this.previewLabel.set(null);
    this.selectedFile = null;
    this.selectedSampleId.set(null);
    this.state.setError(null);
  }

  async scanWaste(): Promise<void> {
    if (!this.selectedFile || this.state.scanning()) return;

    this.state.setError(null);
    this.state.setScanning(true);

    try {
      const raw = await firstValueFrom(
        this.classificationService.classifyImage(this.selectedFile),
      );
      const result: ClassificationResult = {
        ...this.applyScanFocus(raw),
        scanned_at: new Date().toISOString(),
      };
      this.state.setResult(result);
      this.state.setError(null);
    } catch (error) {
      this.state.setResult(null);
      this.state.setError(
        error instanceof Error ? error.message : 'Scan failed — please try again.',
      );
    } finally {
      this.state.setScanning(false);
    }
  }

  private scheduleLiveDetection(delayMs = 450): void {
    if (!this.cameraActive()) return;
    if (this.liveTimer) clearTimeout(this.liveTimer);
    this.liveTimer = setTimeout(() => void this.detectLiveFrame(), delayMs);
  }

  private async detectLiveFrame(): Promise<void> {
    if (!this.cameraActive()) return;
    if (this.liveScanInFlight) {
      this.scheduleLiveDetection(200);
      return;
    }

    const video = this.videoEl()?.nativeElement;
    if (!video || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || !video.videoWidth) {
      this.scheduleLiveDetection(250);
      return;
    }

    this.liveScanInFlight = true;
    const generation = this.cameraGeneration;
    if (!this.publishedCategory) this.liveStatus.set('checking');
    try {
      // Downscale each frame before ONNX inference to keep phone CPU usage low.
      const canvas = document.createElement('canvas');
      canvas.width = 224;
      canvas.height = 224;
      const context = canvas.getContext('2d');
      if (!context) throw new Error('Camera frame is not available.');
      // Match the square training images and focus on the center of the camera view.
      const cropSize = Math.min(video.videoWidth, video.videoHeight);
      const cropX = (video.videoWidth - cropSize) / 2;
      const cropY = (video.videoHeight - cropSize) / 2;
      context.drawImage(video, cropX, cropY, cropSize, cropSize, 0, 0, canvas.width, canvas.height);
      const blob = await new Promise<Blob | null>((resolve) =>
        canvas.toBlob(resolve, 'image/jpeg', 0.78),
      );
      if (!blob) throw new Error('Could not read a frame from the camera.');

      const frame = new File([blob], 'live-camera-frame.jpg', { type: 'image/jpeg' });
      const prediction = await firstValueFrom(this.classificationService.classifyImage(frame));
      const result = this.applyScanFocus(prediction);
      if (!this.cameraActive() || generation !== this.cameraGeneration) return;
      this.cameraError.set(null);

      this.recentPredictions.push(result);
      if (this.recentPredictions.length > LIVE_VOTE_WINDOW) this.recentPredictions.shift();

      const voteCounts = new Map<string, number>();
      for (const prediction of this.recentPredictions) {
        const key = prediction.status === 'uncertain' ? 'uncertain' : prediction.category_id;
        voteCounts.set(key, (voteCounts.get(key) ?? 0) + 1);
      }
      const [candidate, votes] = [...voteCounts.entries()].sort((a, b) => b[1] - a[1])[0] ?? ['', 0];

      // Require a strong majority so a flickering single frame cannot replace the result.
      if (this.recentPredictions.length >= LIVE_VOTES_REQUIRED && votes >= LIVE_VOTES_REQUIRED) {
        const stableFrames = this.recentPredictions.filter((prediction) =>
          (prediction.status === 'uncertain' ? 'uncertain' : prediction.category_id) === candidate,
        );
        const stableResult = stableFrames.at(-1) ?? result;
        const isUncertain = candidate === 'uncertain';
        this.liveStatus.set(isUncertain ? 'uncertain' : 'detected');
        const now = Date.now();
        if (candidate !== this.publishedCategory || now - this.lastPublishedAt >= 3500) {
          this.state.setLiveResult({ ...stableResult, scanned_at: new Date(now).toISOString() });
          this.publishedCategory = candidate;
          this.lastPublishedAt = now;
        }
      } else {
        this.liveStatus.set('checking');
      }
    } catch (error) {
      if (generation === this.cameraGeneration) {
        this.liveStatus.set('error');
        this.cameraError.set(
          error instanceof Error ? error.message : 'The on-device model could not scan this frame.',
        );
      }
    } finally {
      this.liveScanInFlight = false;
      if (this.cameraActive()) this.scheduleLiveDetection(this.liveStatus() === 'error' ? 3500 : 450);
    }
  }

  // ── Helpers ─────────────────────────────────────────────────────────

  private setPreview(url: string | null, file: File, label: string): void {
    if (this.blobPreviewUrl) {
      URL.revokeObjectURL(this.blobPreviewUrl);
      this.blobPreviewUrl = null;
    }
    if (url?.startsWith('blob:')) this.blobPreviewUrl = url;
    this.previewUrl.set(url);
    this.previewLabel.set(label);
    this.selectedFile = file;
    this.selectedSampleId.set(null);
    this.state.setError(null);
  }

  private applyScanFocus(result: ClassificationResult): ClassificationResult {
    if (this.scanFocus() !== 'metal' || result.status === 'uncertain' || result.category_id === 'metal') {
      return result;
    }
    return {
      ...result,
      status: 'uncertain',
      predicted_class: 'Not confirmed as metal',
      category_id: 'uncertain',
      disposal_recommendation: 'No clear metal match. Center the metal part and try again. Watches and electronics are not supported by this model yet.',
    };
  }

  private stopCamera(): void {
    this.cameraGeneration++;
    if (this.liveTimer) clearTimeout(this.liveTimer);
    this.liveTimer = null;
    this.cameraActive.set(false);
    this.state.setLiveCameraActive(false);
    this.liveStatus.set('idle');
    this.recentPredictions = [];
    this.publishedCategory = '';
    this.lastPublishedAt = 0;
    this.mediaStream?.getTracks().forEach((track) => track.stop());
    this.mediaStream = null;
    const video = this.videoEl()?.nativeElement;
    if (video) video.srcObject = null;
  }

  private describeCameraError(error: unknown): string {
    const name = error instanceof DOMException ? error.name : '';
    switch (name) {
      case 'NotAllowedError':
      case 'PermissionDeniedError':
        return 'Camera access was denied. Allow camera permission in your browser settings, or use the Upload / Sample tabs instead.';
      case 'NotFoundError':
      case 'DevicesNotFoundError':
        return 'No camera was found on this device. Try the Upload or Sample tab instead.';
      case 'NotReadableError':
      case 'TrackStartError':
        return 'The camera is already in use by another app. Close it and try again.';
      default:
        return 'Could not start the camera. Try the Upload or Sample tab instead.';
    }
  }
}
