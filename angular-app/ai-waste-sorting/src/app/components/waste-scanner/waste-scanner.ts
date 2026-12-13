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
  readonly dropZoneActive = signal(false);

  /** Preview URL of the currently selected image (data URL, blob URL or asset path). */
  readonly previewUrl = signal<string | null>(null);
  readonly previewLabel = signal<string | null>(null);
  readonly selectedSampleId = signal<string | null>(null);
  readonly preparingSample = signal(false);

  private mediaStream: MediaStream | null = null;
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
          video.play().catch(() => {
            /* autoplay failures are non-fatal — user can press capture later */
          });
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
    this.cameraError.set(null);

    if (!navigator.mediaDevices?.getUserMedia) {
      this.cameraError.set(
        'Camera is not supported by this browser. Try the Upload or Sample tab instead.',
      );
      return;
    }

    this.cameraStarting.set(true);
    try {
      this.mediaStream = await navigator.mediaDevices.getUserMedia({
        video: true,
      });
      this.cameraActive.set(true);
    } catch (error) {
      this.cameraError.set(this.describeCameraError(error));
    } finally {
      this.cameraStarting.set(false);
    }
  }

  capturePhoto(): void {
    const video = this.videoEl()?.nativeElement;
    if (!video || !video.videoWidth || !video.videoHeight) {
      this.cameraError.set('Camera is still starting — try again in a second.');
      return;
    }

    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const context = canvas.getContext('2d');
    if (!context) {
      this.cameraError.set('Could not capture the photo — please try again.');
      return;
    }
    context.drawImage(video, 0, 0, canvas.width, canvas.height);

    const dataUrl = canvas.toDataURL('image/jpeg', 0.92);
    this.stopCamera();

    canvas.toBlob((blob) => {
      const file = blob
        ? new File([blob], 'capture.jpg', { type: 'image/jpeg' })
        : this.dataUrlToFile(dataUrl);
      this.setPreview(dataUrl, file, 'Camera capture');
    }, 'image/jpeg');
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
        ...raw,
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

  private dataUrlToFile(dataUrl: string): File {
    const [meta, base64] = dataUrl.split(',');
    const mime = /:(.*?);/.exec(meta)?.[1] ?? 'image/jpeg';
    const binary = atob(base64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    return new File([bytes], 'capture.jpg', { type: mime });
  }

  private stopCamera(): void {
    this.cameraActive.set(false);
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
