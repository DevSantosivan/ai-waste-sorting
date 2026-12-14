import { Component, computed, inject, signal } from '@angular/core';
import { DatePipe } from '@angular/common';
import { firstValueFrom } from 'rxjs';
import { WasteScanner } from './components/waste-scanner/waste-scanner';
import { ClassificationResult } from './components/classification-result/classification-result';
import { WASTE_CATEGORIES } from './models/waste-categories';
import { ClassificationStateService } from './services/classification-state.service';
import { WasteClassificationService } from './services/waste-classification.service';
import { WasteCategoryIconComponent } from './ui/waste-category-icon.component';

interface InstallPromptEvent extends Event {
  prompt(): Promise<void>;
  userChoice: Promise<{ outcome: 'accepted' | 'dismissed'; platform: string }>;
}

@Component({
  imports: [WasteScanner, ClassificationResult, DatePipe, WasteCategoryIconComponent],
  selector: 'app-root',
  styleUrl: './app.scss',
  templateUrl: './app.html',
})
export class App {
  protected readonly categories = WASTE_CATEGORIES;
  protected readonly state = inject(ClassificationStateService);
  private readonly classifier = inject(WasteClassificationService);
  protected readonly serviceStatus = signal<'checking' | 'ready' | 'model-missing'>('checking');
  protected readonly modelLoadError = signal<string | null>(null);
  protected readonly page = signal<'home' | 'scan' | 'history' | 'learn'>('home');
  protected readonly selectedCategory = signal(WASTE_CATEGORIES[0]);
  protected readonly latest = computed(() => this.state.history()[0] ?? null);
  protected readonly showInstallCard = signal(false);
  protected readonly installHelpOpen = signal(false);
  protected readonly isAppleMobile = /iPhone|iPad|iPod/i.test(navigator.userAgent);
  private installPrompt: InstallPromptEvent | null = null;

  constructor() {
    void this.retryModelLoad();
    const standalone = window.matchMedia('(display-mode: standalone)').matches ||
      (navigator as Navigator & { standalone?: boolean }).standalone === true;
    const dismissed = sessionStorage.getItem('install-card-dismissed') === 'true';
    this.showInstallCard.set(!standalone && !dismissed);

    window.addEventListener('beforeinstallprompt', (event) => {
      event.preventDefault();
      this.installPrompt = event as InstallPromptEvent;
    });
    window.addEventListener('appinstalled', () => {
      this.showInstallCard.set(false);
      this.installPrompt = null;
    });
  }

  protected async installApp(): Promise<void> {
    if (!this.installPrompt) {
      this.installHelpOpen.update((open) => !open);
      return;
    }
    await this.installPrompt.prompt();
    const choice = await this.installPrompt.userChoice;
    this.installPrompt = null;
    if (choice.outcome === 'accepted') this.showInstallCard.set(false);
  }

  protected dismissInstallCard(): void {
    this.showInstallCard.set(false);
    sessionStorage.setItem('install-card-dismissed', 'true');
  }
  protected async retryModelLoad(): Promise<void> {
    this.serviceStatus.set('checking');
    this.modelLoadError.set(null);
    try {
      const health = await firstValueFrom(this.classifier.checkHealth());
      this.serviceStatus.set(health.model_loaded ? 'ready' : 'model-missing');
      this.modelLoadError.set(health.error ?? null);
    } catch (error) {
      this.serviceStatus.set('model-missing');
      this.modelLoadError.set(error instanceof Error ? error.message : String(error));
    }
  }
  protected setPage(page: 'home' | 'scan' | 'history' | 'learn'): void { this.page.set(page); window.scrollTo({ top: 0, behavior: 'smooth' }); }
}
