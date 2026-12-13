import { Component, computed, inject, signal } from '@angular/core';
import { DatePipe } from '@angular/common';
import { firstValueFrom } from 'rxjs';
import { WasteScanner } from './components/waste-scanner/waste-scanner';
import { ClassificationResult } from './components/classification-result/classification-result';
import { WASTE_CATEGORIES } from './models/waste-categories';
import { ClassificationStateService } from './services/classification-state.service';
import { WasteClassificationService } from './services/waste-classification.service';
import { WasteCategoryIconComponent } from './ui/waste-category-icon.component';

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
  protected readonly serviceStatus = signal<'checking' | 'ready' | 'offline' | 'model-missing'>('checking');
  protected readonly page = signal<'home' | 'scan' | 'history' | 'learn'>('home');
  protected readonly selectedCategory = signal(WASTE_CATEGORIES[0]);
  protected readonly latest = computed(() => this.state.history()[0] ?? null);
  constructor() { void this.checkService(); }
  private async checkService(): Promise<void> {
    try {
      const health = await firstValueFrom(this.classifier.checkHealth());
      this.serviceStatus.set(health.model_loaded ? 'ready' : 'model-missing');
    } catch { this.serviceStatus.set('offline'); }
  }
  protected setPage(page: 'home' | 'scan' | 'history' | 'learn'): void { this.page.set(page); window.scrollTo({ top: 0, behavior: 'smooth' }); }
}
