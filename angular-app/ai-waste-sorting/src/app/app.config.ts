import { ApplicationConfig, provideBrowserGlobalErrorListeners, isDevMode } from '@angular/core';
import { provideRouter } from '@angular/router';
import { routes } from './app.routes';
import { provideServiceWorker } from '@angular/service-worker';

export const appConfig: ApplicationConfig = {
  providers: [
    provideBrowserGlobalErrorListeners(),
    provideRouter(routes),
    provideServiceWorker('ngsw-worker.js', {
      // Register only in production builds — avoids stale caches during dev.
      enabled: !isDevMode(),
      // Start caching the model and WASM files as soon as the production app boots.
      registrationStrategy: 'registerImmediately',
    }),
  ],
};
