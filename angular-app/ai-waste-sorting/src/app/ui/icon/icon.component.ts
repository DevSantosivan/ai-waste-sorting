import { Component, Input } from '@angular/core';

/**
 * Global SVG icon component for the PWA.
 * Renders inline SVGs from a registry of path data.
 * Usage: <app-icon name="recycle"></app-icon>
 */
@Component({
  selector: 'app-icon',
  standalone: true,
  template: `
    <svg
      class="icon"
      [attr.aria-hidden]="ariaHidden !== false"
      viewBox="0 0 24 24"
      width="1em"
      height="1em"
      [style.color]="color ? 'var(--icon-color, currentColor)' : ''"
    >
      @if (path) {
        <path [attr.d]="path" />
      }
    </svg>
  `,
  styles: [`
    :host {
      display: inline-block;
      vertical-align: middle;
      line-height: 1;
    }
    .icon {
      width: 1em;
      height: 1em;
      display: block;
      stroke: currentColor;
      fill: none;
    }
  `],
})
export class IconComponent {
  /** Icon name from the registry (e.g., 'recycle', 'camera', 'check-circle') */
  @Input({ required: true }) name!: keyof typeof ICON_REGISTRY;
  /** Icon size in pixels (default: 1em) */
  @Input() size?: number;
  /** Whether to hide from screen readers (default: true) */
  @Input() ariaHidden = true;
  /** Optional CSS color variable override */
  @Input() color?: string;

  /** Get the SVG path data for the requested icon */
  get path(): string | undefined {
    return ICON_REGISTRY[this.name];
  }
}

/**
 * SVG icon registry - simple path data for common icons.
 * Each icon is designed for 24x24 viewBox.
 * These are simplified single-path icons that work with stroke styling.
 */
const ICON_REGISTRY = {
  recycle: 'M3 6 4.5 2 12 6.5 19.5 2 21 6 23 8.5 21 11 12 16 3 11 3 9.5 6 8.5z M12 15v6',
  camera: 'M4 7H2a2 2 0 0 1-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-2M12 2a5 5 0 0 1 5 5v3H7V7a5 5 0 0 1 5-5z M9.5 6.5a2 2 0 0 1 3 0v1h-3V6.5z M15 11a3 3 0 0 1 0 6',
  photo: 'M21 4H6a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h15a2 2 0 0 0 2-2V6a2 2 0 0 0-2-2z M3 16v4a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-4 M8 7a4 4 0 0 1 8 0v5a4 4 0 0 1-8 0z',
  'viewfinder': 'M8 4v4M12 4v4M16 4v4M4 8h16M8 14v4M12 14v4M16 14v4M4 12h16M10 10h4v4h-4z',
  'check-circle': 'M22 11.08V12a10 10 0 1 1-5.93-9.14M14 11l-3 3m1-6h4a2 2 0 0 1 2 2v4',
  'warning-triangle': 'M9 12h6M9 9h6v3M12 2a10 10 0 1 1 0 20 10 10 0 0 1 0-20z M11 9v6h2V9h-2z',
  'x-circle': 'M12 2a10 10 0 1 1 0 20 10 10 0 0 1 0-20z M15.73 9.3a1 1 0 0 0-1.46 0L12 11.24l-2.27-1.94a1 1 0 0 0-1.46 1.46L10.54 13l-1.94 2.27a1 1 0 0 0 1.46 1.46L12 14.76l2.27 1.94a1 1 0 0 0 1.46-1.46L13.46 13l1.94-2.27a1 1 0 0 0 0-1.46z',
  clock: 'M12 6v6l4 2M12 2a10 10 0 1 1 0 20 10 10 0 0 1 0-20z M12 8v4l2 2',
  'chevron-right': 'M9 18l6-6-6-6',
  droplet: 'M12 2C8 6 8 13 12 22C16 13 16 6 12 2z',
  bottle: 'M8 2h8v2H8V2zm0 2v16c0 1.1.9 2 2 2h4c1.1 0 2-.9 2-2V4h-4v2H8zm0 2v6h4v-6H8zM8 16h8v6H8v-6z',
  newspaper: 'M4 4h16c1.1 0 2 .9 2 2v12c0 1.1-.9 2-2 2H4c-1.1 0-2-.9-2-2V6c0-1.1.9-2 2-2z M8 8h8v2H8V8zm0 4h8v2H8v-2z',
  can: 'M12 2a3 3 0 0 1 3 3v4a3 3 0 0 1-6 0V5a3 3 0 0 1 3-3zM8 14v5a2 2 0 0 0 2 2h4a2 2 0 0 0 2-2v-5H8zM8 9h8',
  'wine-glass': 'M12 2v19l-1 1-1-1V2h2z',
  leaf: 'M12 2C8 4 8 8 8 12c4-2 8-2 8 0-2-4-4-4-4-8z M12 12c3.3 0 6-2.7 6-6S15.3 0 12 0 6 2.7 6 6s2.7 6 6 6z',
  trash: 'M3 6h18M19 6l-2 14H7L5 6h14zM10 11v6M14 11v6M12 16v2',
  cpu: 'M4 4v16h16V4H4zM9 9h6v6H9zM9 7h6M7 9v6M4 12h16M10 10h4v4h-4z',
  'exclamation-triangle': 'M9 12h6M9 9h6v3M12 2a10 10 0 1 1 0 20 10 10 0 0 1 0-20z',
  scan: 'M4 7H2a2 2 0 0 1-2 2v9a2 2 0 0 0 2 2h20a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-2M15 11a3 3 0 0 1 0 6M9.5 6.5a2 2 0 0 1 3 0z',
  'recycling-bin': 'M8 2h8a2 2 0 0 1 2 2v2h4a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h4V4a2 2 0 0 1 2-2zM12 14v-4M12 6v4M10 8h4M16 12H8z',
} as const;