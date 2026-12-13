import { Component, Input } from '@angular/core';

@Component({
  selector: 'app-waste-category-icon',
  standalone: true,
  template: `
    <svg class="category-art" viewBox="0 0 120 100" fill="none" aria-hidden="true">
      @switch (categoryId) {
        @case ('plastic') {
          <path class="shade" d="M48 25h24l4 9v46a7 7 0 0 1-7 7H51a7 7 0 0 1-7-7V34z"/><path d="M51 25v-7h18v7m-17 0h16m-24 26h32m-32 7h32"/>
        }
        @case ('paper') {
          <path class="shade" d="M37 17h33l15 15v53H37z"/><path d="M70 17v16h15M47 47h28M47 57h28M47 67h20"/>
        }
        @case ('metal') {
          <path class="shade" d="M39 27q21-10 42 0v48q-21 10-42 0z"/><path d="M39 27q21 10 42 0m-42 48q21 10 42 0M39 34v35m42-35v35m-27-40q6-3 12 0"/>
        }
        @case ('glass') {
          <path class="shade" d="M51 14h18v15l8 9v40a8 8 0 0 1-8 8H51a8 8 0 0 1-8-8V38l8-9z"/><path d="M51 20h18m-18 9h18m-26 18h34m-33 7h32"/>
        }
        @case ('organic') {
          <path class="shade" d="M91 18C55 17 31 32 34 58c3 20 28 26 43 9 13-15 8-33 14-49Z"/><path d="M29 82c17-19 31-32 54-52M48 64l-2-17m17 4 13-2"/>
        }
        @case ('residual') {
          <path class="shade" d="m39 30 9 8h24l9-8 7 12-5 41a7 7 0 0 1-7 6H44a7 7 0 0 1-7-6l-5-41z"/><path d="M48 38q12 8 24 0M47 51v28m13-27v28m13-28v27"/>
        }
        @case ('ewaste') {
          <rect class="shade" x="27" y="27" width="48" height="56" rx="6"/><path d="M43 27v-6h16v6m-18 15h20m-19 8h18m-8 7-7 10h7l-3 8 9-12h-7l3-6"/><rect x="82" y="43" width="15" height="40" rx="3"/><path d="M87 43v-5h5v5m-5 15h5"/>
        }
        @case ('hazardous') {
          <path class="shade" d="M60 14 98 80H22z"/><path d="M60 37v21m0 10v1"/><path d="M48 80h24"/>
        }
        @case ('unknown') {
          <circle class="shade" cx="60" cy="50" r="27"/><path d="M51 43q0-13 9-13t9 11q0 8-9 10v6"/><path d="M60 68v1"/>
        }
        @case ('uncertain') {
          <circle class="shade" cx="60" cy="50" r="27"/><path d="M60 35v17"/><path d="M60 63v1"/>
        }
      }
    </svg>
  `,
  styles: [`.category-art{width:min(72%,156px);height:auto;max-height:82px;overflow:visible;stroke:var(--tile-color,#287a4b);stroke-width:2.5;stroke-linecap:round;stroke-linejoin:round}.category-art .shade{fill:color-mix(in srgb,var(--tile-color,#287a4b) 18%,white)}`],
})
export class WasteCategoryIconComponent {
  @Input({ required: true }) categoryId!: string;
}