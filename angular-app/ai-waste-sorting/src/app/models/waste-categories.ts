/**
 * Shared waste category constants — single source of truth for ids,
 * display names, colors and disposal guides. Import everywhere.
 */

export interface WasteCategory {
  id: string;
  name: string;
  color: string;
  guide: string;
}

export const WASTE_CATEGORIES: readonly WasteCategory[] = [
  {
    id: 'plastic',
    name: 'Plastic',
    color: '#16A34A',
    guide: 'Clean and place in the recyclable collection stream.',
  },
  {
    id: 'paper',
    name: 'Paper',
    color: '#F5A623',
    guide: 'Keep dry; flatten cardboard and separate from contaminated paper.',
  },
  {
    id: 'metal',
    name: 'Metal',
    color: '#5A6D7C',
    guide: 'Rinse cans; separate recyclable metal containers.',
  },
  {
    id: 'glass',
    name: 'Glass',
    color: '#8CC63F',
    guide: 'Handle carefully; rinse and follow local glass collection rules.',
  },
  {
    id: 'organic',
    name: 'Organic',
    color: '#A5C639',
    guide: 'Separate biodegradable food scraps for composting.',
  },
  {
    id: 'residual',
    name: 'Residual',
    color: '#6A5D7B',
    guide: 'Dispose of via general waste collection.',
  },
  {
    id: 'ewaste',
    name: 'E-waste',
    color: '#9E9D24',
    guide: 'Take to authorized e-waste collection points.',
  },
  {
    id: 'hazardous',
    name: 'Hazardous',
    color: '#D9534F',
    guide:
      'Follow hazardous-waste disposal procedures; never mix with regular trash.',
  },
] as const;

const CATEGORY_BY_ID = new Map(WASTE_CATEGORIES.map((c) => [c.id, c]));

const CATEGORY_BY_NAME = new Map(
  WASTE_CATEGORIES.map((c) => [c.name.toLowerCase(), c]),
);

const UNKNOWN_CATEGORY: WasteCategory = {
  id: 'unknown',
  name: 'Unknown',
  color: '#64748B',
  guide: 'Follow local waste sorting guidelines.',
};

export interface SampleTile {
  id: string;
  name: string;
  /** Path under the app root; `null` when no sample image exists. */
  url: string | null;
  unavailable?: boolean;
  icon?: string;
}

/**
 * Sample images shipped in `public/samples/` (copied from the RealWaste
 * dataset). E-waste and hazardous have no dataset image — rendered as
 * disabled placeholder tiles.
 */
export const SAMPLE_IMAGES: readonly SampleTile[] = [
  { id: 'plastic', name: 'Plastic', url: 'samples/plastic.jpg' },
  { id: 'paper', name: 'Paper', url: 'samples/paper.jpg' },
  { id: 'metal', name: 'Metal', url: 'samples/metal.jpg' },
  { id: 'glass', name: 'Glass', url: 'samples/glass.jpg' },
  { id: 'organic', name: 'Organic', url: 'samples/organic.jpg' },
  { id: 'residual', name: 'Residual', url: 'samples/residual.jpg' },
  { id: 'ewaste', name: 'E-waste', url: null, unavailable: true },
  { id: 'hazardous', name: 'Hazardous', url: null, unavailable: true },
] as const;

export function getCategoryById(id: string | null | undefined): WasteCategory {
  if (!id) return UNKNOWN_CATEGORY;
  return CATEGORY_BY_ID.get(id.toLowerCase()) ?? UNKNOWN_CATEGORY;
}

export function getCategoryByName(
  name: string | null | undefined,
): WasteCategory {
  if (!name) return UNKNOWN_CATEGORY;
  return CATEGORY_BY_NAME.get(name.trim().toLowerCase()) ?? UNKNOWN_CATEGORY;
}

/** Resolve a category from either a category id or a raw class name. */
export function resolveCategory(
  categoryId?: string | null,
  rawName?: string | null,
): WasteCategory {
  if (categoryId && CATEGORY_BY_ID.has(categoryId.toLowerCase())) {
    return getCategoryById(categoryId);
  }
  const byName = getCategoryByName(rawName ?? undefined);
  if (byName !== UNKNOWN_CATEGORY) return byName;
  if (rawName) {
    // Known id but unknown display name (or vice versa) — keep the label.
    return { ...UNKNOWN_CATEGORY, name: rawName };
  }
  return UNKNOWN_CATEGORY;
}
