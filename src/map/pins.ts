// Where the map's pins and names go on the screen, worked out from their positions in pixels

export interface ScreenPoint { id: string; x: number; y: number }

/**
 * Groups points that are closer than `maxDistance`. Greedy: in input order, each point not yet grouped takes every
 * other ungrouped point within `maxDistance` of it. Every point lands in one group, alone or with others; the ids keep
 * the input order.
 */
export function groupOverlapping(points: ScreenPoint[], maxDistance: number): string[][] {
  const grouped = new Set<string>();
  const groups: string[][] = [];
  for (const point of points) {
    if (grouped.has(point.id)) continue;
    const members = points
      .filter(other => !grouped.has(other.id) && Math.hypot(point.x - other.x, point.y - other.y) < maxDistance)
      .map(member => member.id);
    members.forEach(id => grouped.add(id));
    groups.push(members);
  }
  return groups;
}

export interface LabelBox { id: string; left: number; top: number; width: number; height: number }

/** The labels that can show without covering each other or anything in `taken`; the first ones win */
export function labelsThatFit(labels: LabelBox[], taken: Omit<LabelBox, 'id'>[] = []): Set<string> {
  const placed = [...taken];
  const fit = new Set<string>();
  for (const label of labels) {
    const covers = placed.some(other =>
      label.left < other.left + other.width && other.left < label.left + label.width
      && label.top < other.top + other.height && other.top < label.top + label.height);
    if (covers) continue;
    placed.push(label);
    fit.add(label.id);
  }
  return fit;
}
