/**
 * Pure editing logic for the ice-front polyline (no React, no DOM), so it stays easy to test.
 * Points are kept in original photo pixels and always ordered left → right, as `/retreat` expects.
 */
import type { PixelPoint } from "./types";

/** `/retreat` accepts 2–50 points in `ice_front_px`. */
export const MIN_FRONT_POINTS = 2;
export const MAX_FRONT_POINTS = 50;
/** Undo depth; older steps are dropped. */
const MAX_HISTORY = 100;

export type FrontPoint = { id: number; x: number; y: number };

export type FrontState = {
  points: FrontPoint[];
  /** Earlier `points` arrays, most recent last. */
  past: FrontPoint[][];
  nextId: number;
  width: number;
  height: number;
};

export type FrontAction =
  | { type: "add"; x: number; y: number }
  | { type: "move"; id: number; x: number; y: number; /** false → part of an ongoing drag, no undo step. */ commit?: boolean }
  | { type: "nudge"; id: number; dx: number; dy: number }
  | { type: "remove"; id: number }
  | { type: "set"; points: PixelPoint[] }
  | { type: "prefill"; points: PixelPoint[] }
  | { type: "beginDrag" }
  | { type: "undo" }
  | { type: "clear" };

export function createFront(width: number, height: number, points: PixelPoint[] = []): FrontState {
  const base: FrontState = { points: [], past: [], nextId: 1, width, height };
  return points.length ? { ...withPoints(base, points), past: [] } : base;
}

/** Inside the photo: 0 ≤ x < width, 0 ≤ y < height (server rule), rounded to 0.1 px. */
function clampPoint(state: Pick<FrontState, "width" | "height">, x: number, y: number): [number, number] {
  const cx = Math.min(state.width - 0.1, Math.max(0, Number.isFinite(x) ? x : 0));
  const cy = Math.min(state.height - 0.1, Math.max(0, Number.isFinite(y) ? y : 0));
  return [Math.round(cx * 10) / 10, Math.round(cy * 10) / 10];
}

/** Stable sort by x, so points with equal x keep their order. */
function sortByX(points: FrontPoint[]): FrontPoint[] {
  return points
    .map((p, i) => ({ p, i }))
    .sort((a, b) => a.p.x - b.p.x || a.i - b.i)
    .map(({ p }) => p);
}

function pushHistory(state: FrontState): FrontPoint[][] {
  const past = [...state.past, state.points];
  return past.length > MAX_HISTORY ? past.slice(past.length - MAX_HISTORY) : past;
}

function withPoints(state: FrontState, raw: PixelPoint[]): FrontState {
  let nextId = state.nextId;
  const points = raw.slice(0, MAX_FRONT_POINTS).map(([x, y]) => {
    const [cx, cy] = clampPoint(state, x, y);
    return { id: nextId++, x: cx, y: cy };
  });
  return { ...state, points: sortByX(points), past: pushHistory(state), nextId };
}

export function frontReducer(state: FrontState, action: FrontAction): FrontState {
  switch (action.type) {
    case "add": {
      if (state.points.length >= MAX_FRONT_POINTS) return state;
      const [x, y] = clampPoint(state, action.x, action.y);
      const point = { id: state.nextId, x, y };
      return { ...state, points: sortByX([...state.points, point]), past: pushHistory(state), nextId: state.nextId + 1 };
    }
    case "beginDrag":
      // Snapshot once at the start of a drag so the whole drag is a single undo step.
      return { ...state, past: pushHistory(state) };
    case "move":
    case "nudge": {
      const target = state.points.find((p) => p.id === action.id);
      if (!target) return state;
      const [x, y] =
        action.type === "move"
          ? clampPoint(state, action.x, action.y)
          : clampPoint(state, target.x + action.dx, target.y + action.dy);
      if (x === target.x && y === target.y) return state;
      const points = sortByX(state.points.map((p) => (p.id === action.id ? { ...p, x, y } : p)));
      const record = action.type === "nudge" || action.commit !== false;
      return { ...state, points, past: record ? pushHistory(state) : state.past };
    }
    case "remove": {
      if (!state.points.some((p) => p.id === action.id)) return state;
      return { ...state, points: state.points.filter((p) => p.id !== action.id), past: pushHistory(state) };
    }
    case "set":
      return withPoints(state, action.points);
    case "prefill":
      // Automatic pre-fill never overwrites the user's own points.
      return state.points.length || !action.points.length ? state : withPoints(state, action.points);
    case "undo": {
      if (!state.past.length) return state;
      return { ...state, points: state.past[state.past.length - 1], past: state.past.slice(0, -1) };
    }
    case "clear":
      return state.points.length ? { ...state, points: [], past: pushHistory(state) } : state;
  }
}

/** Body value for `/retreat` `ice_front_px`. */
export function toIceFrontPx(points: FrontPoint[]): PixelPoint[] {
  return points.map((p) => [p.x, p.y]);
}
