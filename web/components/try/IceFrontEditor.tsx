"use client";

import { useEffect, useId, useRef, useState } from "react";
import { PhotoWithOverlay } from "../PhotoWithOverlay";
import { buttonSecondary } from "../Status";
import { MAX_FRONT_POINTS, type FrontAction, type FrontState } from "@/lib/iceFront";
import type { PixelPoint } from "@/lib/types";

/** Touch target: 44 CSS px diameter, whatever the photo is scaled to. */
const HIT_RADIUS_CSS = 22;
const DOT_RADIUS_CSS = 7;
const LINE_CSS = 3;

type Props = {
  imageSrc: string;
  width: number;
  height: number;
  state: FrontState;
  dispatch: (action: FrontAction) => void;
  disabled?: boolean;
};

type Drag = { id: number; pointerId: number; started: boolean };

/**
 * Polyline editor for the foot of the ice front, drawn over the uploaded photo.
 * The SVG viewBox is the original photo size, so every point is stored in original pixels.
 * Pointer: click/tap the photo to add a point, drag a point to move it.
 * Keyboard: focus the photo, move the cross with the arrows and press Enter to add;
 * Tab to a point, move it with the arrows, Delete removes it; Ctrl/⌘+Z undoes.
 */
export function IceFrontEditor({ imageSrc, width, height, state, dispatch, disabled = false }: Props) {
  const helpId = useId();
  const svgRef = useRef<SVGSVGElement>(null);
  const surfaceRef = useRef<SVGRectElement>(null);
  const drag = useRef<Drag | null>(null);
  // Image pixels per CSS pixel, so handles and lines keep a constant on-screen size.
  const [unit, setUnit] = useState(width / 800);
  const [cursor, setCursor] = useState<PixelPoint>([width / 2, height * 0.6]);
  const [keyboardActive, setKeyboardActive] = useState(false);
  const [focusedId, setFocusedId] = useState<number | null>(null);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [announce, setAnnounce] = useState("");

  const { points } = state;
  const full = points.length >= MAX_FRONT_POINTS;
  const selected = points.some((p) => p.id === selectedId) ? selectedId : null;

  useEffect(() => {
    const svg = svgRef.current;
    if (!svg) return;
    const update = () => {
      const w = svg.getBoundingClientRect().width;
      if (w > 0) setUnit(width / w);
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(svg);
    return () => ro.disconnect();
  }, [width]);

  const toImage = (clientX: number, clientY: number): PixelPoint => {
    const rect = svgRef.current!.getBoundingClientRect();
    return [((clientX - rect.left) / rect.width) * width, ((clientY - rect.top) / rect.height) * height];
  };

  const order = (id: number) => points.findIndex((p) => p.id === id) + 1;
  const fmt = (x: number, y: number) => `${Math.round(x)}, ${Math.round(y)}`;

  const add = ([x, y]: PixelPoint) => {
    if (disabled) return;
    if (full) {
      setAnnounce(`The ice front already has ${MAX_FRONT_POINTS} points, the maximum. Move or remove one instead.`);
      return;
    }
    dispatch({ type: "add", x, y });
    setAnnounce(`Point added at ${fmt(x, y)}. ${points.length + 1} point${points.length ? "s" : ""} in total.`);
  };

  const remove = (id: number) => {
    dispatch({ type: "remove", id });
    setSelectedId(null);
    setAnnounce(`Point removed. ${points.length - 1} point${points.length - 1 === 1 ? "" : "s"} left.`);
  };

  const undo = () => {
    dispatch({ type: "undo" });
    setAnnounce("Last change undone.");
  };

  const keyStep = (shift: boolean) => (shift ? 40 : 6) * (width / 1000);

  const arrow = (key: string, step: number): PixelPoint | null => {
    const moves: Record<string, PixelPoint> = {
      ArrowLeft: [-step, 0],
      ArrowRight: [step, 0],
      ArrowUp: [0, -step],
      ArrowDown: [0, step],
    };
    return moves[key] ?? null;
  };

  const isUndo = (e: React.KeyboardEvent) => (e.ctrlKey || e.metaKey) && !e.shiftKey && e.key.toLowerCase() === "z";

  const onSurfaceKey = (e: React.KeyboardEvent<SVGRectElement>) => {
    if (disabled) return;
    const move = arrow(e.key, keyStep(e.shiftKey));
    if (move) {
      e.preventDefault();
      setKeyboardActive(true);
      setCursor(([x, y]) => [
        Math.min(width - 1, Math.max(0, x + move[0])),
        Math.min(height - 1, Math.max(0, y + move[1])),
      ]);
    } else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      setKeyboardActive(true);
      add(cursor);
    } else if (isUndo(e)) {
      e.preventDefault();
      undo();
    }
  };

  const onHandleKey = (e: React.KeyboardEvent<SVGCircleElement>, id: number) => {
    if (disabled) return;
    const move = arrow(e.key, keyStep(e.shiftKey));
    if (move) {
      e.preventDefault();
      dispatch({ type: "nudge", id, dx: move[0], dy: move[1] });
    } else if (e.key === "Delete" || e.key === "Backspace") {
      e.preventDefault();
      remove(id);
      surfaceRef.current?.focus();
    } else if (isUndo(e)) {
      e.preventDefault();
      undo();
    }
  };

  const onHandleDown = (e: React.PointerEvent<SVGCircleElement>, id: number) => {
    if (disabled || (e.pointerType === "mouse" && e.button !== 0)) return;
    e.preventDefault();
    e.stopPropagation();
    e.currentTarget.setPointerCapture(e.pointerId);
    drag.current = { id, pointerId: e.pointerId, started: false };
    setSelectedId(id);
  };

  const onHandleMove = (e: React.PointerEvent<SVGCircleElement>) => {
    const d = drag.current;
    if (!d || d.pointerId !== e.pointerId) return;
    if (!d.started) {
      d.started = true;
      // One undo step per drag.
      dispatch({ type: "beginDrag" });
    }
    const [x, y] = toImage(e.clientX, e.clientY);
    dispatch({ type: "move", id: d.id, x, y, commit: false });
  };

  const onHandleUp = (e: React.PointerEvent<SVGCircleElement>) => {
    const d = drag.current;
    if (!d || d.pointerId !== e.pointerId) return;
    drag.current = null;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
    if (d.started) {
      const p = state.points.find((q) => q.id === d.id);
      if (p) setAnnounce(`Point moved to ${fmt(p.x, p.y)}.`);
    }
  };

  const onSurfaceClick = (e: React.MouseEvent<SVGRectElement>) => {
    const p = toImage(e.clientX, e.clientY);
    setKeyboardActive(false);
    setCursor(p);
    add(p);
  };

  const line = points.map((p) => `${p.x},${p.y}`).join(" ");
  // DOM order follows creation (stable ids) so a focused point is never re-inserted while it moves.
  const handles = [...points].sort((a, b) => a.id - b.id);

  return (
    <div>
      <PhotoWithOverlay src={imageSrc} alt="Your photo, for tracing the ice front" width={width} height={height}>
        <svg
          ref={svgRef}
          viewBox={`0 0 ${width} ${height}`}
          preserveAspectRatio="none"
          className="absolute inset-0 h-full w-full"
        >
          <rect
            ref={surfaceRef}
            x={0}
            y={0}
            width={width}
            height={height}
            fill="transparent"
            tabIndex={disabled ? -1 : 0}
            role="application"
            aria-roledescription="ice front tracer"
            aria-label={`Photo. ${points.length} point${points.length === 1 ? "" : "s"} on the ice front.`}
            aria-describedby={helpId}
            aria-disabled={disabled || undefined}
            className={`outline-none ${disabled ? "cursor-not-allowed" : full ? "cursor-default" : "cursor-crosshair"}`}
            onClick={onSurfaceClick}
            onKeyDown={onSurfaceKey}
            onFocus={(e) => setKeyboardActive(e.currentTarget.matches(":focus-visible"))}
            onBlur={() => setKeyboardActive(false)}
          />
          {keyboardActive ? (
            <rect
              x={unit * 2}
              y={unit * 2}
              width={width - unit * 4}
              height={height - unit * 4}
              fill="none"
              stroke="var(--accent)"
              strokeWidth={unit * 4}
              pointerEvents="none"
            />
          ) : null}
          {points.length > 1 ? (
            <g fill="none" strokeLinejoin="round" strokeLinecap="round" pointerEvents="none">
              <polyline points={line} stroke="var(--night)" strokeWidth={unit * (LINE_CSS + 3)} />
              <polyline points={line} stroke="var(--line-photo)" strokeWidth={unit * LINE_CSS} />
            </g>
          ) : null}
          {handles.map((p) => {
            const active = focusedId === p.id || selected === p.id;
            return (
              <g key={p.id}>
                {active ? (
                  <circle
                    cx={p.x}
                    cy={p.y}
                    r={unit * (DOT_RADIUS_CSS + 6)}
                    fill="none"
                    stroke="var(--accent)"
                    strokeWidth={unit * 3}
                    pointerEvents="none"
                  />
                ) : null}
                <circle
                  cx={p.x}
                  cy={p.y}
                  r={unit * DOT_RADIUS_CSS}
                  fill="var(--line-photo)"
                  stroke="var(--night)"
                  strokeWidth={unit * 2.5}
                  pointerEvents="none"
                />
                {/* Invisible 44 px hit target that carries focus, keyboard and pointer handling. */}
                <circle
                  cx={p.x}
                  cy={p.y}
                  r={unit * HIT_RADIUS_CSS}
                  fill="transparent"
                  tabIndex={disabled ? -1 : 0}
                  role="button"
                  aria-roledescription="movable point"
                  aria-label={`Point ${order(p.id)} of ${points.length}, at ${fmt(p.x, p.y)} pixels. Arrow keys move it, Delete removes it.`}
                  aria-disabled={disabled || undefined}
                  className={`outline-none ${disabled ? "cursor-not-allowed" : "cursor-grab active:cursor-grabbing"}`}
                  style={{ touchAction: "none" }}
                  onPointerDown={(e) => onHandleDown(e, p.id)}
                  onPointerMove={onHandleMove}
                  onPointerUp={onHandleUp}
                  onPointerCancel={onHandleUp}
                  onKeyDown={(e) => onHandleKey(e, p.id)}
                  onFocus={() => {
                    setFocusedId(p.id);
                    setSelectedId(p.id);
                  }}
                  onBlur={() => setFocusedId((f) => (f === p.id ? null : f))}
                />
              </g>
            );
          })}
          {keyboardActive ? (
            <g pointerEvents="none" stroke="var(--accent)" strokeWidth={unit * 3}>
              <line x1={cursor[0] - unit * 16} y1={cursor[1]} x2={cursor[0] + unit * 16} y2={cursor[1]} />
              <line x1={cursor[0]} y1={cursor[1] - unit * 16} x2={cursor[0]} y2={cursor[1] + unit * 16} />
            </g>
          ) : null}
        </svg>
      </PhotoWithOverlay>

      <p id={helpId} className="mt-3 max-w-[70ch] text-[15px] text-ink-2">
        Click or tap along the foot of the ice front to add points; they are joined left to right. Drag a point to move
        it. With a keyboard, focus the photo, move the cross with the arrow keys (Shift for larger steps) and press
        Enter to add a point; Tab to a point to move it with the arrows or remove it with Delete. Ctrl+Z (⌘Z) undoes.
      </p>
      <p className="sr-only" aria-live="polite">
        {announce}
      </p>

      <div className="mt-4 flex flex-wrap items-center gap-3">
        <button type="button" className={buttonSecondary} onClick={undo} disabled={disabled || !state.past.length}>
          Undo
        </button>
        <button
          type="button"
          className={buttonSecondary}
          onClick={() => selected !== null && remove(selected)}
          disabled={disabled || selected === null}
        >
          Remove selected point
        </button>
        <button
          type="button"
          className={buttonSecondary}
          onClick={() => {
            dispatch({ type: "clear" });
            setSelectedId(null);
            setAnnounce("All points cleared.");
          }}
          disabled={disabled || !points.length}
        >
          Clear
        </button>
        <span className="text-[15px] tabular text-ink-2">
          {points.length} / {MAX_FRONT_POINTS} points
        </span>
      </div>
    </div>
  );
}
